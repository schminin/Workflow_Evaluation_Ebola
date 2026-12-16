"""Collect the sources cited in the outputs of Claude's web-facing summary agents.

The news, social-media and flexible-research agents append findings to the JSON
files in ``Ebola-Data-Claude/data/web_research/``. Every finding lists its
sources in ``source_history``, and every listed item names the agent that added
it. The files only grow, so a run's citations are the items with its agent tag
that its date's commits added: the items at the newest first-parent commit of
that UTC date minus those before its oldest one. News and social write to the
same files, hence the agent tag. A run date is the commit date, as in
``collect_token_usage.claude_summary_runs``.

Like a citation in a forecast explanation, a source listed here is stated
reliance; it does not prove that the agent opened it. Every summary run with an
output is eligible, whether or not its tool logs survive. Sources take the IDs
and categories of the source audit; a URL the audit never saw is classified with
the audit's own rules.

Run: python scripts/collect_summary_citations.py   (after collect_source_audit.py)
Writes ``summary_citations.csv`` (one row per run and cited source) and
``summary_citation_runs.csv`` (one row per eligible run) to results/source_audit/.
"""
from __future__ import annotations

import json
import os
import subprocess
from collections import defaultdict
from datetime import datetime, timezone

import pandas as pd

import collect_token_usage as inventory
import config
from source_audit import PUBLICATION_FIELDS, Audit, classify, clean_url

OUT = config.RESULTS / "source_audit"
WEB_RESEARCH = "data/web_research"
WEB_SUMMARY_TASKS = ["news", "social", "flexible"]


def git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(inventory.CLAUDE_DATA_REPO), *args],
        capture_output=True, text=True, check=True,
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
    ).stdout


def commits_by_date() -> dict[str, tuple[str, str | None]]:
    """``UTC date -> (newest commit, commit before the date)`` for web research."""
    log = git("log", "--first-parent", inventory.CLAUDE_DATA_REF,
              "--format=%H %P %aI", "--", WEB_RESEARCH)
    dated = defaultdict(list)                     # newest first, as git logs them
    for line in log.splitlines():
        sha, *parents, stamp = line.split()
        date = datetime.fromisoformat(stamp).astimezone(timezone.utc).strftime("%Y-%m-%d")
        dated[date].append((sha, parents[0] if parents else None))
    return {date: (commits[0][0], commits[-1][1]) for date, commits in dated.items()}


def history_items(commit: str | None) -> set[str]:
    """Every ``source_history`` item in the web-research files, as sorted JSON."""
    if commit is None:
        return set()
    items = set()
    for path in git("ls-tree", "--name-only", commit, WEB_RESEARCH + "/").split():
        if not path.endswith(".json"):
            continue
        records = json.loads(git("show", f"{commit}:{path}"))
        for record in records if isinstance(records, list) else []:
            for item in (record.get("source_history") or []) if isinstance(record, dict) else []:
                items.add(json.dumps(item, sort_keys=True))
    return items


def collect(runs: pd.DataFrame, sources: pd.DataFrame, *,
            include_presumed: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    eligible = runs[runs["source"].eq("Claude") & runs["stage"].eq("summary")
                    & runs["task"].isin(WEB_SUMMARY_TASKS)]
    commits = commits_by_date()
    category = dict(zip(sources["source_id"], sources["source_category"]))
    publication_info = sources.set_index("source_id")[[
        field for field in PUBLICATION_FIELDS if field in sources]].to_dict("index")
    citations, run_rows = [], []
    for run in eligible.to_dict("records"):
        if run["date"] not in commits:
            raise ValueError(f"No {WEB_RESEARCH} commit on {run['date']} for {run['task']}")
        newest, before = commits[run["date"]]
        added = [json.loads(item) for item in history_items(newest) - history_items(before)]
        added = [item for item in added if item.get("agent") == run["task"]]
        cited = {}
        for item in added:
            url = clean_url(str(item.get("url") or "").strip())
            if not url.startswith(("http://", "https://")):
                continue
            try:
                sid, canonical = Audit.source_id(run, url)
            except ValueError:
                continue
            cited.setdefault(sid, dict(url=url, canonical_locator=canonical))
        for sid, found in cited.items():
            known = sid in category
            info = publication_info[sid] if known else classify(found["url"], include_presumed=include_presumed)
            citations.append(dict(
                audit_run_id=run["audit_run_id"], task=run["task"], date=run["date"],
                commit=newest, source_id=sid, **found,
                source_category=category[sid] if known else info["source_category"],
                **{field: info.get(field, "") for field in PUBLICATION_FIELDS},
                category_from="audit" if known else "classify",
            ))
        run_rows.append(dict(
            audit_run_id=run["audit_run_id"], task=run["task"], date=run["date"],
            commit=newest, previous_commit=before or "", n_items=len(added),
            n_sources=len(cited), tool_logs_available=run["tool_logs_available"],
        ))
    return pd.DataFrame(citations), pd.DataFrame(run_rows)


def main() -> None:
    if not (inventory.CLAUDE_DATA_REPO / ".git").is_dir():
        raise SystemExit(f"Clone {inventory.CLAUDE_DATA_REPO.name} next to this folder")
    runs = pd.read_csv(OUT / "runs.csv", keep_default_na=False)
    sources = pd.read_csv(OUT / "sources.csv", keep_default_na=False)
    citations, run_rows = collect(runs, sources)
    citations.to_csv(OUT / "summary_citations.csv", index=False)
    run_rows.to_csv(OUT / "summary_citation_runs.csv", index=False)
    print(f"{len(run_rows)} summary runs, {len(citations)} run-source citations "
          f"({(citations['category_from'] == 'classify').sum()} classified outside the audit)")


if __name__ == "__main__":
    main()
