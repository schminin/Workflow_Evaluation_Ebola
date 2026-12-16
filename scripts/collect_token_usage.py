"""Inventory of every Claude and Codex forecast and summary run.

collect_source_audit builds its runs from ``collect_claude()`` and
``collect_codex()``: one row per forecast output (setting x mode x forecast date
x task) and per summary task that was due, with the files that document it
(transcripts, session logs, reasoning). Only the producing task attempt is kept.

Codex   Forecasts: one row per ``forecasts/index.jsonl`` entry. Summaries: one
        row per task folder in ``data/agent-runs/<run>/<phase>/``, plus the tasks
        its ``phase-manifest.json`` lists as due.
Claude  Forecasts: one ``Ebola-Forecast-Claude-*`` clone per setting; the
        forecast CSVs define what is due. Summaries: the transcripts in
        ``Ebola-Data-Claude/transcripts/``; a task is due on every date its
        summary file changed in that repository's git history. An orchestrator
        session launches one subagent per task, linked through the ``agentId``
        of the Agent tool call; a session that launches none does the task
        itself (no-limits forecasts ``all`` with general-purpose helpers). Only
        the newest ``_vN`` version of a transcript is used.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator

import config

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
DATA_ROOT = config.DATA_ROOT                     # the cloned forecast and data repos
CLAUDE_FORECASTS_ROOT = DATA_ROOT                # one Ebola-Forecast-Claude-* clone per setting
CLAUDE_DATA_REPO = DATA_ROOT / "Ebola-Data-Claude"
CLAUDE_SUMMARY_TRANSCRIPTS = CLAUDE_DATA_REPO / "transcripts"
CLAUDE_DATA_REF = "HEAD"                         # the checked-out commit, which the transcripts come from
CODEX_REPO = DATA_ROOT / "Ebola_data_Codex"
CODEX_INDEX_PATH = CODEX_REPO / "forecasts" / "index.jsonl"
CODEX_AGENT_RUNS = CODEX_REPO / "data" / "agent-runs"
FORECASTS = "forecasts"
SUMMARY_PHASES = ["report-summaries", "weekly-research", "weekly-research-flexible", "mobility-summary"]
# Forecast task names follow the forecast CSV folders, which both sources share.
TASKS = ["numbers", "future_underreporting", "spread", "turning_points", "underreporting"]
ALL = "all"
ORCHESTRATOR = "orchestrator"
CODEX_TASK = {
    "numbers": "numbers",
    "late-reporting": "future_underreporting",
    "spillover": "spread",
    "turning-points": "turning_points",
    "underreporting": "underreporting",
    "all": ALL,
}
# Claude subagent type -> task. The online ("-Full") repos add a "-full" suffix.
CLAUDE_SUBAGENT_TASK = {
    "ebola-drc-numbers-forecaster": "numbers",
    "ebola-drc-late-reporting-estimator": "future_underreporting",
    "ebola-drc-spillover-forecaster": "spread",
    "ebola-drc-turning-point-forecaster": "turning_points",
    "ebola-drc-underreporting-estimator": "underreporting",
    "ebola-drc-all-forecaster": ALL,
}

# Summary task -> phase; task names follow the Codex task folders.
SUMMARY_TASK_PHASE = {
    "context": "report-summaries",
    "npi": "report-summaries",
    "pharma": "report-summaries",
    "spread": "report-summaries",
    "news": "weekly-research",
    "social": "weekly-research",
    "flexible": "weekly-research-flexible",
    "mobility": "mobility-summary",
}
CODEX_SUMMARY_TASK = {"mobility-summary": "mobility"}
CLAUDE_SUMMARY_SUBAGENT_TASK = {
    "ebola-drc-context-extractor": "context",
    "ebola-drc-npi-extractor": "npi",
    "ebola-drc-pharma-extractor": "pharma",
    "ebola-drc-spread-extractor": "spread",
    "ebola-drc-news-agent": "news",
    "ebola-drc-social-sentiment-analyst": "social",
    "ebola-drc-flexible-researcher": "flexible",
    "drc-mobility-data-descriptor": "mobility",
}
# Files each Claude summary task writes in Ebola-Data-Claude (first matching prefix wins).
CLAUDE_SUMMARY_OUTPUTS = [
    ("data/context-summaries/", ["context"]),
    ("data/npi-summaries/", ["npi"]),
    ("data/pharma-summaries/", ["pharma"]),
    ("data/spread-summaries/", ["spread"]),
    ("data/web_research/flexible_", ["flexible"]),
    ("data/web_research/", ["news", "social"]),         # the two share their output files
    ("data/processed/README_bdbv2026_mobility_data.md", ["mobility"]),
]

TOKEN_COLS = [
    "input_tokens", "cached_input_tokens", "cache_write_input_tokens",
    "output_tokens", "output_tokens_recorded", "n_calls_output_missing",
    "reasoning_output_tokens", "total_tokens", "n_model_calls",
]
COLUMNS = [
    "source", "phase", "setting", "mode", "task", "setting_label", "setting_raw",
    "date", "has_output", "run_id",
    "attempt", "n_attempts", "status", "model", "reasoning_effort",
    *TOKEN_COLS, "usage_files", "missing_reason",
]


# --------------------------------------------------------------------------- #
# Setting vocabulary -- kept in step with visualize_forecasts.py
# --------------------------------------------------------------------------- #
SETTING_RENAME = {"no-limits": "do-it-all"}
SETTING_CANON = {
    "Numbers": "counts",
    "Numbers-Interventions": "counts-report-summaries",
    "counts-only": "counts",
}
FREE_SUFFIX = "-Free"


def setting_family(name: str) -> str:
    family = SETTING_RENAME.get(name, name)
    return SETTING_CANON.get(family, family)


def setting_label(family: str, *, online: bool, task: str) -> str | None:
    """The setting name used in the figures; None for the orchestrator, which
    serves the isolated-task and the all-tasks forecasts alike."""
    if task == ORCHESTRATOR:
        return None
    if family == "do-it-all":
        return family
    base = f"{family}-{'all-tasks' if task == ALL else 'isolated-task'}"
    return f"{base}{FREE_SUFFIX}" if online else base


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})")
RUN_ID_DATE_RE = re.compile(r"(\d{4})(\d{2})(\d{2})T\d{6}Z")
VERSION_SUFFIX_RE = re.compile(r"^(?P<base>.+?)(?:_v(?P<version>\d+))?\.jsonl$")


def read_jsonl(path: Path, must_contain: tuple[str, ...] = ()) -> Iterator[dict]:
    """Yield the JSON records of a file, skipping unparsable lines. With
    ``must_contain``, lines holding none of those substrings are skipped unparsed."""
    with path.open(errors="replace") as f:
        for line in f:
            if must_contain and not any(s in line for s in must_contain):
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                yield record


def rel(path: Path) -> str:
    """``path`` relative to ``DATA_ROOT``, so it starts with the repository's name."""
    return str(path.relative_to(DATA_ROOT))


def newest_versions(paths: list[Path]) -> dict[str, Path]:
    """Map each transcript name (without its ``_vN`` suffix) to its newest version."""
    newest: dict[str, tuple[int, Path]] = {}
    for path in paths:
        match = VERSION_SUFFIX_RE.match(path.name)
        if match is None:
            continue
        version = int(match.group("version") or 1)
        base = match.group("base")
        if base not in newest or version > newest[base][0]:
            newest[base] = (version, path)
    return {base: path for base, (_, path) in newest.items()}


def empty_row(**values) -> dict:
    row = dict.fromkeys(COLUMNS)
    row.update(values)
    return row


def number_attempts(rows: list[dict], per_run: bool) -> None:
    """Number the attempts per phase, date and task in launch order -- within each
    run (``run_id``) when ``per_run``. A row without a run (nothing was recorded)
    stands for the output itself."""
    groups = defaultdict(list)
    for row in rows:
        if row.get("run_id") is not None:
            key = (row["phase"], row["date"], row["task"]) + ((row["run_id"],) if per_run else ())
            groups[key].append(row)
    for group in groups.values():
        group.sort(key=lambda r: r.get("_start") or "")
        for i, row in enumerate(group, start=1):
            row.update(attempt=i, n_attempts=len(group), _producing_attempt=(i == len(group)))
    for row in rows:
        row.pop("_start", None)
        if row.get("run_id") is None:
            row["_producing_attempt"] = True


# --------------------------------------------------------------------------- #
# Codex
# --------------------------------------------------------------------------- #
def codex_usage(audit_dir: Path) -> dict:
    """Token columns, model and effort of the attempt recorded in ``audit_dir``."""
    info: dict = {"model": None, "reasoning_effort": None, "n_model_calls": None}
    totals: list[dict] = []           # distinct cumulative totals, one per model call
    rollouts = sorted((audit_dir / "session").rglob("*.jsonl"))
    for rollout in rollouts:
        for record in read_jsonl(rollout, must_contain=("turn_context", "token_count")):
            payload = record.get("payload") or {}
            if record.get("type") == "turn_context":
                info["model"] = info["model"] or payload.get("model")
                info["reasoning_effort"] = info["reasoning_effort"] or payload.get("effort")
            elif payload.get("type") == "token_count" and payload.get("info"):
                total = payload["info"].get("total_token_usage")
                if total and (not totals or total != totals[-1]):
                    totals.append(total)
    if totals:
        info["n_model_calls"] = len(totals)

    events = audit_dir / "events.jsonl"
    turns = []
    if events.is_file():
        turns = [r["usage"] for r in read_jsonl(events, must_contain=("turn.completed",))
                 if r.get("type") == "turn.completed" and isinstance(r.get("usage"), dict)]
    if turns:
        usage = {key: sum(t.get(key) or 0 for t in turns) for key in turns[0]}
        info["usage_files"] = rel(events)
    elif totals:
        usage = totals[-1]
        info["usage_files"] = ";".join(rel(r) for r in rollouts)
    else:
        info["missing_reason"] = "no events.jsonl usage and no session rollout"
        return info

    info.update(
        input_tokens=usage.get("input_tokens"),
        cached_input_tokens=usage.get("cached_input_tokens"),
        cache_write_input_tokens=usage.get("cache_write_input_tokens"),
        output_tokens=usage.get("output_tokens"),
        output_tokens_recorded=usage.get("output_tokens"),
        n_calls_output_missing=0,
        reasoning_output_tokens=usage.get("reasoning_output_tokens"),
        total_tokens=(usage.get("input_tokens") or 0) + (usage.get("output_tokens") or 0),
    )
    return info


def codex_task_rows(base: dict, audit_dir: Path) -> list[dict]:
    """The retained producing attempt of one Codex task run."""
    if not audit_dir.is_dir():
        return [empty_row(**base,
                          missing_reason=f"run folder {rel(audit_dir)} missing")]
    recorded = codex_usage(audit_dir)
    status = "completed" if recorded.get("total_tokens") is not None else None

    return [empty_row(**base, status=status, **recorded)]


def collect_codex_forecasts() -> list[dict]:
    rows = []
    for entry in read_jsonl(CODEX_INDEX_PATH):
        task = CODEX_TASK.get(entry["task"], entry["task"])
        family = setting_family(entry["setting"])
        base = dict(
            source="Codex", phase=FORECASTS, setting=family, mode=entry["mode"], task=task,
            setting_label=setting_label(family, online=entry["mode"] == "online", task=task),
            setting_raw=entry["setting"], date=entry["forecast_date"],
            has_output=True, run_id=entry["run_id"],
        )
        rows += codex_task_rows(base, CODEX_REPO / entry["audit_dir"])
    return rows


def codex_due_tasks(phase: str, manifest: dict) -> set[str]:
    """The tasks a summary phase's manifest says were due in that run."""
    if phase == "report-summaries":
        skipped = set(manifest.get("tasks_skipped_no_pending_reports") or [])
        return set(manifest.get("pending_reports_per_task") or {}) - skipped
    if phase == "weekly-research":
        return set(manifest.get("repository_agent_order") or [])
    if phase == "weekly-research-flexible":
        return set(manifest.get("auth_slots") or {})
    return {phase}                          # mobility-summary: a single task named like the phase


def run_date(run_id: str, manifest: dict) -> str | None:
    started = manifest.get("started_at_utc")
    if started:
        return started[:10]
    match = RUN_ID_DATE_RE.search(run_id)
    return "-".join(match.groups()) if match else None


def collect_codex_summaries() -> list[dict]:
    rows = []
    for run_dir in sorted(p for p in CODEX_AGENT_RUNS.iterdir() if p.is_dir()):
        for phase in SUMMARY_PHASES:
            phase_dir = run_dir / phase
            if not phase_dir.is_dir():
                continue
            manifest_path = phase_dir / "phase-manifest.json"
            manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
            due = codex_due_tasks(phase, manifest) if manifest else None
            ran = {p.name for p in phase_dir.iterdir() if p.is_dir()}
            for folder in sorted(ran | (due or set())):
                base = dict(
                    source="Codex", phase=phase, task=CODEX_SUMMARY_TASK.get(folder, folder),
                    date=run_date(run_dir.name, manifest), run_id=run_dir.name,
                    has_output=True if due is None else folder in due,
                )
                rows += codex_task_rows(base, phase_dir / folder)
    return rows


def collect_codex() -> list[dict]:
    return collect_codex_forecasts() + collect_codex_summaries()


# --------------------------------------------------------------------------- #
# Claude transcripts
# --------------------------------------------------------------------------- #
@dataclass
class Transcript:
    path: Path
    session_id: str | None = None
    agent_id: str | None = None                                 # set on a subagent's transcript
    start: str | None = None
    models: set[str] = field(default_factory=set)
    efforts: set[str] = field(default_factory=set)
    usage: dict[str, dict] = field(default_factory=dict)       # message id -> usage
    final: set[str] = field(default_factory=set)                # message ids with a final output count
    interrupted: bool = False                                   # hit a usage/spend limit
    launches: list[tuple[str, str]] = field(default_factory=list)  # (agentId, subagent type)

    @property
    def date(self) -> str | None:
        return self.start[:10] if self.start else None


def read_claude_transcript(path: Path) -> Transcript:
    t = Transcript(path)
    subagent_type: dict[str, str] = {}      # Agent tool_use id -> subagent type
    for record in read_jsonl(path):
        t.session_id = t.session_id or record.get("sessionId")
        t.agent_id = t.agent_id or record.get("agentId")
        stamp = record.get("timestamp")
        if stamp and (t.start is None or stamp < t.start):
            t.start = stamp
        message = record.get("message") if isinstance(record.get("message"), dict) else {}
        content = message.get("content") if isinstance(message.get("content"), list) else []

        if record.get("type") == "assistant":
            if message.get("model") == "<synthetic>":   # "You've hit your ... limit" notices
                t.interrupted = True
                continue
            if message.get("model"):
                t.models.add(message["model"])
            if record.get("effort"):
                t.efforts.add(record["effort"])
            key = message.get("id") or record.get("requestId") or record.get("uuid")
            usage = message.get("usage") or {}
            previous = t.usage.get(key)
            if previous is None or (usage.get("output_tokens") or 0) >= (previous.get("output_tokens") or 0):
                t.usage[key] = usage
            if message.get("stop_reason"):
                t.final.add(key)
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use" and block.get("name") in ("Agent", "Task"):
                    subagent_type[block.get("id")] = (block.get("input") or {}).get("subagent_type")

        elif record.get("type") == "user" and isinstance(record.get("toolUseResult"), dict):
            agent_id = record["toolUseResult"].get("agentId")
            if not agent_id or any(agent_id == a for a, _ in t.launches):
                continue
            tool_use_id = next((b.get("tool_use_id") for b in content
                                if isinstance(b, dict) and b.get("type") == "tool_result"), None)
            t.launches.append((agent_id, subagent_type.get(tool_use_id)))
    return t


def claude_token_columns(transcripts: list[Transcript]) -> dict:
    usages = [u for t in transcripts for u in t.usage.values()]
    total = lambda key: sum(u.get(key) or 0 for u in usages)
    cache_read, cache_write = total("cache_read_input_tokens"), total("cache_creation_input_tokens")
    input_tokens = total("input_tokens") + cache_read + cache_write
    recorded = total("output_tokens")
    output_missing = sum(len(set(t.usage) - t.final) for t in transcripts)
    output_tokens = recorded if output_missing == 0 else None
    return dict(
        input_tokens=input_tokens, cached_input_tokens=cache_read,
        cache_write_input_tokens=cache_write, output_tokens=output_tokens,
        output_tokens_recorded=recorded, n_calls_output_missing=output_missing,
        total_tokens=None if output_tokens is None else input_tokens + output_tokens,
        n_model_calls=len(usages),
        model=";".join(sorted({m for t in transcripts for m in t.models})) or None,
        reasoning_effort=";".join(sorted({e for t in transcripts for e in t.efforts})) or None,
        status="interrupted" if any(t.interrupted for t in transcripts) else "completed",
        usage_files=";".join(rel(t.path) for t in transcripts),
    )


def read_claude_transcripts(folder: Path) -> list[Transcript]:
    files = newest_versions(sorted(folder.rglob("*.jsonl")))
    return [read_claude_transcript(path) for path in files.values()]


def claude_rows(transcripts: list[Transcript], task_of: Callable[[str | None], str | None],
                base: Callable[..., dict], solo_task: str, expected: set[tuple[str, str]],
                label: str, sessions_are_runs: bool) -> list[dict]:
    """Rows for the sessions among ``transcripts`` and the subagents they launched,
    plus a NaN row for every expected ``(date, task)`` no transcript covers.

    ``task_of`` maps a subagent type to its task; a subagent without one is a
    helper and counts towards its session. A session that launches at least one
    task subagent gets an ``orchestrator`` row, one that doesn't did ``solo_task``
    itself. ``base(date, task, tasks)`` gives a row's identifying columns, with
    ``tasks`` the tasks an orchestrator row serves. With ``sessions_are_runs``,
    each session is a run of its own (attempts are counted within it); otherwise
    all sessions of a date are attempts at the same output."""
    agents = {t.agent_id: t for t in transcripts if t.agent_id}
    sessions = sorted((t for t in transcripts if not t.agent_id), key=lambda t: t.start or "")

    rows, used_agents = [], set()
    delegating = False
    for session in sessions:
        launched = [(agent_id, task_of(kind)) for agent_id, kind in session.launches]
        used_agents.update(agent_id for agent_id, _ in launched)
        tasks = [task for _, task in launched if task is not None]
        delegating |= bool(tasks)
        helpers = [agent_id for agent_id, task in launched if task is None]
        own = [(ORCHESTRATOR if tasks else solo_task, [session], helpers)]
        own += [(task, [], [agent_id]) for agent_id, task in launched if task is not None]
        for task, parts, agent_ids in own:
            missing = [a for a in agent_ids if a not in agents]
            row = base(session.date, task, tasks) | dict(run_id=session.session_id, _start=session.start)
            if missing:
                rows.append(empty_row(**row, missing_reason="subagent transcript missing: " + ", ".join(missing)))
            else:
                parts = parts + [agents[a] for a in agent_ids]
                row["_start"] = min(t.start or "" for t in parts)
                rows.append(empty_row(**row, **claude_token_columns(parts)))

    orphans = sorted(set(agents) - used_agents)
    if orphans:
        print(f"WARN: {label}: {len(orphans)} subagent transcript(s) not launched by any "
              f"session transcript, left out: {', '.join(orphans)}")

    # Due outputs without any transcript -> NaN rows.
    covered = {(r["date"], r["task"]) for r in rows}
    due = set(expected)
    due_by_date = defaultdict(list)
    for date, task in expected:
        due_by_date[date].append(task)
    if delegating or not sessions:
        due |= {(date, ORCHESTRATOR) for date in due_by_date}
    for date, task in sorted(due - covered):
        rows.append(empty_row(**base(date, task, due_by_date[date]),
                              missing_reason="no transcript for this date"))
    number_attempts(rows, per_run=sessions_are_runs)
    # Earlier attempts are useful pipeline provenance but are not part of the
    # producing-attempt token estimand requested by the evaluation.
    producing = [row for row in rows if row.pop("_producing_attempt", False)]
    return producing


# --------------------------------------------------------------------------- #
# Claude forecasts
# --------------------------------------------------------------------------- #
def forecast_task(subagent_type: str | None) -> str | None:
    if not subagent_type:
        return None
    return CLAUDE_SUBAGENT_TASK.get(subagent_type.removesuffix("-full"))


def claude_forecast_outputs(setting_dir: Path) -> set[tuple[str, str]]:
    """``(forecast_date, task)`` pairs with at least one forecast CSV."""
    outputs = set()
    for task in TASKS:
        for folder, label in ((setting_dir / "forecasts" / task, task),
                              (setting_dir / "forecasts" / ALL / task, ALL)):
            for csv in folder.glob("*.csv"):
                match = DATE_RE.match(csv.name)
                if match:
                    outputs.add((match.group(1), label))
    return outputs


def collect_claude_setting(setting_dir: Path) -> list[dict]:
    name = setting_dir.name.removeprefix("Ebola-Forecast-Claude-")
    online = name.endswith("-Full") or name == "no-limits"    # no-limits only ran online
    family = setting_family(name.removesuffix("-Full"))
    outputs = claude_forecast_outputs(setting_dir)
    output_dates = {date for date, _ in outputs}

    def base(date: str | None, task: str, _tasks=()) -> dict:
        return dict(
            source="Claude", phase=FORECASTS, setting=family, mode="online" if online else "offline",
            task=task, setting_label=setting_label(family, online=online, task=task),
            setting_raw=setting_dir.name, date=date,
            has_output=(date in output_dates) if task == ORCHESTRATOR else ((date, task) in outputs),
        )

    return claude_rows(read_claude_transcripts(setting_dir / "transcripts"), forecast_task, base,
                       solo_task=ALL, expected=outputs, label=setting_dir.name, sessions_are_runs=False)


# --------------------------------------------------------------------------- #
# Claude summaries
# --------------------------------------------------------------------------- #
def summary_task(subagent_type: str | None) -> str | None:
    return CLAUDE_SUMMARY_SUBAGENT_TASK.get(subagent_type) if subagent_type else None


def summary_output_tasks(path: str) -> list[str]:
    return next((tasks for prefix, tasks in CLAUDE_SUMMARY_OUTPUTS if path.startswith(prefix)), [])


def claude_summary_runs() -> set[tuple[str, str]]:
    """``(run date, task)`` pairs whose summary file changed in Ebola-Data-Claude's
    history. The run date is the commit's UTC date: the daily runs commit around
    02:30 UTC, the same day their session starts. (Commit subjects are no guide:
    many name the dates of the reports screened, not of the run.)"""
    if not (CLAUDE_DATA_REPO / ".git").is_dir():
        print(f"WARN: {rel(CLAUDE_DATA_REPO)} not cloned; Claude summary runs without a "
              "transcript can't be detected (clone it next to this repository)")
        return set()
    paths = sorted({prefix.rstrip("_") for prefix, _ in CLAUDE_SUMMARY_OUTPUTS})
    log = subprocess.run(
        ["git", "-C", str(CLAUDE_DATA_REPO), "log", CLAUDE_DATA_REF,
         "--format=%x00%aI", "--name-only", "--", *paths],
        capture_output=True, text=True, check=True, env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
    ).stdout
    runs = set()
    for commit in log.split("\x00")[1:]:
        stamp, *files = commit.strip("\n").split("\n")
        date = datetime.fromisoformat(stamp).astimezone(timezone.utc).strftime("%Y-%m-%d")
        runs |= {(date, task) for f in files for task in summary_output_tasks(f)}
    return runs


def summary_phase(tasks) -> str | None:
    """The phase of a summary task, or of the tasks an orchestrator launched."""
    phases = {SUMMARY_TASK_PHASE[t] for t in tasks if t in SUMMARY_TASK_PHASE}
    return "+".join(p for p in SUMMARY_PHASES if p in phases) or None


def collect_claude_summaries() -> list[dict]:
    if not CLAUDE_SUMMARY_TRANSCRIPTS.is_dir():
        print(f"WARN: {rel(CLAUDE_SUMMARY_TRANSCRIPTS)} missing; clone Ebola-Data-Claude next to this repository")
        return []
    runs = claude_summary_runs()
    run_dates = {date for date, _ in runs}

    def base(date: str | None, task: str, tasks=()) -> dict:
        return dict(
            source="Claude", phase=summary_phase(tasks if task == ORCHESTRATOR else [task]),
            task=task, setting_raw=CLAUDE_DATA_REPO.name, date=date,
            has_output=(date in run_dates) if task == ORCHESTRATOR else ((date, task) in runs),
        )

    return claude_rows(read_claude_transcripts(CLAUDE_SUMMARY_TRANSCRIPTS), summary_task, base,
                       solo_task=ORCHESTRATOR, expected=runs, label="Claude summaries",
                       sessions_are_runs=True)


def collect_claude() -> list[dict]:
    rows = []
    for setting_dir in sorted(CLAUDE_FORECASTS_ROOT.glob("Ebola-Forecast-Claude-*")):
        if setting_dir.is_dir():
            rows += collect_claude_setting(setting_dir)
    return rows + collect_claude_summaries()


