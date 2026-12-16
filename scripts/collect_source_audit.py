"""Audit documented source consultation in Claude and Codex forecast workflows.

Writes runs.csv, sources.csv, run_sources.csv and local_references.csv to
results/source_audit/. Uses the run inventory of collect_token_usage, but
parses original tool results independently. Classification is offline: it uses
the rules and cached publication metadata in data/source_rules/. No commands
from transcripts run. Runs dated after config.LAST_FORECAST_DATE are left out.

Run: python scripts/collect_source_audit.py   (about 7 minutes)
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

import collect_token_usage as inventory
import config
from forecast_code import claude_python_files, newest_python_versions
from forecast_reasoning import claude_reasoning_files
from local_citations import inventory_from_events, scan_documents, write_reference_tables
from source_audit import (Audit, SOURCE_CATEGORIES, PUBLICATION_FIELDS, SUMMARY_AGENT_LABELS, SUMMARY_PHASE_LABELS, classify, digest, jsonl, parse_citations, parse_claude, parse_codex, parse_manifest, parse_python_citations)

OUT = config.RESULTS / "source_audit"
STATES = ["available", "search_result", "accessed", "cited", "access_attempted",
          "access_failed", "indirect_reference"]
def codex_index() -> dict:
    return {(e["run_id"], e["setting"], e["mode"], inventory.CODEX_TASK.get(e["task"], e["task"])): e
            for e in inventory.read_jsonl(inventory.CODEX_INDEX_PATH)}


def make_runs(sources: list[str]) -> list[dict]:
    runs = []
    index = codex_index() if "Codex" in sources else {}
    for source in sources:
        print(f"Building {source} run inventory …", flush=True)
        rows = inventory.collect_claude() if source == "Claude" else inventory.collect_codex()
        for row in rows:
            if row.get("task") == inventory.ORCHESTRATOR or not row.get("has_output"):
                continue
            run = {key: row.get(key) or "" for key in ["source", "phase", "setting", "mode", "task",
                   "setting_raw", "date", "run_id", "attempt", "n_attempts", "model", "missing_reason"]}
            run["stage"] = "forecast" if row["phase"] == inventory.FORECASTS else "summary"
            run["stage_label"] = "Forecast agents" if run["stage"] == "forecast" else "Summary agents"
            run["prompt_scope"] = ("all_tasks" if row["task"] == "all" else "isolated_task") if run["stage"] == "forecast" else "summary_agent"
            run["agent_label"] = (SUMMARY_AGENT_LABELS.get(run["task"], run["task"].replace("_", " ").title())
                                  if run["stage"] == "summary"
                                  else run["task"].replace("_", " ").title() + " forecast agent")
            run["phase_label"] = (SUMMARY_PHASE_LABELS.get(run["phase"], run["phase"].replace("-", " ").title())
                                  if run["stage"] == "summary" else "Forecasting")
            key = "|".join(str(run[k]) for k in ["source", "phase", "setting_raw", "mode", "task", "date", "run_id", "attempt"])
            run.update(audit_run_id=digest(key), n_tool_calls=0, tool_logs_available=False,
                       log_files="", reasoning_files="", manifest_available=False, n_issues=0,
                       recorded_start="", issue_time="", generated_python_files="",
                       n_generated_python_files=0, _python_files=[])
            if source == "Claude":
                run["local_scope"] = source + ":" + (row.get("setting_raw") or "summaries")
                run["_logs"] = [inventory.DATA_ROOT / f for f in (row.get("usage_files") or "").split(";") if f]
                if run["stage"] == "forecast":
                    setting_dir = inventory.CLAUDE_FORECASTS_ROOT / run["setting_raw"]
                    run["_reasoning"] = claude_reasoning_files(setting_dir, run)
                    run["_python_files"] = claude_python_files(setting_dir, run)
                else:
                    run["_reasoning"] = []
            else:
                entry = index.get((run["run_id"], run["setting_raw"], run["mode"], run["task"]))
                if entry:
                    run["issue_time"] = entry.get("forecast_issue_time_utc", "")
                    directory = inventory.CODEX_REPO / entry["audit_dir"]
                    run["_reasoning"] = [inventory.CODEX_REPO / p for p in entry.get("reasoning_files", []) if p.endswith(".md")]
                    if run["stage"] == "forecast":
                        run["_python_files"] = sorted({inventory.CODEX_REPO / p
                            for p in entry.get("reasoning_code_files", []) if p.endswith(".py")})
                else:
                    task_folder = "mobility-summary" if run["task"] == "mobility" else run["task"]
                    directory = inventory.CODEX_AGENT_RUNS / run["run_id"] / run["phase"] / task_folder
                    run["_reasoning"] = []
                run["_directory"] = directory
                run["local_scope"] = "Codex:Ebola_data_Codex"
                run["_logs"] = [p for p in [directory / "events.jsonl", *sorted((directory / "session").rglob("*.jsonl"))] if p.is_file()]
            runs.append(run)
    # Keep deterministic ordering and prevent duplicate forecast-index rows inflating denominators.
    return sorted({r["audit_run_id"]: r for r in runs}.values(),
                  key=lambda r: tuple(str(r[k]) for k in ["source", "stage", "setting", "mode", "date", "task", "run_id"]))


def expand_claude_helpers(audit: Audit, run: dict) -> list[Path]:
    paths = list(run["_logs"])
    if not paths:
        return []
    folder = next((p for p in paths[0].parents if p.name == "transcripts"), paths[0].parent)
    versions = inventory.newest_versions(sorted(folder.rglob("*.jsonl")))
    seen, index = set(), 0
    while index < len(paths):
        path = paths[index]
        index += 1
        if path in seen:
            continue
        seen.add(path)
        for line, record in jsonl(path, audit.issues):
            result = record.get("toolUseResult")
            if not isinstance(result, dict) or not result.get("agentId"):
                continue
            agent = result["agentId"]
            child = versions.get("agent-" + agent)
            if child and child not in paths:
                paths.append(child)
            elif not child:
                audit.issue(run, path, line, "helper_transcript_missing", agent)
    return list(dict.fromkeys(paths))


def extract_run(audit: Audit, run: dict):
    before = len(audit.issues)
    event_start = len(audit.events)
    paths = expand_claude_helpers(audit, run) if run["source"] == "Claude" else run["_logs"]
    run["tool_logs_available"] = any(p.is_file() and p.stat().st_size for p in paths)
    run["log_files"] = ";".join(audit.relative(p) for p in paths)
    run["reasoning_files"] = ";".join(audit.relative(p) for p in run["_reasoning"] if p.is_file())
    if run["source"] == "Claude":
        for path in paths:
            parse_claude(audit, run, path)
    else:
        directory = run["_directory"]
        parse_codex(audit, run, directory)
        manifest = directory / "input-manifest.json"
        if manifest.is_file():
            run["manifest_available"] = True
            parse_manifest(audit, run, manifest)
    documents = {audit.relative(p): p.read_text(errors="replace")
                 for p in run["_reasoning"] if p.is_file()}
    references = scan_documents(run, documents, inventory_from_events(audit.events[event_start:]),
                                run.get("_citation_input_paths", set()), classifier=classify)
    for path in run["_reasoning"]:
        if path.is_file():
            parse_citations(audit, run, path, local_records=[r for r in references
                            if r["reasoning_file"] == audit.relative(path)])
    collect_python_citations(audit, run)
    # Presence of a file is weaker than observed tool records.
    run["tool_logs_available"] = run["tool_logs_available"] and run["n_tool_calls"] > 0
    for issue in audit.issues[before:]:
        issue.setdefault("audit_run_id", run["audit_run_id"])
        if issue.get("file"):
            issue["file"] = audit.relative(Path(issue["file"]))
    run["n_issues"] = len(audit.issues) - before


def collect_python_citations(audit: Audit, run: dict) -> None:
    """Scan saved code outputs and run-specific write snapshots, web references only."""
    records = run.setdefault("_python_citation_records", [])
    if run.get("stage") != "forecast":
        return
    root = (inventory.CLAUDE_FORECASTS_ROOT / run["setting_raw"] if run["source"] == "Claude"
            else inventory.CODEX_REPO)
    saved = set()
    for path in run.get("_python_files", []):
        if not path.is_file():
            audit.issue(run, path, 0, "generated_python_file_missing", str(path))
            continue
        text = path.read_text(errors="replace")
        count = parse_python_citations(audit, run, path, text=text)
        relative = str(path.relative_to(root))
        saved.add(re.sub(r"_v\d+(?=\.py$)", "", relative))
        records.append(dict(audit_run_id=run["audit_run_id"], code_file=audit.relative(path),
                            origin="saved_file", evidence_file=audit.relative(path), line=0,
                            sha256=hashlib.sha256(text.encode()).hexdigest(), n_web_citations=count))
    snapshots = run.get("_python_writes", {})
    for path in newest_python_versions([Path(p) for p in snapshots]):
        if re.sub(r"_v\d+(?=\.py$)", "", str(path)) in saved:
            continue
        item = snapshots[str(path)]
        count = parse_python_citations(audit, run, item["log"], text=item["text"],
                                       write_line=item["line"], generated_file=str(path))
        records.append(dict(audit_run_id=run["audit_run_id"], code_file=str(path),
                            origin="saved_write", evidence_file=audit.relative(item["log"]),
                            line=item["line"], sha256=hashlib.sha256(item["text"].encode()).hexdigest(),
                            n_web_citations=count))
    run["generated_python_files"] = ";".join(r["code_file"] for r in records)
    run["n_generated_python_files"] = len(records)


def run_source_table(audit: Audit) -> pd.DataFrame:
    groups = defaultdict(list)
    for event in audit.events:
        groups[event["audit_run_id"], event["source_id"]].append(event)
    rows = []
    for (run_id, sid), events in sorted(groups.items()):
        states = {e["evidence_type"] for e in events}
        timestamps = sorted(e["timestamp"] for e in events if e["timestamp"] and e["evidence_type"] == "accessed")
        rows.append({"audit_run_id": run_id, "source_id": sid,
                     **{state: state in states for state in STATES},
                     "n_evidence_records": len(events), "first_recorded_access": timestamps[0] if timestamps else "",
                     "last_recorded_access": timestamps[-1] if timestamps else ""})
    return pd.DataFrame(rows, columns=["audit_run_id", "source_id", *STATES, "n_evidence_records",
                                      "first_recorded_access", "last_recorded_access"])


def main():
    runs = [run for run in make_runs(["Claude", "Codex"])
            if pd.Timestamp(run["date"]) <= config.LAST_FORECAST_DATE]
    OUT.mkdir(parents=True, exist_ok=True)
    audit = Audit(inventory.DATA_ROOT, include_presumed=True)
    for i, run in enumerate(runs, 1):
        extract_run(audit, run)
        if i % 50 == 0 or i == len(runs):
            print(f"Extracted {i}/{len(runs)} runs; {len(audit.events)} evidence records", flush=True)
    runs_df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in runs]).fillna("")
    sources_df = pd.DataFrame(audit.sources.values(), columns=["source_id", "canonical_locator", "example_locator", "classification_locator",
        "source_scope", "location_type", "title", "publisher", "publisher_type", "material",
        "source_category", "source_category_rule", "topic_hints", "classification_rule", *PUBLICATION_FIELDS])
    if not sources_df["source_category"].isin(SOURCE_CATEGORIES).all():
        raise ValueError("Every source must have exactly one recognized source category")
    for name, table in {"runs": runs_df, "sources": sources_df, "run_sources": run_source_table(audit)}.items():
        table.to_csv(OUT / f"{name}.csv", index=False)
    write_reference_tables(audit.local_reference_records, OUT)
    print(f"Wrote {len(runs)} runs, {len(sources_df)} source IDs and {len(audit.events)} evidence records to {OUT}")


if __name__ == "__main__":
    main()
