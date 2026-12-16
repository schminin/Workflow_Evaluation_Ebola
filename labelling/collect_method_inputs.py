"""Build trimmed inputs for classifying DRC numbers forecasts.

For each numbers/all forecast run (final attempt) with a saved explanation, writes one
Markdown file: run metadata, automatic code signals, the saved explanation(s),
and saved Python scripts plus Python/R code the run executed or wrote. Tool outputs, data reads,
duplicate code and written forecast/explanation files are left out. Labelling
follows labelling/forecast_method_classification_prompt.md; labels are checked
and merged here. Everything is written to labelling/work/ (see labelling/README.md).

Needs results/source_audit/runs.csv (run scripts/collect_source_audit.py first).

Run: python labelling/collect_method_inputs.py
     python labelling/collect_method_inputs.py --status --from 2026-07-27 --to 2026-08-04
     python labelling/collect_method_inputs.py --status --sample validation
     python labelling/collect_method_inputs.py --export
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
from pathlib import Path

import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import config  # noqa: E402
from forecast_code import claude_python_files  # noqa: E402
from forecast_reasoning import reasoning_files_for_run  # noqa: E402
from method_codebook import (CENTRAL, CENTRAL_COMPONENTS, CODEBOOK_VERSION, COMPUTATION,  # noqa: E402
                             CONFIDENCE, FLAGS, METRICS, PARAMETER_SELECTION,
                             PARAMETER_SOURCES, SPATIAL, UNCERTAINTY)

ROOT = config.ROOT
DATA_ROOT = config.DATA_ROOT  # holds the cloned data repos; runs.csv paths are relative to it
RUNS = config.RESULTS / "source_audit" / "runs.csv"
OUT = ROOT / "labelling" / "work"
INPUTS = OUT / "inputs"
LABELS = OUT / "labels"
INDEX = INPUTS / "index.csv"
SOURCE_TASKS = ["numbers", "all"]
VALIDATION_DATE = "2026-10-06"
CODE_SUFFIXES = (".py", ".R", ".r", ".jl")
MAX_LINE = 400  # longer lines are almost always data literals
CHARS_PER_TOKEN = 3.5

# Further codebook rules; forecast_method_classification_prompt.md defines them.
UNCERTAINTY_MISSING = {"none_stated", "none", "unclear"}
RECORD_FIELDS = {"task", "country", "metric", "central_method", "central_method_other",
                 "parameter_selection", "parameter_selection_other", "uncertainty_methods",
                 "computation", "flags", "misc", "evidence", "confidence", "notes"}
EVIDENCE_FIELDS = {"central_method", "parameter_selection", "uncertainty_methods", "computation",
                   "spatial_information"}
# Each record's misc field: spatial use in this metric's forecast and every cited publication.
MISC_FIELDS = ["literature", "spatial_information"]
LITERATURE_FIELDS = ["citation", "location", "use"]
LITERATURE_USE = ["implemented", "numbers_forecast", "mentioned_only", "unclear"]
LOCATION_RE = re.compile(r"(?:explanation|code block \d+) L\d+")

SIGNALS = {
    "random_sampling": r"np\.random|default_rng|\brng\.|\brandom\.(?:gauss|random|choices?|sample|uniform|"
                       r"normalvariate|lognormvariate|gammavariate|betavariate)\(|\.rvs\(|\br(?:nbinom|pois|norm|gamma|lnorm)\(",
    "distribution_functions": r"\.(?:ppf|isf|cdf|sf|pmf|inv_cdf)\(|NormalDist|\bq(?:nbinom|pois|norm|gamma|lnorm)\(|scipy\.stats|from scipy import stats",
    "model_fitting": r"polyfit|linregress|lstsq|curve_fit|minimize\(|statsmodels|\bglm\(|\blm\(|LinearRegression|optimize\.",
    "many_iterations": r"range\(\s*(?:\d{3,}|n_?sims?|n_?draws?|n_?samples?|N_?SIMS?|NSIM\w*|N_?DRAWS?)\b",
}
HEREDOC_RE = re.compile(r"<<-?\s*['\"]?(\w+)['\"]?[^\n]*\n(.*?)\n[ \t]*\1[ \t]*(?:\n|$)", re.S)
RUNNER_RE = re.compile(r"\b(?:python[\d.]*|Rscript)\b")
SCRIPT_RUN_RE = re.compile(r"\b(?:python[\d.]*|Rscript)\s+(?:-\S+\s+)*([^\s;&|<>'\"]+\.(?:py|R|r|jl))\b")
FORECAST_CSV_RE = re.compile(r"(?:^|/)forecasts/\S*\.csv\b")
CSV_WRITE_RE = re.compile(r"to_csv|csv\.writer|DictWriter|write_text|write\.csv|open\([^)]*['\"][wa]")
PATCH_STRING_RE = re.compile(r'"(\*\*\* Begin Patch(?:[^"\\]|\\.)*)"')
PATCH_TEMPLATE_RE = re.compile(r"`(\*\*\* Begin Patch[^`]*)`")


def shell_body(command: str) -> str:
    """Unwrap the ``bash -lc "..."`` shell wrapper from Codex command_execution events."""
    try:
        words = shlex.split(command)
    except ValueError:
        return command
    if len(words) >= 3 and Path(words[0]).name in {"bash", "sh"} and "c" in words[1]:
        return words[2]
    return command


def saved_python_files_for_run(run: dict, data_root: Path) -> list[Path]:
    """Saved scripts for method inputs, using the source audit's attribution.

    Claude is discovered by date/task; Codex uses its explicitly indexed saved
    files from the audit. Transcript-write entries have workspace-relative or
    temporary paths and must not be replaced by a later checkout's shared file.
    """
    if run.get("stage", "forecast") != "forecast":
        return []
    if run["source"] == "Claude":
        return claude_python_files(data_root / run["setting_raw"], run)
    repo = data_root / "Ebola_data_Codex"
    paths = [data_root / name for name in run.get("generated_python_files", "").split(";") if name]
    return sorted({p for p in paths if p.is_relative_to(repo) and p.suffix == ".py" and p.is_file()})


def jsonl(path: Path):
    with path.open(errors="replace") as stream:
        for line in stream:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                yield record


def relative(path: str) -> str:
    """Strip workspace roots such as /home/user/<repo>/ or /work/."""
    return re.sub(r"^(?:/home/user/[^/]+/|/work/|\./)", "", path)


def shell_code(command: str) -> tuple[list[tuple[str, str]], list[str]]:
    """Code bodies a shell command ran or wrote, and script files it executed."""
    command = shell_body(command)
    blocks = []
    for match in HEREDOC_RE.finditer(command):
        before = command[:match.start()].rsplit("\n", 1)[-1]
        if RUNNER_RE.search(before):
            blocks.append(("ran: " + before.strip()[:100], match.group(2)))
        elif target := re.search(r">\s*(\S+\.(?:py|R|r|jl))\b", before):
            blocks.append(("wrote " + relative(target.group(1)), match.group(2)))
    rest = HEREDOC_RE.sub("\n", command)
    for match in re.finditer(r"\b(python[\d.]*|Rscript)\s+(?:-\w+\s+)*?-[ce]\s", rest):
        try:
            words = shlex.split(rest[match.start():])
            flag = next(i for i, w in enumerate(words) if w in ("-c", "-e"))
            blocks.append((f"ran: {words[0]} {words[flag]}", words[flag + 1]))
        except (ValueError, StopIteration, IndexError):
            continue
    return blocks, [relative(m.group(1)) for m in SCRIPT_RUN_RE.finditer(rest)]


def patch_files(patch: str) -> list[tuple[str, str]]:
    """Code files an apply_patch patch adds (full text) or updates (diff hunks)."""
    blocks, current, lines = [], None, []
    for line in patch.split("\n") + ["*** End Patch"]:
        header = re.match(r"\*\*\* (Add|Update|Delete) File: (.+)", line)
        if header or line.startswith("*** End Patch"):
            if current and current[1].endswith(CODE_SUFFIXES) and lines:
                kind, path = current
                text = ("\n".join(l[1:] for l in lines if l.startswith("+")) if kind == "Add"
                        else "\n".join(lines))
                blocks.append((("wrote " if kind == "Add" else "patched (diff) ") + relative(path), text))
            current, lines = (header.group(1), header.group(2).strip()) if header else None, []
        elif current and not line.startswith("*** Move to:"):
            lines.append(line)
    return blocks


def patches_in(text: str) -> list[str]:
    found = []
    for match in PATCH_STRING_RE.finditer(text):
        try:
            found.append(json.loads('"' + match.group(1).replace("\\'", "'").replace("\\`", "`") + '"'))
        except ValueError:
            continue
    found += [m.group(1) for m in PATCH_TEMPLATE_RE.finditer(text)]
    if text.lstrip().startswith("*** Begin Patch"):
        found.append(text)
    return found


def run_code(run: dict) -> tuple[list[tuple[str, str]], list[str], set[str]]:
    """Code blocks, executed script paths and forecast-CSV write mechanisms of one run."""
    blocks, executed, csv_writes = [], [], set()
    for log in (run["log_files"] or "").split(";"):
        path = DATA_ROOT / log
        if not log or not path.is_file():
            continue
        for record in jsonl(path):
            if run["source"] == "Claude":
                for block in (record.get("message") or {}).get("content") or []:
                    if not isinstance(block, dict) or block.get("type") != "tool_use":
                        continue
                    name, args = block.get("name"), block.get("input") or {}
                    target = relative(args.get("file_path", ""))
                    if name == "Bash":
                        found, ran = shell_code(args.get("command", ""))
                        blocks += found
                        executed += ran
                        if FORECAST_CSV_RE.search(args.get("command", "")) and re.search(r"cat\s*>", args.get("command", "")):
                            csv_writes.add("typed")
                    elif name in ("Write", "Edit", "MultiEdit") and FORECAST_CSV_RE.search(target):
                        csv_writes.add("typed")
                    elif name == "Write" and target.endswith(CODE_SUFFIXES):
                        blocks.append(("wrote " + target, args.get("content", "")))
                    elif name == "Edit" and target.endswith(CODE_SUFFIXES):
                        blocks.append(("edited " + target + " (replacement text)", args.get("new_string", "")))
                    elif name == "MultiEdit" and target.endswith(CODE_SUFFIXES):
                        blocks += [("edited " + target + " (replacement text)", e.get("new_string", ""))
                                   for e in args.get("edits", [])]
            elif path.name == "events.jsonl":
                item = record.get("item") or {}
                if record.get("type") != "item.completed":
                    continue
                if item.get("type") == "command_execution":
                    found, ran = shell_code(item.get("command", ""))
                    blocks += found
                    executed += ran
                elif item.get("type") == "file_change" and any(
                        FORECAST_CSV_RE.search(c.get("path", "")) for c in item.get("changes", [])):
                    csv_writes.add("typed")
            else:
                payload = record.get("payload") or {}
                if payload.get("type") in ("custom_tool_call", "function_call"):
                    for patch in patches_in(str(payload.get("input") or payload.get("arguments") or "")):
                        blocks += patch_files(patch)
    if any(CSV_WRITE_RE.search(code) and "forecasts" in code for _, code in blocks):
        csv_writes.add("script")
    return blocks, executed, csv_writes


def shorten(code: str) -> str:
    return "\n".join(line if len(line) <= MAX_LINE else line[:120] + f" … [line of {len(line)} characters shortened]"
                     for line in code.strip("\n").split("\n"))


def render(run: dict) -> tuple[str, dict]:
    blocks, executed, csv_writes = run_code(run)
    distinct: dict[str, list] = {}
    for label, code in blocks:
        if code.strip():
            key = hashlib.sha256(code.strip().encode()).hexdigest()
            entry = distinct.setdefault(key, [[], code, 0])
            if label not in entry[0]:
                entry[0].append(label)
            entry[2] += 1
    written = {match.group(1) for label, _ in blocks
               if (match := re.match(r"(?:wrote |edited |patched \(diff\) )(\S+)", label))}
    # Scripts the run executed but did not write in its own logs: use the repository copy if there is one.
    repo = DATA_ROOT / (run["setting_raw"] if run["source"] == "Claude" else "Ebola_data_Codex")
    for script in dict.fromkeys(executed):
        if script in written or script.rsplit("/", 1)[-1] in {w.rsplit("/", 1)[-1] for w in written}:
            continue
        on_disk = repo / script
        if on_disk.is_file():
            code = on_disk.read_text(errors="replace")
            label = f"executed {script} (repository copy; not written in this run's logs, may differ)"
            entry = distinct.setdefault(hashlib.sha256(code.strip().encode()).hexdigest(), [[], code, 0])
            if label not in entry[0]:
                entry[0].append(label)
            entry[2] += 1
        else:
            distinct.setdefault("missing:" + script, [[f"executed {script} (content not found)"], "", 1])
    # Saved scripts are available even without transcripts. Append them so
    # existing log-derived code blocks keep their numbering; identical content
    # shares a block and retains both provenance labels.
    saved_scripts = saved_python_files_for_run(run, DATA_ROOT)
    for path in saved_scripts:
        code = path.read_text(errors="replace")
        if not code.strip():
            continue
        label = f"saved forecast script {path.relative_to(DATA_ROOT)} (execution not established)"
        entry = distinct.setdefault(hashlib.sha256(code.strip().encode()).hexdigest(), [[], code, 0])
        if label not in entry[0]:
            entry[0].append(label)
            entry[2] += 1
    code_text = "\n".join(code for _, code, _ in distinct.values())
    signals = {name: bool(re.search(pattern, code_text)) for name, pattern in SIGNALS.items()}
    csv_write = {frozenset(): "not found in the logs", frozenset({"typed"}): "typed into the file (edit/patch)",
                 frozenset({"script"}): "written by a script", frozenset({"typed", "script"}): "both typed and script-written"
                 }[frozenset(csv_writes)]
    lines = [f"# Forecast run {run['audit_run_id']}", "",
             f"- codebook version: {CODEBOOK_VERSION}",
             f"- model: {run['source']}",
             f"- forecast date: {run['date']}",
             f"- setting: {run['setting']} · {run['mode']} · {run['prompt_scope'].replace('_', ' ')}",
             f"- source task: {run['task']}",
             "- tasks to label: numbers",
             "- country to label: DRC",
             "- metrics to label: cases, deaths (one record each)",
             "- misc per record: spatial use in that metric's forecast and every cited paper",
             f"- run id: {run['run_id']}",
             f"- tool logs available: {'yes' if run['tool_logs_available'] else 'no'}", "",
             "Shared explanations/code may include other countries or tasks. Label only DRC numbers.", "",
             "## Automatic signals (from the code below; for cross-checking only)", "",
             "These signals cover the whole run, including other tasks in all-task runs.", "",
             f"- forecast CSV: {csv_write}",
             *[f"- {name.replace('_', ' ')} in code: {'yes' if value else 'no'}" for name, value in signals.items()],
             f"- code blocks: {len(distinct)} distinct ({sum(c for _, _, c in distinct.values())} occurrences)", "",
             "## Script execution references", "",
             "Invocations found in tool calls; tool outputs are omitted, so success is not verified.",
             *([f"- {script}" for script in dict.fromkeys(executed)] or ["- No script-file invocation found; inline code may appear below."]),
             "", "## Saved forecast explanation", ""]
    for reasoning in run["reasoning_files"].split(";"):
        lines += [f"### {reasoning}", "", (DATA_ROOT / reasoning).read_text(errors="replace").strip(), ""]
    lines += ["## Code executed or written by the run", ""]
    if not run["tool_logs_available"]:
        lines += ["No tool logs are available for this run.", ""]
    if saved_scripts:
        lines += ["Saved forecast scripts are included below; their presence does not establish execution.", ""]
    for number, (provenance, code, count) in enumerate(distinct.values(), 1):
        lines += [f"### Code block {number}: {'; '.join(provenance)}" + (f" (×{count})" if count > 1 else ""), ""]
        lines += (["````", shorten(code), "````", ""] if code else ["(content not found)", ""])
    text = "\n".join(lines) + "\n"
    meta = {"csv_write": csv_write, **signals, "n_code_blocks": len(distinct), "chars": len(text),
            "est_tokens": round(len(text) / CHARS_PER_TOKEN),
            "saved_python_files": ";".join(str(p.relative_to(DATA_ROOT)) for p in saved_scripts)}
    return text, meta


def validation_sample(index: pd.DataFrame) -> set[str]:
    """Every numbers/all run of the validation forecast date."""
    return set(index.loc[index.date.eq(VALIDATION_DATE) & index.task.isin(SOURCE_TASKS), "audit_run_id"])


def build():
    runs = pd.read_csv(RUNS, dtype=str, keep_default_na=False)
    runs["tool_logs_available"] = runs["tool_logs_available"].eq("True")
    runs = runs[runs["stage"].eq("forecast") & runs["task"].isin(SOURCE_TASKS)].copy()
    runs["reasoning_files"] = [";".join(str(p.relative_to(DATA_ROOT)) for p in reasoning_files_for_run(run, DATA_ROOT))
                               for run in runs.to_dict("records")]
    runs = runs[runs["reasoning_files"].ne("")]
    if runs.empty:
        raise SystemExit("No numbers/all forecast runs with saved explanations were found.")
    rows = []
    for i, run in enumerate(runs.to_dict("records"), 1):
        text, meta = render(run)
        name = f"{run['source']}_{run['setting']}_{run['mode']}_{run['task']}_{run['audit_run_id']}.md"
        path = INPUTS / run["date"] / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        rows.append({k: run[k] for k in ["audit_run_id", "source", "date", "setting", "mode", "prompt_scope", "task",
                                         "run_id", "tool_logs_available", "reasoning_files"]}
                    | {"codebook_version": CODEBOOK_VERSION, "tasks_to_label": "numbers",
                       "country_to_label": "DRC", "metrics_to_label": ";".join(METRICS),
                       "input_file": str(path.relative_to(ROOT))} | meta)
        if i % 100 == 0:
            print(f"{i}/{len(runs)} runs", flush=True)
    index = pd.DataFrame(rows).sort_values(["date", "source", "setting", "mode", "task"])
    index["validation_sample"] = index["audit_run_id"].isin(validation_sample(index))
    index.to_csv(INDEX, index=False)
    LABELS.mkdir(parents=True, exist_ok=True)
    print(f"Wrote {len(index)} inputs ({index.est_tokens.sum() / 1e6:.1f}M estimated tokens) to {INPUTS}")
    print(index.groupby("date").agg(runs=("audit_run_id", "size"), est_tokens=("est_tokens", "sum")).to_string())
    print(f"Validation sample: {int(index.validation_sample.sum())} runs; labels: {LABELS}")


def check_label_file(path: Path, expected: dict[str, str]) -> tuple[list[dict], list[str]]:
    """Validate the current schema, record coverage and label combinations."""
    try:
        data = json.loads(path.read_text())
    except (ValueError, OSError) as error:
        return [], [f"{path.name}: cannot read JSON ({error})"]
    if not isinstance(data, dict):
        return [], [f"{path.name}: top level must be an object"]
    if data.get("codebook_version") != CODEBOOK_VERSION:
        return [], [f"{path.name}: expected codebook_version={CODEBOOK_VERSION!r}; relabel using the current prompt"]
    run_id, problems = data.get("audit_run_id"), []
    if not isinstance(run_id, str) or run_id not in expected:
        return [], [f"{path.name}: unknown audit_run_id {run_id!r}"]
    if path.stem != run_id:
        problems.append(f"{path.name}: filename must match audit_run_id")
    fields = {"codebook_version", "audit_run_id", "input_file", "labelled_by", "records"}
    if set(data) != fields:
        problems.append(f"{path.name}: top-level fields must be {sorted(fields)}")
    if data.get("input_file") != expected[run_id]:
        problems.append(f"{path.name}: input_file does not match the index")
    if not isinstance(data.get("labelled_by"), str) or not data["labelled_by"].strip():
        problems.append(f"{path.name}: labelled_by must be a non-empty string")
    records = data.get("records")
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        return [], problems + [f"{path.name}: records must be a list of objects"]
    if len(records) != 2 or sorted(str(r.get("metric")) for r in records) != sorted(METRICS):
        problems.append(f"{path.name}: expected exactly one cases and one deaths record")
    for r in records:
        where = f"{path.name} [{r.get('metric')}]"
        if set(r) != RECORD_FIELDS:
            problems.append(f"{where}: record fields must be {sorted(RECORD_FIELDS)}")
        if r.get("task") != "numbers" or r.get("country") != "DRC":
            problems.append(f"{where}: task must be numbers and country must be DRC")
        if not isinstance(r.get("notes"), str):
            problems.append(f"{where}: notes must be a string (may be empty)")
        evidence = r.get("evidence")
        if (not isinstance(evidence, dict) or set(evidence) != EVIDENCE_FIELDS or
                any(not isinstance(v, str) or not v.strip() for v in evidence.values())):
            problems.append(f"{where}: evidence must contain exactly {len(EVIDENCE_FIELDS)} non-empty strings: {sorted(EVIDENCE_FIELDS)}")
        before = len(problems)
        for field, allowed, many in [("central_method", CENTRAL, False),
                                     ("central_method_other", CENTRAL_COMPONENTS, True),
                                     ("parameter_selection", PARAMETER_SELECTION, False),
                                     ("parameter_selection_other", PARAMETER_SOURCES, True),
                                     ("uncertainty_methods", UNCERTAINTY, True),
                                     ("computation", COMPUTATION, False), ("flags", FLAGS, True),
                                     ("confidence", CONFIDENCE, False)]:
            value = r.get(field)
            values = value if isinstance(value, list) else [value]
            if ((many and not isinstance(value, list)) or
                    (not many and not isinstance(value, str)) or
                    any(not isinstance(v, str) or v not in allowed for v in values)):
                problems.append(f"{where}: {field}={value!r} not in {allowed}")
            elif many and len(values) != len(set(values)):
                problems.append(f"{where}: {field} contains duplicates")
        problems += check_misc(r.get("misc"), where)
        if len(problems) != before:
            continue
        central, other = r["central_method"], r["central_method_other"]
        parameter_selection, parameter_other = r["parameter_selection"], r["parameter_selection_other"]
        uncertainty, flags = r["uncertainty_methods"], r["flags"]
        spatial, papers = r["misc"]["spatial_information"], r["misc"]["literature"]
        if central in other:
            problems.append(f"{where}: central_method_other must exclude central_method")
        if central == "mixed" and len(other) < 2:
            problems.append(f"{where}: mixed central_method needs at least two component methods")
        if parameter_selection == "mixed":
            if len(parameter_other) < 2:
                problems.append(f"{where}: mixed parameter_selection needs at least two parameter sources")
        elif parameter_other:
            problems.append(f"{where}: parameter_selection_other must be empty unless parameter_selection is mixed")
        if not uncertainty:
            problems.append(f"{where}: uncertainty_methods is empty")
        if not flags:
            problems.append(f"{where}: flags is empty; use none or unclear")
        elif "none" in flags and len(flags) > 1:
            problems.append(f"{where}: flags none must be the only entry")
        if (central == "none") != (r["computation"] == "none"):
            problems.append(f"{where}: central_method and computation are none only together")
        if central == "none" and (other or parameter_selection != "none" or uncertainty != ["none"] or
                                  flags != ["none"] or spatial != ["none"] or
                                  any(paper["use"] != "mentioned_only" for paper in papers)):
            problems.append(f"{where}: a metric without a submitted forecast is none in every field "
                            "and its publications are mentioned_only")
        if "error_calibrated" in uncertainty and "previous_forecast_scoring" not in flags:
            problems.append(f"{where}: error_calibrated requires previous_forecast_scoring")
        if "cfr_based_deaths" in flags and r.get("metric") != "deaths":
            problems.append(f"{where}: cfr_based_deaths is only valid for deaths")
        if central == "external_model" and "external_model_reference" in flags:
            problems.append(f"{where}: external_model_reference is only for non-primary external references")
        ambiguous = (central == "unclear" or parameter_selection == "unclear" or
                     r["computation"] == "unclear" or "unclear" in uncertainty + flags + spatial)
        if ambiguous and r["confidence"] != "low":
            problems.append(f"{where}: unclear labels require low confidence")
        needs_notes = (central in ("mixed", "unclear") or parameter_selection in ("mixed", "unclear") or
                       r["computation"] in ("mixed", "unclear") or
                       bool(set(uncertainty) & UNCERTAINTY_MISSING) or "unclear" in flags + spatial or
                       r["confidence"] == "low")
        if needs_notes and not str(r.get("notes") or "").strip():
            problems.append(f"{where}: mixed/missing/unclear or low-confidence labels require notes")
    if problems:
        return [], problems
    cited = [{paper["citation"].strip().casefold() for paper in r["misc"]["literature"]} for r in records]
    if cited[0] != cited[1]:
        return [], [f"{path.name}: both records must list the same publications (only use may differ)"]
    run = {"audit_run_id": run_id, "codebook_version": CODEBOOK_VERSION, "labelled_by": data["labelled_by"]}
    return [run | r for r in records], problems


def check_misc(misc, where: str) -> list[str]:
    """Validate a record's misc field: its spatial use (F1) and the cited literature (F2)."""
    if not isinstance(misc, dict) or set(misc) != set(MISC_FIELDS):
        return [f"{where}: misc must be an object with fields {MISC_FIELDS}"]
    spatial, problems = misc["spatial_information"], []
    if not isinstance(spatial, list) or any(not isinstance(v, str) or v not in SPATIAL for v in spatial):
        problems.append(f"{where}: misc.spatial_information={spatial!r} not in {SPATIAL}")
    elif not spatial:
        problems.append(f"{where}: misc.spatial_information is empty; use none or unclear")
    elif len(spatial) != len(set(spatial)):
        problems.append(f"{where}: misc.spatial_information contains duplicates")
    elif len(spatial) > 1 and {"none", "spatial_context"} & set(spatial):
        problems.append(f"{where}: misc.spatial_information none/spatial_context must be the only entry")
    return problems + check_literature(misc["literature"], f"{where} misc.literature")


def check_literature(papers, where: str) -> list[str]:
    """Validate misc.literature: one entry per explicitly mentioned publication."""
    if not isinstance(papers, list) or not all(isinstance(paper, dict) for paper in papers):
        return [f"{where}: literature must be a list of objects ([] if no publication is mentioned)"]
    problems, seen = [], set()
    for number, paper in enumerate(papers, 1):
        entry = f"{where} #{number}"
        if set(paper) != set(LITERATURE_FIELDS):
            problems.append(f"{entry}: fields must be {LITERATURE_FIELDS}")
            continue
        citation, location = paper["citation"], paper["location"]
        if not isinstance(citation, str) or not citation.strip():
            problems.append(f"{entry}: citation must be a non-empty string")
        elif citation.strip().casefold() in seen:
            problems.append(f"{entry}: duplicate citation {citation!r}; keep one entry per publication")
        else:
            seen.add(citation.strip().casefold())
        if not isinstance(location, str) or not LOCATION_RE.fullmatch(location):
            problems.append(f"{entry}: location must be 'explanation L<line>' or 'code block <n> L<line>'")
        if paper["use"] not in LITERATURE_USE:
            problems.append(f"{entry}: use={paper['use']!r} not in {LITERATURE_USE}")
    return problems


def read_index(path: Path | None = None) -> pd.DataFrame:
    path = INDEX if path is None else path
    index = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"codebook_version", "task", "tasks_to_label", "country_to_label", "metrics_to_label"}
    if (not required.issubset(index.columns) or
            not index.codebook_version.eq(CODEBOOK_VERSION).all() or
            not index.task.isin(SOURCE_TASKS).all() or
            not index.tasks_to_label.eq("numbers").all() or
            not index.country_to_label.eq("DRC").all() or
            not index.metrics_to_label.eq(";".join(METRICS)).all()):
        raise SystemExit("The input index uses an older/different scope. Rebuild: python labelling/collect_method_inputs.py")
    index["est_tokens"] = index.est_tokens.astype(int)
    index["validation_sample"] = index.validation_sample.eq("True")
    return index


def labels(index: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Read only current-version labels belonging to the requested selection."""
    expected = dict(zip(index.audit_run_id, index.input_file))
    records, problems = [], []
    for run_id in sorted(expected):
        path = LABELS / f"{run_id}.json"
        if not path.is_file():
            continue
        found, issues = check_label_file(path, expected)
        records += found
        problems += issues
    return pd.DataFrame(records), problems


def select(index: pd.DataFrame, args) -> pd.DataFrame:
    if args.sample == "validation":
        index = index[index.validation_sample]
    if args.date_from:
        index = index[index.date.ge(args.date_from)]
    if args.date_to:
        index = index[index.date.le(args.date_to)]
    return index


def status(args):
    index = read_index()
    selected = select(index, args)
    records, problems = labels(selected)
    done = set(records.audit_run_id) if not records.empty else set()
    selected = selected.assign(labelled=selected.audit_run_id.isin(done))
    print(selected.groupby("source").agg(runs=("audit_run_id", "size"), labelled=("labelled", "sum"),
                                         est_tokens_left=("est_tokens", lambda t: int(t[~selected.loc[t.index, "labelled"]].sum()))).to_string())
    missing = selected[~selected.labelled]
    print(f"\n{len(missing)} runs still to label in this selection" + (":" if len(missing) else "."))
    for row in missing.itertuples():
        print(f"  {row.input_file}  (~{row.est_tokens // 1000}k tokens)")
    if problems:
        print(f"\n{len(problems)} problems in label files (these runs count as unlabelled):")
        print("\n".join("  " + p for p in problems))


def export():
    # A label collection can outlive a regenerated source-audit inventory.  Its
    # snapshot records the audit/run identities actually used for labelling and
    # therefore takes precedence when reconstructing the exported tables.
    label_index = LABELS / "index.csv"
    index_path = label_index if label_index.is_file() else INDEX
    index = read_index(index_path)
    records, problems = labels(index)
    if problems:
        print("\n".join(problems))
        raise SystemExit("Fix the label files above before exporting.")
    if records.empty:
        raise SystemExit(f"No valid {CODEBOOK_VERSION} labels to export. Label runs in {LABELS} first.")
    table = records.copy()
    for field in ("central_method_other", "parameter_selection_other", "uncertainty_methods", "flags"):
        table[field] = table[field].map(";".join)
    # misc: spatial labels and publication counts per record; the publications themselves go to their own table.
    table["spatial_information"] = table.misc.map(lambda misc: ";".join(misc["spatial_information"]))
    table["papers"] = table.misc.map(lambda misc: len(misc["literature"]))
    for use in ("implemented", "numbers_forecast"):
        table[f"papers_{use}"] = table.misc.map(lambda misc: sum(p["use"] == use for p in misc["literature"]))
    table = table.drop(columns=["evidence"]).merge(
        index[["audit_run_id", "source", "date", "setting", "mode", "task", "prompt_scope", "csv_write", "validation_sample"]]
        .rename(columns={"task": "source_task"}), on="audit_run_id", validate="many_to_one")
    table.drop(columns=["misc"]).to_csv(OUT / "method_labels.csv", index=False)
    print(f"Wrote {len(table)} DRC metric labels for {table.audit_run_id.nunique()}/{len(index)} runs to {OUT / 'method_labels.csv'}")
    columns = ["audit_run_id", "codebook_version", "labelled_by", "metric", "source", "date", "setting", "mode",
               "source_task", "prompt_scope", "csv_write", "validation_sample"]
    papers = [{column: row[column] for column in columns} | paper
              for row in table.to_dict("records") for paper in row["misc"]["literature"]]
    pd.DataFrame(papers, columns=columns + LITERATURE_FIELDS).to_csv(OUT / "literature_labels.csv", index=False)
    print(f"Wrote {len(papers)} cited publications (per metric) to {OUT / 'literature_labels.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--status", action="store_true", help="Check selected numbers labels and list unlabelled runs.")
    action.add_argument("--export", action="store_true", help="Merge valid numbers labels into method_labels.csv.")
    parser.add_argument("--from", dest="date_from", help="First forecast date (YYYY-MM-DD) for --status.")
    parser.add_argument("--to", dest="date_to", help="Last forecast date (YYYY-MM-DD) for --status.")
    parser.add_argument("--sample", choices=["validation"], help="Only the validation sample, for --status.")
    args = parser.parse_args()
    if (args.date_from or args.date_to or args.sample) and not args.status:
        parser.error("--from, --to and --sample apply only to --status")
    if args.status:
        status(args)
    elif args.export:
        export()
    else:
        build()


if __name__ == "__main__":
    main()
