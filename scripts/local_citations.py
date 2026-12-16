"""Deterministic local-reference extraction and resolution; no filesystem search.

The inventory contains paths recorded for the same run, plus explicit paths in
its saved explanations. It never selects a latest version or expands a directory.
"""
from __future__ import annotations

import csv
import json
import posixpath
import re
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import PurePosixPath
from urllib.parse import unquote, urlsplit
import config

FILENAME_RULES_FILE = config.INPUTS / "source_rules" / "source_local_filename_rules.csv"
ROOTS = ("data/", "reasoning/", "prior_forecasts/", "forecasts/")
EXTENSIONS = {".csv", ".tsv", ".json", ".jsonl", ".pdf", ".md", ".txt", ".xlsx",
              ".xls", ".yaml", ".yml", ".geojson", ".parquet", ".xml", ".html",
              ".htm", ".py", ".r", ".jl", ".ipynb", ".sh", ".zip", ".gz", ".png", ".svg"}
WEB_RE = re.compile(r"https?://[^\s<>\"`\\]+", re.I)
LINK_RE = re.compile(r"!?\[[^\]\n]*\]\(\s*(?:<(?P<angle>[^>]+)>|(?P<plain>[^\s)]+))(?:\s+[^)]*)?\)")
DEFINITION_RE = re.compile(r"^\s*\[[^\]]+\]:\s*(?:<(?P<angle>[^>]+)>|(?P<plain>\S+))")
QUOTED_RE = re.compile(r"`([^`\n]+)`|\"([^\"\n]+)\"|'([^'\n]+)'")
TOKEN_RE = re.compile(r"(?<![\w])(?:\{[^{}\s]*\}|[\w~./*?$:+%#@=…\\-])+")
PREFIX_RE = re.compile(r"^(?:/work/|/home/user/[^/]+/|/(?=(?:data|reasoning|prior_forecasts|forecasts)/)|(?:\./)+)")
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
FIELDS = ["audit_run_id", "source", "date", "task", "setting", "reasoning_file", "line", "column",
          "reference", "reference_form", "context", "resolution_status", "reason_code",
          "candidate_paths", "resolved_path", "artifact_date", "artifact_version",
          "artifact_date_source", "classification_status", "classification_rule",
          "source_id", "source_category"]


@dataclass(frozen=True)
class Reference:
    text: str
    start: int
    end: int
    form: str


def cleaned_reference(value: str) -> str:
    value = unquote(value.strip().strip("<>`\"'")).rstrip(".,;:")
    if value.startswith("file://"):
        parts = urlsplit(value)
        if parts.netloc not in {"", "localhost"}:
            return value
        value = parts.path
    value = re.sub(r"#(?:L?\d+(?:-L?\d+)?|[^/]*)$", "", value)
    return re.sub(r":\d+(?::\d+)?$", "", value)


def recorded_path(value: str) -> str:
    """Normalize a recorded workspace path; reject external absolute paths."""
    value = cleaned_reference(value)
    if re.match(r"[a-zA-Z][\w+.-]*://", value) or any(x in value for x in "*?{}$…<>"):
        return ""
    value = PREFIX_RE.sub("", value)
    # Saved explanations use ../data relative to their virtual reasoning folder.
    while value.startswith("../"):
        value = value[3:]
    value = posixpath.normpath(value)
    if value in {"", ".", ".."} or value.startswith(("/", "../", ".../")):
        return ""
    return value


def explicit_path(value: str) -> str:
    value = cleaned_reference(value)
    # An ellipsis is a suffix reference, not a literal workspace prefix.
    if "…" in value or "..." in value:
        return ""
    path = recorded_path(value)
    return path if path.startswith(ROOTS) else ""


def file_like(value: str) -> bool:
    return PurePosixPath(cleaned_reference(value)).suffix.lower() in EXTENSIONS


@lru_cache(maxsize=1)
def filename_rules() -> dict[str, dict]:
    with FILENAME_RULES_FILE.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    rules = {r["filename"]: r for r in rows}
    if len(rules) != len(rows):
        raise ValueError("Duplicate local filename rules")
    return rules


def filename_rule(value: str) -> dict:
    return filename_rules().get(PurePosixPath(cleaned_reference(value)).name, {})


def python_dates(value: str) -> tuple[list[str], str]:
    """Prefer filename dates, otherwise the nearest dated parent directory.

    Accept real calendar dates written YYYY-MM-DD, YYYY_MM_DD or YYYYMMDD.
    Multiple dates in one component are retained, never silently picked over.
    """
    path = PurePosixPath(cleaned_reference(value))
    for component, origin in [(path.name, "filename"),
                              *((p.name, "directory") for p in path.parents)]:
        dates = set()
        for match in re.finditer(r"(?<!\d)(20\d{2})[-_]?(\d{2})[-_]?(\d{2})(?!\d)", component):
            try:
                dates.add(date(*(int(x) for x in match.groups())).isoformat())
            except ValueError:
                continue
        if dates:
            return sorted(dates), origin
    return [], ""


def historical_artifact(value: str, run_date: str) -> bool:
    """Require an unambiguous date before issuance; never infer undated history."""
    dates, _ = python_dates(value)
    return bool(run_date and len(dates) == 1 and dates[0] < run_date)


def classify_reference(row: dict, classifier=None) -> None:
    """Assign a category without requiring a unique path or inventing a source ID."""
    row.update(classification_status="unresolved", classification_rule="unclassified_reference",
               source_category="", source_id="", artifact_date_source="")
    value = row["resolved_path"] or cleaned_reference(row["reference"])
    if PurePosixPath(value).suffix.lower() == ".py":
        dates, origin = python_dates(value)
        row["artifact_date_source"] = origin
        row["artifact_date"] = dates[0] if len(dates) == 1 else ""
        version = re.search(r"_v(\d+)$", PurePosixPath(value).stem)
        row["artifact_version"] = "v" + version[1] if version else "unsuffixed"
        if not dates:
            row["classification_rule"] = "python_date_missing"
        elif not row.get("date"):
            row["classification_rule"] = "forecast_date_missing"
        elif row["date"] in dates:
            row.update(classification_status="excluded", classification_rule="python_current_output",
                       artifact_date=row["date"])
        elif len(dates) != 1:
            row["classification_rule"] = "python_date_ambiguous"
        elif dates[0] > row["date"]:
            row.update(classification_status="excluded", classification_rule="python_future_artifact")
        else:
            row.update(classification_status="classified", classification_rule="python_previous_forecast",
                       source_category="previous_forecast")
        return
    if row["artifact_date"]:
        row["artifact_date_source"] = "filename"
    if row["resolution_status"] == "excluded":
        row.update(classification_status="excluded", classification_rule=row["reason_code"])
    elif rule := filename_rule(value):
        row.update(classification_status="classified", classification_rule="filename:" + rule["filename"],
                   source_category=rule["source_category"])
    elif row["resolution_status"] == "resolved" and classifier is not None:
        info = classifier(row["resolved_path"])
        row.update(classification_status="classified", classification_rule=info["source_category_rule"],
                   source_category=info["source_category"])


def extract_references(text: str) -> list[Reference]:
    """Capture links, quoted filenames and path tokens, including code blocks."""
    refs, covered = [], []

    def add(value, start, end, form):
        if not value.lower().startswith(("http://", "https://", "#", "mailto:")):
            refs.append(Reference(value, start, end, form))
        covered.append((start, end))

    # Mask entire Markdown links, including their labels: [foo.csv](https://...)
    # is a web citation, not a second local citation of the label.
    for pattern in (LINK_RE, DEFINITION_RE):
        for m in pattern.finditer(text):
            value = m.group("angle") or m.group("plain")
            add(value, m.start(), m.end(), "markdown_link")
    covered.extend((m.start(), m.end()) for m in WEB_RE.finditer(text))

    def masked():
        chars = list(text)
        for start, end in covered:
            chars[start:end] = " " * (end - start)
        return "".join(chars)

    for m in QUOTED_RE.finditer(masked()):
        value = next(v for v in m.groups() if v is not None)
        # Inline code can contain an entire command. Leave it for token scanning
        # instead of swallowing the filenames inside it as one quoted path.
        if re.search(r"\s", value) and (m.group(1) is not None or not explicit_path(value)):
            continue
        # Slash-separated arithmetic or dates do not qualify by themselves.
        if file_like(value) or ("/" in value and re.search(r"[A-Za-z_]", value)
                               and not re.search(r"\s", value)):
            add(value, m.start(), m.end(), "quoted_reference")
    for m in TOKEN_RE.finditer(masked()):
        value = m.group().rstrip(".,;:")
        if (file_like(value) or explicit_path(value)
                or re.match(r"(?:\.{1,3}/|…/|/work/|/home/user/)", value)):
            if "/" in value or file_like(value):
                refs.append(Reference(value, m.start(), m.end(), "path_or_filename"))
    return sorted(refs, key=lambda r: (r.start, r.end, r.text))


def inventory_from_events(events) -> set[str]:
    return {path for event in events
            if event["evidence_type"] not in {"cited", "indirect_reference"}
            and (path := recorded_path(event["locator"]))}


def manifest_paths(data: dict) -> set[str]:
    return {path for item in data.get("files", []) if isinstance(item, dict)
            and (path := recorded_path(item.get("path", "")))}


def artifact_identity(path: str) -> tuple[str, str]:
    """Date and explicit filename version, only for reasoning/forecast files."""
    p = PurePosixPath(path)
    if not (path.startswith(("reasoning/", "forecasts/", "prior_forecasts/"))
            and p.suffix.lower() in {".md", ".csv"}):
        return "", ""
    date = DATE_RE.search(p.name)
    version = re.search(r"_v(\d+)$", p.stem)
    return date.group() if date else "", "v" + version[1] if version else "unsuffixed"


def resolve_reference(raw: str, inventory: set[str], run_date: str,
                      inputs: set[str], by_basename: dict[str, set[str]] | None = None) -> dict:
    value = cleaned_reference(raw)
    result = dict(resolution_status="unresolved", reason_code="no_matching_run_file",
                  candidate_paths="[]", resolved_path="", artifact_date="", artifact_version="")
    if re.match(r"[a-zA-Z][\w+.-]*://", value):
        return {**result, "reason_code": "unsupported_scheme"}
    if any(c in value for c in "*?{}$<>") or re.search(r"(?:…|\.{3})(?!/)", value):
        return {**result, "reason_code": "pattern_reference"}
    direct = explicit_path(value)
    suffix = re.sub(r"^(?:(?:\.\.?|\.{3}|…)/)+", "", value)
    normalized = recorded_path(value)
    if normalized in inventory:
        matches, reason = [normalized], "recorded_path"
    elif direct and file_like(direct):
        matches, reason = [direct], "explicit_path"
    else:
        candidates = inventory if by_basename is None else by_basename.get(PurePosixPath(suffix).name, set())
        matches = sorted(p for p in candidates if p == suffix or p.endswith("/" + suffix))
        reason = "unique_recorded_suffix"
    result["candidate_paths"] = json.dumps(matches, ensure_ascii=False)
    # Directory mentions remain references to directories, never to all members.
    if not PurePosixPath(value.rstrip("/")).suffix and normalized not in inventory:
        return {**result, "reason_code": "directory_reference"}
    if PurePosixPath(value).suffix and not file_like(value):
        return {**result, "reason_code": "unsupported_extension"}
    if value.startswith("/") and not normalized:
        return {**result, "reason_code": "outside_workspace"}
    if len(matches) != 1:
        return {**result, "reason_code": "ambiguous_path" if matches else "no_matching_run_file"}
    path = matches[0]
    date, version = artifact_identity(path)
    result.update(resolved_path=path, artifact_date=date, artifact_version=version)
    if version:
        if not date:
            return {**result, "reason_code": "artifact_date_missing"}
        if run_date and date > run_date:
            return {**result, "resolution_status": "excluded", "reason_code": "future_artifact"}
        same_day_prior = path in inputs
        if run_date and date == run_date and not same_day_prior:
            return {**result, "resolution_status": "excluded", "reason_code": "current_artifact"}
        if run_date and date == run_date and same_day_prior:
            reason = "recorded_prior_input"
    return {**result, "resolution_status": "resolved", "reason_code": reason}


def scan_documents(run: dict, documents: dict[str, str], recorded: set[str],
                   inputs: set[str] | None = None, *, classifier=None) -> list[dict]:
    """Pure function: identical run/text/inventory inputs produce identical rows."""
    inputs = inputs or set()
    occurrences = [(name, line, text, ref)
                   for name, content in sorted(documents.items())
                   for line, text in enumerate(content.splitlines(), 1)
                   for ref in extract_references(text)]
    declared = {p for _, _, _, ref in occurrences
                if (p := explicit_path(ref.text)) and file_like(p)}
    inventory = recorded | inputs | declared
    # A manifest can establish a same-day reasoning file as an existing input.
    # Observed paths under prior_forecasts/ also identify mounted prior inputs.
    # A literal mention alone cannot establish that a same-day file is a prior.
    prior_inputs = inputs | {p for p in recorded if p.startswith("prior_forecasts/")}
    by_basename: dict[str, set[str]] = {}
    for path in inventory:
        by_basename.setdefault(PurePosixPath(path).name, set()).add(path)
    records = []
    for name, line, text, ref in occurrences:
        row = {key: run.get(key, "") for key in ("audit_run_id", "source", "date", "task", "setting")}
        row.update(reasoning_file=name, line=line, column=ref.start + 1, reference=ref.text,
                   reference_form=ref.form, context=text,
                   **resolve_reference(ref.text, inventory, run.get("date", ""),
                                       prior_inputs, by_basename),
                   source_id="", source_category="")
        classify_reference(row, classifier)
        # A repository-relative file named alongside owner/repository is web
        # evidence, not a mounted input. Retain category-only evidence without
        # inventing a branch, URL, or uniquely identified source file.
        repository = re.search(r"`([\w.-]+/[\w.-]+)`\s*,\s*`" + re.escape(ref.text) + "`", text)
        external_data = (repository and not repository[1].startswith(ROOTS)
                         and not filename_rule(ref.text)
                         and recorded_path(ref.text) not in inputs
                         and cleaned_reference(ref.text).startswith("data/")
                         and PurePosixPath(ref.text).suffix.lower() in {".csv", ".tsv", ".parquet", ".xlsx"})
        if external_data:
            row.update(classification_status="classified", classification_rule="external_repository_relative_data",
                       source_category="repository_data", source_id="", resolved_path="",
                       resolution_status="unresolved", reason_code="external_repository_relative_path",
                       candidate_paths="[]")
            if run.get("mode") == "offline":
                row.update(classification_status="excluded", classification_rule="offline_indirect_web_reference")
        elif run.get("setting") == "do-it-all":
            # History is an eligible input; current outputs and prepared outbreak
            # inputs are not. Preserve unresolved provenance rather than guessing.
            value = row["resolved_path"] or cleaned_reference(row["reference"])
            if row["source_category"] == "previous_forecast":
                if not historical_artifact(value, run.get("date", "")):
                    row.update(classification_status="unresolved",
                               classification_rule="do_it_all_history_date_unresolved",
                               source_category="", source_id="")
            elif row["classification_status"] == "classified":
                row.update(classification_status="excluded",
                           classification_rule="do_it_all_workspace_artifact",
                           source_category="", source_id="")
        records.append(row)
    return records


def write_reference_tables(records: list[dict], directory) -> None:
    records = sorted(records, key=lambda r: (r["audit_run_id"], r["reasoning_file"],
                                             int(r["line"]), int(r["column"]), r["reference"]))
    directory.mkdir(parents=True, exist_ok=True)
    for name, rows in [("local_references", records),
                       ("unresolved_local_references", [r for r in records if r["classification_status"] == "unresolved"
                                                        and not r["source_category"]])]:
        with (directory / (name + ".csv")).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)


