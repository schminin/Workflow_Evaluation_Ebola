"""Associate saved Python outputs with forecast runs, without executing code.

Codex records the files explicitly. Claude's shared output directories require
both the forecast date and task (or the single-task do-it-all setting). Undated
shared files cannot be attributed from their current checkout alone.
"""
from __future__ import annotations

import re
from pathlib import Path

from local_citations import python_dates

TASK_PATTERNS = {
    "future_underreporting": r"future[-_]underreporting|late[-_]reporting|nowcast[-_]delay|delay[-_]vs[-_]incidence",
    "turning_points": r"turning[-_]points?",
    "underreporting": r"underreporting",
    "numbers": r"numbers",
    "spread": r"spread|spillover",
    "all": r"all",
}
TASK_FOLDERS = {**{task: task for task in TASK_PATTERNS}, "turning_point": "turning_points"}


def code_task(path: Path) -> str:
    """A task folder is authoritative; otherwise use bounded filename tokens."""
    if path.parts[0] in {"forecasts", "forecast", "reasoning"}:
        for part in path.parts[1:-1]:
            if task := TASK_FOLDERS.get(part.lower().replace("-", "_")):
                return task
    name = path.stem.lower()
    matches = []
    # Remove future_underreporting before testing the contained underreporting token.
    for task, pattern in TASK_PATTERNS.items():
        bounded = r"(?<![a-z0-9])(?:" + pattern + r")(?![a-z0-9])"
        if re.search(bounded, name):
            matches.append(task)
            if task == "future_underreporting":
                name = re.sub(bounded, "", name)
    return matches[0] if len(matches) == 1 else ""


def newest_python_versions(paths: list[Path]) -> list[Path]:
    newest = {}
    for path in sorted(set(paths)):
        match = re.fullmatch(r"(.+?)(?:_v(\d+))?\.py", path.name)
        if not match:
            continue
        key = path.parent / match[1]
        version = int(match[2] or 1)
        if key not in newest or version > newest[key][0]:
            newest[key] = (version, path)
    return sorted(path for _, path in newest.values())


def claude_python_files(root: Path, run: dict) -> list[Path]:
    if run["stage"] != "forecast":
        return []
    found = []
    for folder in ("reasoning", "forecasts", "forecast", "scripts"):
        for path in (root / folder).rglob("*.py"):
            relative = path.relative_to(root)
            dates, _ = python_dates(str(relative))
            if dates != [run["date"]]:
                continue
            if run["setting"] == "do-it-all" or code_task(relative) == run["task"]:
                found.append(path)
    return newest_python_versions(found)


def remember_python_write(run: dict, name: str, args: dict, log: Path, line: int) -> None:
    """Retain full Python writes and subsequent edits from successful Claude tools.

    These snapshots supply generated files that were not preserved separately,
    or undated scripts whose current checkout could belong to a later forecast.
    Arbitrary transcript prose, reads, and inline Python execution are excluded.
    """
    if run.get("stage") != "forecast":
        return
    snapshots = run.setdefault("_python_writes", {})

    def save(target, content):
        target = re.sub(r"^(?:/home/user/[^/]+/|/work/|\./)", "", target.strip("\"'"))
        if target.endswith(".py"):
            snapshots[str(Path(target))] = dict(text=content, log=log, line=line)

    target = re.sub(r"^(?:/home/user/[^/]+/|/work/|\./)", "", args.get("file_path", ""))
    target = str(Path(target))
    if name == "Write":
        save(target, args.get("content", ""))
    elif name in {"Edit", "MultiEdit"} and target in snapshots:
        text = snapshots[target]["text"]
        edits = args.get("edits", []) if name == "MultiEdit" else [args]
        for edit in edits:
            old, new = edit.get("old_string", ""), edit.get("new_string", "")
            if old:
                text = text.replace(old, new, -1 if edit.get("replace_all") else 1)
        save(target, text)
    elif name == "Bash":
        # Full cat/heredoc file writes, with redirection before or after <<TAG.
        command = args.get("command", "")
        for match in re.finditer(
                r"(?:^|\n)[ \t]*cat\b(?P<header>[^\n]*?<<\s*['\"]?(?P<tag>\w+)['\"]?[^\n]*)\n"
                r"(?P<body>.*?)\n(?P=tag)(?:\n|$)", command, re.S):
            if destination := re.search(r"(?<!>)>(?!>)\s*(['\"]?)([^\s'\"]+\.py)\1", match["header"]):
                save(destination[2], match["body"])
