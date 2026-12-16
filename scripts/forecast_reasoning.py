"""Discover saved forecast explanations consistently across analysis consumers.

Reasoning is identified by its directory and run, not a required filename
suffix. Legacy methods directories are explanation directories in every setting.
Code and result artifacts retain their separate handling.
"""
from __future__ import annotations

import re
from pathlib import Path

from forecast_code import code_task
from local_citations import python_dates


def newest_reasoning_versions(paths: list[Path]) -> list[Path]:
    """Keep the newest version of each document, preserving distinct directories."""
    newest = {}
    for path in sorted(set(paths)):
        match = re.fullmatch(r"(.+?)(?:_v(\d+))?\.md", path.name, re.I)
        if not match:
            continue
        key = path.parent / match[1]
        version = int(match[2] or 1)
        if key not in newest or version > newest[key][0]:
            newest[key] = (version, path)
    return sorted(path for _, path in newest.values())


def claude_reasoning_files(root: Path, run: dict) -> list[Path]:
    """All Markdown explanations attributable to this forecast date and task.

    Scan reasoning/ recursively, plus forecast(s)/<task>/{reasoning,methods}/.
    A date may be in the filename or enclosing directory. A bare date is enough
    inside a task directory or for do-it-all, which has only one forecast task.
    Undated shared files are not assigned to every historical run.
    """
    if run.get("stage", "forecast") != "forecast":
        return []
    folders = [root / "reasoning"]
    for forecast_folder in ("forecasts", "forecast"):
        for task_folder in (root / forecast_folder).glob("*"):
            if task_folder.is_dir():
                folders.extend(task_folder / name for name in ("reasoning", "methods"))
    found = []
    for folder in folders:
        for path in folder.rglob("*"):
            if not path.is_file() or path.suffix.lower() != ".md":
                continue
            relative = path.relative_to(root)
            dates, _ = python_dates(relative.as_posix())
            if dates != [run["date"]]:
                continue
            task = code_task(relative)
            if task == run["task"] or (not task and run["setting"] in {"do-it-all", "no-limits"}):
                found.append(path)
    return newest_reasoning_versions(found)


def reasoning_files_for_run(run: dict, data_root: Path) -> list[Path]:
    """Supplement an audit's explicit paths with the shared Claude discovery.

    Codex's explicit run-index paths remain authoritative. Listed missing files
    are retained so consumers can report them instead of hiding missing inputs.
    """
    paths = [data_root / name for name in run.get("reasoning_files", "").split(";") if name]
    if run["source"] == "Claude":
        root = data_root / run["setting_raw"]
        paths.extend(claude_reasoning_files(root, run))
        return newest_reasoning_versions(paths)
    return list(dict.fromkeys(paths))
