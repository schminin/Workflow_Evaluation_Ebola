"""Extract and visualise biological-risk flagging in the Codex forecast runs.

The Codex orchestration retries a task down a chain of models. When a model
refuses with OpenAI's biological-risk message the attempt is recorded as
``failed``; the task is lost only when no model in the chain gets through.
Two files hold that record, and neither is derived from the other:

* ``data/agent-runs/<run>/forecasts/phase-manifest.json`` lists the subtasks a
  run completed and the ones it lost, with the reason for each loss.
* ``data/agent-runs/<run>/forecasts/<setting>/<mode>/<task>/model-selection.json``
  holds the attempt chain of a completed subtask, including attempts that were
  flagged before a later model succeeded.

A lost subtask leaves no directory behind, so its attempt chain has to be read
out of the manifest's reason string. Counting both sources together separates
the tasks that were flagged and recovered from the tasks that were flagged and
lost.

Run: python scripts/analyze_codex_biorisk.py
"""
from __future__ import annotations

import glob
import json
import os
import re
from pathlib import Path
from typing import Iterator

os.environ.setdefault("MPLCONFIGDIR", "/tmp/codex-biorisk-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, Patch
from matplotlib.transforms import offset_copy
import numpy as np
import pandas as pd

import config
import visualize_forecasts as vf


CODEX_ROOT = config.DATA_ROOT / "Ebola_data_Codex"

# The refusal text OpenAI returns; the orchestration copies it verbatim into the
# attempt reason, so matching this phrase is what identifies a flagged attempt.
FLAG_TEXT = "flagged for possible biological risk"

# A lost subtask's reason reads
#   "all model attempts failed for <setting>/<mode>/<task>: <model>/<effort>:
#    <reason>; <model>/<effort>: <reason>"
# The leading "<setting>/<mode>/<task>:" is stripped first because "<mode>/<task>:"
# would otherwise look exactly like "<model>/<effort>:".  Splitting on the effort
# keywords keeps a "; " inside a reason body from starting a phantom attempt.
EFFORTS = "minimal|low|medium|high"
CHAIN_PREFIX = re.compile(r"^all model attempts failed for \S+?:\s+")
CHAIN_SPLIT = re.compile(rf";\s+(?=[A-Za-z][\w.\-]*/(?:{EFFORTS})\b:\s)")
CHAIN_HEAD = re.compile(rf"^([A-Za-z][\w.\-]*)/({EFFORTS}):\s")

COMPLETED = "completed"
FAILED = "failed"
FORECAST_PHASE = "forecasts"

# Both filters are taken from the Codex score figures rather than restated, so
# the two analyses always rest on the same set of Codex runs.  Note what the run
# filter costs here: 20260804 and 20260811 are excluded from scoring because
# most of their tasks failed, and those are failures this analysis would
# otherwise count.
EXCLUDE_SETTINGS = frozenset(vf.CODEX_EXCLUDE_SETTINGS)
EXCLUDE_RUN_IDS = frozenset(vf.CODEX_EXCLUDE_RUN_IDS)
# A round that ran over two calendar dates reports under the first of them, so a
# catch-up run's losses land on the round they belong to instead of opening a
# date of their own.
ROUND_DATE = dict(vf.CODEX_ROUND_DATE)

# Hue says whether the biological-risk filter was involved, depth says whether
# the run was lost: the paper's vermilion for a run the filter cost us, the same
# vermilion at 30 % on white for a flagged run the chain rescued, and a dark
# neutral grey for a loss the pipeline never attributed.  Both losses are dark,
# so the two segments at the foot of each bar read together as what was lost.
# Typography and bar outlines follow sources_and_forecast_methods.
FAILED_FLAGGED_COLOR = "#D55E00"
FAILED_UNFLAGGED_COLOR = "#5A5A5A"
RECOVERED_COLOR = "#F2CFB3"
BAR_EDGE = "0.35"
BAR_EDGE_WIDTH = 0.8
SECONDARY_TEXT = "0.35"
TEXT = "black"

BASE_FONT_SIZE = 15
TITLE_FONT_SIZE = 16
AXIS_LABEL_FONT_SIZE = 17
TICK_FONT_SIZE = 14
LEGEND_FONT_SIZE = 14
SECONDARY_FONT_SIZE = 11
GRID_ALPHA = 0.18

FIGURE_WIDTH = 19.93
TOP_ROW_HEIGHT = 4.4
BOTTOM_ROW_HEIGHT = 3.4
# The gap carries the date panel's tick labels and x label.
ROW_GAP_INCHES = 2.15
# The timeline stands above the date panel; the gap between them holds the
# timeline's own date labels and the date panel's letter.
TIMELINE_HEIGHT_INCHES = 1.75
TIMELINE_GAP_INCHES = 0.55
PANEL_LETTER_FONT_SIZE = 18
PANEL_LETTER_PAD = 16
TIMELINE_COLOR = "0.35"
TIMELINE_LABEL_HEIGHTS = (0.08, 0.55)
# Room kept clear around a label, in slots of the date axis, so that no label
# touches another label or another change's stem.
TIMELINE_LABEL_CLEARANCE = 0.15
# A label is centred over its marker where that fits, and otherwise hung off its
# stem like a flag: to the right first, then to the left.
TIMELINE_ALIGNMENTS = ("center", "left", "right")
TIMELINE_DATE_HEIGHT = -0.09
TIMELINE_MARKER_SIZE = 7

# Pipeline and prompt changes, each dated when it was made. A change lands in
# the first round issued after it, which is not always the next date on the
# axis -- the model chain was committed on 2026-09-22 after that day's round
# had already run, so 2026-09-29 is the first round it touched. Dates verified
# against the Ebola_data_Codex history and against the runs themselves.
TIMELINE_EVENTS = [
    ("2026-07-28", "do-it-all not yet\nimplemented"),
    ("2026-08-03", "do-it-all\nimplemented"),
    ("2026-08-11", "terra → luna fallback;\nprompt changes"),
    ("2026-09-23", "fallback chain\nastra → sol → terra → luna"),
    ("2026-09-28", "prompt changes"),
    ("2026-10-12", "spillover and turning-points\ndropped as separate tasks"),
]
GRID_LEFT = 0.055
GRID_RIGHT = 0.985
GRID_TOP = 0.97
GRID_BOTTOM = 0.125
COLUMN_GAP = 0.40
LEGEND_Y = 0.055

SHARE_YLABEL = "Codex forecast task runs (%)"
SHARE_XLABEL = "Task runs (%)"
# Each categorical panel is identified by its own row labels, so the three
# share one short x label instead of repeating the long one.
CATEGORY_KEYS = ["setting", "task", "mode"]
ALL_COHORT = "all settings"
FOCUS_COHORT = "forecast settings only"
# The task and mode panels look inside the three forecast settings only.
# do-it-all ran a single task in a single mode, so leaving it in would park all
# of its runs in the `all` task and the online mode, and the mode comparison
# would rest on unequal denominators. Dropping it pairs them exactly.
FOCUS_EXCLUDE_RAW_SETTINGS = frozenset({"no-limits"})
FOCUS_KEYS = ["task", "mode"]
ZOOM_COLOR = "0.45"
ZOOM_LINE_WIDTH = 1.1
ZOOM_LINE_STYLE = (0, (5, 4))
# The bar thickness is held equal across panels that hold different numbers of
# rows, as the paper figure does, by scaling the bar height with the row count.
BAR_ROW_FRACTION = 0.62
DATE_XLABEL = "Forecast date"
FAILED_FLAGGED_LABEL = "Lost: flagged for biological risk, no model succeeded"
FAILED_UNFLAGGED_LABEL = "Lost: no reason recorded"
RECOVERED_LABEL = "Flagged, but a later model in the chain succeeded"


def setting_family(name: str) -> str:
    """The name the other paper figures give a data flavour.

    They tag the canonical name with the forecast task and with -Free for
    online runs; here task and access mode are panels of their own, so only the
    family part applies and the tags would repeat what those panels show.
    """
    family = vf.SETTING_RENAME.get(name, name)
    return vf.SETTING_CANON.get(family, family)


FOCUS_EXCLUDE_SETTINGS = frozenset(
    setting_family(name) for name in FOCUS_EXCLUDE_RAW_SETTINGS
)


def _flagged(text: str | None) -> bool:
    return FLAG_TEXT in (text or "")


def attempts_from_model_selection(record: dict) -> list[dict]:
    """Attempt chain of a completed subtask, as model-selection.json stores it."""
    return [
        {
            "model": attempt.get("model", ""),
            "status": attempt.get("status", ""),
            "biorisk_flagged": _flagged(attempt.get("reason")),
        }
        for attempt in record.get("attempts", [])
    ]


def attempts_from_failure_reason(reason: str | None) -> list[dict]:
    """Attempt chain of a lost subtask, parsed out of the manifest reason.

    Losses that never reached the model chain carry a bare reason with no
    ``<model>/<effort>:`` head; they count as one attempt of unknown model.
    """
    text = reason or ""
    prefix = CHAIN_PREFIX.match(text)
    if prefix is None:
        return [{"model": "", "status": FAILED, "biorisk_flagged": _flagged(text)}]
    attempts = []
    for part in CHAIN_SPLIT.split(text[prefix.end():]):
        head = CHAIN_HEAD.match(part)
        attempts.append({
            "model": head.group(1) if head else "",
            "status": FAILED,
            "biorisk_flagged": _flagged(part),
        })
    return attempts


def iter_forecast_manifests(codex_root: Path) -> Iterator[tuple[Path, dict]]:
    pattern = str(codex_root / "data" / "agent-runs" / "*" / FORECAST_PHASE
                  / "phase-manifest.json")
    for path in sorted(Path(found) for found in glob.glob(pattern)):
        yield path, json.loads(path.read_text())


def _row(manifest: dict, subtask: dict, outcome: str, attempts: list[dict],
         source: Path, codex_root: Path) -> dict:
    flagged = [attempt for attempt in attempts if attempt["biorisk_flagged"]]
    run_id = manifest["run_id"]
    return {
        "forecast_date": ROUND_DATE.get(run_id, manifest["forecast_date"]),
        "run_id": run_id,
        "run_kind": "manual" if run_id.startswith("manual") else "scheduled",
        "run_issued": manifest["forecast_issue_time_utc"],
        "setting": subtask["setting"],
        "mode": subtask["mode"],
        "task": subtask["task"],
        "outcome": outcome,
        "attempts": len(attempts),
        "flagged_attempts": len(flagged),
        "biorisk_flagged": bool(flagged),
        "all_attempts_flagged": bool(flagged) and len(flagged) == len(attempts),
        "failed_after_flag": outcome == FAILED and bool(flagged),
        "failed_unflagged": outcome == FAILED and not flagged,
        "models_attempted": ";".join(a["model"] for a in attempts if a["model"]),
        "flagged_models": ";".join(a["model"] for a in flagged if a["model"]),
        "source_file": str(source.relative_to(codex_root.parent)),
    }


def collect_subtasks(codex_root: Path) -> pd.DataFrame:
    """One row per forecast subtask run, with its attempt chain summarised."""
    rows: list[dict] = []
    for manifest_path, manifest in iter_forecast_manifests(codex_root):
        run_dir = manifest_path.parent
        for subtask in manifest.get("completed_subtasks", []):
            selection = (run_dir / subtask["setting"] / subtask["mode"]
                         / subtask["task"] / "model-selection.json")
            attempts = (attempts_from_model_selection(json.loads(selection.read_text()))
                        if selection.exists() else [])
            source = selection if selection.exists() else manifest_path
            rows.append(_row(manifest, subtask, COMPLETED, attempts, source, codex_root))
        for subtask in manifest.get("missing_subtasks", []):
            attempts = attempts_from_failure_reason(subtask.get("reason"))
            rows.append(_row(manifest, subtask, FAILED, attempts, manifest_path,
                             codex_root))
    if not rows:
        raise FileNotFoundError(
            f"No Codex forecast phase manifests under {codex_root}"
        )
    frame = pd.DataFrame(rows)
    frame = frame[~frame["setting"].isin(EXCLUDE_SETTINGS)
                  & ~frame["run_id"].isin(EXCLUDE_RUN_IDS)]
    if frame.empty:
        raise ValueError("Every Codex forecast subtask was excluded")
    frame["setting"] = frame["setting"].map(setting_family)
    frame["forecast_date"] = pd.to_datetime(frame["forecast_date"])
    frame["run_issued"] = pd.to_datetime(frame["run_issued"], format="ISO8601")
    return select_last_run_per_date(frame).sort_values(
        ["forecast_date", "setting", "mode", "task"], ignore_index=True
    )


def select_last_run_per_date(subtasks: pd.DataFrame) -> pd.DataFrame:
    """Keep the last orchestration run of each round, dropping its earlier tries.

    A round that mostly failed was simply relaunched, and every run attempts the
    whole grid, so counting all of them would charge a retried round once per
    attempt: 2026-08-11 reads as 40.5% of its task runs lost across its three
    tries but 16.2% in the try that stands. The run is picked by the manifest's
    issue time rather than by run id, since a manual rerun sorts after a
    scheduled one by name whatever time it actually ran. ``runs_available``
    keeps the count of tries the round took, which is the part worth not losing.
    """
    tries = (subtasks.groupby("forecast_date")["run_id"].nunique()
                     .rename("runs_available"))
    last = subtasks.groupby("forecast_date")["run_issued"].transform("max")
    kept = subtasks[subtasks["run_issued"].eq(last)].copy()
    conflicting = kept.groupby("forecast_date")["run_id"].nunique().gt(1)
    if conflicting.any():
        raise ValueError(
            "Two orchestration runs share a round's latest issue time: "
            f"{sorted(conflicting.index[conflicting].strftime('%Y-%m-%d'))}"
        )
    return kept.merge(tries, on="forecast_date")


def _shares(subtasks: pd.DataFrame, key: str) -> pd.DataFrame:
    """Task-run counts per group and the stacked shares, as percentages.

    ``flagged`` splits exactly into the runs a later model rescued and the runs
    that were lost with a flag. ``failed_unflagged`` holds the losses the
    pipeline never attributed to the filter, so the three stacked shares never
    double-count a run.
    """
    grouped = subtasks.groupby(key, as_index=False).agg(
        task_runs=("outcome", "size"),
        flagged=("biorisk_flagged", "sum"),
        failed_after_flag=("failed_after_flag", "sum"),
        failed_unflagged=("failed_unflagged", "sum"),
    )
    grouped["recovered_after_flag"] = (
        grouped["flagged"] - grouped["failed_after_flag"]
    )
    for column in ("flagged", "failed_after_flag", "failed_unflagged",
                   "recovered_after_flag"):
        grouped[f"{column}_percent"] = 100 * grouped[column] / grouped["task_runs"]
    return grouped


def summarize_by_forecast_date(subtasks: pd.DataFrame) -> pd.DataFrame:
    """Flagging per forecast date, over the one run that stands for the round.

    ``runs_available`` records how many tries the round took, so a date that
    needed relaunching is still recognisable even though only its last try is
    counted.
    """
    provenance = (subtasks.groupby("forecast_date", as_index=False)
                          .agg(run_id=("run_id", "first"),
                               runs_available=("runs_available", "first")))
    return (_shares(subtasks, "forecast_date").merge(provenance, on="forecast_date")
            .sort_values("forecast_date", ignore_index=True))


def summarize_by(subtasks: pd.DataFrame, key: str) -> pd.DataFrame:
    """Flagging per setting, task or access mode, most often flagged first.

    The groups hold unequal numbers of task runs -- ``no-limits`` ran online
    only, and the joint ``all`` task ran in more rounds than the single-category
    ones -- so the shares, not the counts, are what rank them.
    """
    return _shares(subtasks, key).sort_values(
        ["flagged_percent", "task_runs"], ascending=[False, False], ignore_index=True
    )


def category_summaries(subtasks: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The three breakdown tables, each tagged with the cohort it covers.

    The settings table keeps every setting and orders the focus settings into
    one contiguous block below the excluded one, so the zoom bracket in the
    figure always spans a single run of rows. The task and mode tables cover
    the focus settings only.
    """
    in_focus = ~subtasks["setting"].isin(FOCUS_EXCLUDE_SETTINGS)
    focus = subtasks[in_focus]
    if focus.empty:
        raise ValueError("Every setting was excluded from the focus cohort")

    settings = summarize_by(subtasks, "setting")
    settings["in_focus"] = ~settings["setting"].isin(FOCUS_EXCLUDE_SETTINGS)
    settings = settings.sort_values(["in_focus", "flagged_percent"],
                                    ascending=[True, False], ignore_index=True)
    settings["cohort"] = np.where(settings["in_focus"], FOCUS_COHORT, ALL_COHORT)

    summaries = {"setting": settings}
    for key in FOCUS_KEYS:
        summaries[key] = summarize_by(focus, key).assign(cohort=FOCUS_COHORT)
    return summaries


def focus_rows(settings: pd.DataFrame) -> list[int]:
    """Row positions of the focus settings; they are contiguous by construction."""
    rows = settings.index[settings["in_focus"]].tolist()
    if rows != list(range(min(rows), max(rows) + 1)):
        raise ValueError(f"Focus settings are not contiguous rows: {rows}")
    return rows


# Bottom of the stack upwards: the two kinds of loss, then the rescued runs.
# The first two segments add up to every task run the pipeline lost.
STACK = [
    ("failed_after_flag_percent", FAILED_FLAGGED_COLOR, FAILED_FLAGGED_LABEL),
    ("failed_unflagged_percent", FAILED_UNFLAGGED_COLOR, FAILED_UNFLAGGED_LABEL),
    ("recovered_after_flag_percent", RECOVERED_COLOR, RECOVERED_LABEL),
]


def _segments(summary: pd.DataFrame) -> list[np.ndarray]:
    return [summary[column].to_numpy(dtype=float) for column, _, _ in STACK]


def _draw_by_date(ax: plt.Axes, by_date: pd.DataFrame) -> None:
    x = np.arange(len(by_date))
    base = np.zeros(len(by_date))
    for values, (_, color, _) in zip(_segments(by_date), STACK):
        ax.bar(x, values, bottom=base, color=color, edgecolor=BAR_EDGE,
               linewidth=BAR_EDGE_WIDTH, width=0.68)
        base = base + values
    ax.set_xticks(x)
    ax.set_xticklabels([date.strftime("%b %d") for date in by_date["forecast_date"]],
                       rotation=45, ha="right")
    ax.set_xlim(-0.7, len(by_date) - 0.3)
    ax.set_ylim(0, max(60.0, float(base.max()) * 1.12))
    ax.set_xlabel(DATE_XLABEL)
    ax.set_ylabel(SHARE_YLABEL, labelpad=12)
    ax.grid(axis="y", alpha=GRID_ALPHA)
    ax.set_axisbelow(True)


def _category_limit(summaries: list[pd.DataFrame]) -> float:
    """One x limit for every breakdown panel, with room for the annotations.

    A shared limit is what lets a bar in one panel be compared with a bar in
    another; per-panel limits would make 42% of the online runs look like 83%
    of the joint-task runs.
    """
    longest = max(float(sum(_segments(summary)).max()) for summary in summaries)
    return max(10.0, longest * 1.34)


def _draw_by_category(ax: plt.Axes, summary: pd.DataFrame, key: str,
                      row_scale: float, limit: float) -> None:
    """Horizontal stack per group, annotated with the counts behind each bar.

    ``row_scale`` is this panel's row count over the largest row count in the
    row, so every panel draws bars of the same physical thickness.
    """
    y = np.arange(len(summary))
    base = np.zeros(len(summary))
    for values, (_, color, _) in zip(_segments(summary), STACK):
        ax.barh(y, values, left=base, color=color, edgecolor=BAR_EDGE,
                linewidth=BAR_EDGE_WIDTH, height=BAR_ROW_FRACTION * row_scale)
        base = base + values
    for row, total in enumerate(base):
        counts = summary.iloc[row]
        ax.text(total + limit * 0.015, row,
                f"{counts['flagged']:.0f}/{counts['task_runs']:.0f} flagged",
                va="center", fontsize=SECONDARY_FONT_SIZE, color=SECONDARY_TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels(summary[key])
    ax.set_ylim(len(summary) - 0.5, -0.5)
    ax.set_xlim(0, limit)
    ax.set_xlabel(SHARE_XLABEL)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", alpha=GRID_ALPHA)
    ax.set_axisbelow(True)


def timeline_positions(dates: list[str], rounds: list[pd.Timestamp]) -> np.ndarray:
    """Slot positions of arbitrary dates on the categorical forecast-date axis.

    A round sits on its own integer slot; a date between two rounds is placed
    proportionally between them, so a change made mid-week shows up between the
    round it missed and the round it first touched.
    """
    known = [pd.Timestamp(round_date).value for round_date in rounds]
    wanted = [pd.Timestamp(date).value for date in dates]
    return np.interp(wanted, known, np.arange(len(rounds), dtype=float))


def _label_box(position: float, width: float, height: float, tier: float,
               align: str, clearance: float) -> tuple[float, float, float, float]:
    """Left, right, bottom and top of a placed label, padded sideways."""
    left = {"center": position - width / 2, "left": position,
            "right": position - width}[align]
    return left - clearance, left + width + clearance, tier, tier + height


def place_timeline_labels(positions: list[float], widths: list[float],
                          heights: list[float],
                          tiers: tuple[float, ...] = TIMELINE_LABEL_HEIGHTS,
                          clearance: float = TIMELINE_LABEL_CLEARANCE,
                          ) -> list[tuple[float, str]]:
    """A tier and a horizontal alignment for each label, with nothing overprinted.

    Every label stands on a stem rising from its marker to the label's tier.
    Two placements clash when their labels overlap, or when either stem runs up
    through the other label -- the case where a change a few days after another
    has its label struck through by its neighbour's stem. Labels are placed in
    date order, each taking the first placement that clashes with nothing
    placed so far (centred before hung to one side, the lower tier before the
    upper), and an earlier label is moved when a later one finds no room.

    All sizes are in data units of the timeline axes; ``widths`` and
    ``heights`` are the labels' measured extents.
    """
    candidates = [(tier, align) for align in TIMELINE_ALIGNMENTS for tier in tiers]

    def clashes(i: int, placed_i: tuple[float, str],
                j: int, placed_j: tuple[float, str]) -> bool:
        box_i = _label_box(positions[i], widths[i], heights[i], *placed_i, clearance)
        box_j = _label_box(positions[j], widths[j], heights[j], *placed_j, clearance)
        if (box_i[0] < box_j[1] and box_j[0] < box_i[1]
                and box_i[2] < box_j[3] and box_j[2] < box_i[3]):
            return True
        # A stem runs from the axis line up to its own label's tier.
        return any(box[0] < positions[k] < box[1] and tier > box[2]
                   for k, tier, box in ((i, placed_i[0], box_j),
                                        (j, placed_j[0], box_i)))

    placed: list[tuple[float, str]] = []

    def fill(index: int) -> bool:
        if index == len(positions):
            return True
        for candidate in candidates:
            if not any(clashes(index, candidate, earlier, placed[earlier])
                       for earlier in range(index)):
                placed.append(candidate)
                if fill(index + 1):
                    return True
                placed.pop()
        return False

    if not fill(0):
        raise ValueError("The timeline labels cannot be placed without "
                         "overprinting: shorten a label or add a tier.")
    return placed


def _add_timeline(fig: plt.Figure, date_ax: plt.Axes,
                  rounds: list[pd.Timestamp]) -> plt.Axes:
    """A dated band over the time course, sharing its x positions exactly.

    The band is placed against the date panel's own box rather than given a
    gridspec row, so the two axes keep identical x limits and a marker sits
    directly over the round it belongs to. Each label's tier and alignment come
    from :func:`place_timeline_labels`, which works from the labels' rendered
    sizes, so changes a few days apart neither overprint nor cross a stem.
    """
    box = date_ax.get_position()
    height = TIMELINE_HEIGHT_INCHES / fig.get_figheight()
    gap = TIMELINE_GAP_INCHES / fig.get_figheight()
    ax = fig.add_axes([box.x0, box.y1 + gap, box.width, height])
    left, right = date_ax.get_xlim()
    ax.set_xlim(left, right)
    ax.set_ylim(-0.42, 1.0)
    ax.axis("off")

    # An arrowhead on the right end says which way time runs.
    ax.annotate("", xy=(right, 0), xytext=(left, 0), annotation_clip=False,
                arrowprops=dict(arrowstyle="-|>", color=TIMELINE_COLOR,
                                linewidth=1.2, mutation_scale=18,
                                shrinkA=0, shrinkB=0))

    x = timeline_positions([date for date, _ in TIMELINE_EVENTS], rounds)
    labels = [ax.text(position, 0, label, ha="center", va="bottom",
                      fontsize=LEGEND_FONT_SIZE, color=TEXT, linespacing=1.35)
              for (_, label), position in zip(TIMELINE_EVENTS, x)]
    renderer = fig.canvas.get_renderer()
    to_data = ax.transData.inverted()
    extents = [to_data.transform(label.get_window_extent(renderer).get_points())
               for label in labels]
    placements = place_timeline_labels(
        list(x),
        [float(right_top[0] - left_bottom[0]) for left_bottom, right_top in extents],
        [float(right_top[1] - left_bottom[1]) for left_bottom, right_top in extents],
    )

    for (date, _), position, label, (tier, align) in zip(
            TIMELINE_EVENTS, x, labels, placements):
        label.set_y(tier)
        label.set_horizontalalignment(align)
        ax.plot([position, position], [0, tier - 0.03], color=TIMELINE_COLOR, lw=0.9)
        ax.plot([position], [0], marker="o", ms=TIMELINE_MARKER_SIZE,
                color=TIMELINE_COLOR, clip_on=False)
        ax.text(position, TIMELINE_DATE_HEIGHT,
                pd.Timestamp(date).strftime("%b %d"), ha="center", va="top",
                fontsize=LEGEND_FONT_SIZE, color=SECONDARY_TEXT)
    return ax


def _add_row_letters(fig: plt.Figure, rows: list[plt.Axes]) -> None:
    """Bold a), b), c) at the left edge of each row, as the paper figures do."""
    for letter, ax in zip("abcdefghijklmnopqrstuvwxyz", rows):
        transform = offset_copy(ax.transAxes, fig=fig, y=PANEL_LETTER_PAD,
                                units="points")
        fig.text(0, 1, f"{letter})", transform=transform, ha="left",
                 va="baseline", fontsize=PANEL_LETTER_FONT_SIZE,
                 fontweight="bold")


def _draw_focus_zoom(fig: plt.Figure, settings_ax: plt.Axes, target_ax: plt.Axes,
                     rows: list[int], limit: float) -> None:
    """Mark off the focus settings and tie them to the panel that looks inside.

    The y axis is inverted, so the smallest row index is the upper edge. A
    boundary line is drawn only where the region actually parts from the rest
    of the panel; an edge that already sits on the panel's own edge would just
    double the spine. The two connectors then run from the region's right-hand
    corners to the target panel's left-hand corners, reading as an expansion.
    """
    upper, lower = min(rows) - 0.5, max(rows) + 0.5
    bottom, top = settings_ax.get_ylim()
    for boundary in (upper, lower):
        if top < boundary < bottom:
            settings_ax.axhline(boundary, color=ZOOM_COLOR, lw=ZOOM_LINE_WIDTH,
                                ls=ZOOM_LINE_STYLE, zorder=3)
    for y_source, y_target in ((upper, 1.0), (lower, 0.0)):
        fig.add_artist(ConnectionPatch(
            xyA=(limit, y_source), coordsA=settings_ax.transData,
            xyB=(0.0, y_target), coordsB=target_ax.transAxes,
            color=ZOOM_COLOR, linewidth=ZOOM_LINE_WIDTH,
            linestyle=ZOOM_LINE_STYLE, zorder=0,
        ))


def build_figure(by_date: pd.DataFrame,
                 by_category: dict[str, pd.DataFrame]) -> plt.Figure:
    """The timeline of changes, the time course under it, the breakdowns below.

    ``GRID_TOP`` is where the timeline starts; the gridspec holding the two
    rows of bar panels begins under the timeline and the gap that follows it.
    """
    timeline_inches = TIMELINE_HEIGHT_INCHES + TIMELINE_GAP_INCHES
    height = ((timeline_inches + TOP_ROW_HEIGHT + BOTTOM_ROW_HEIGHT + ROW_GAP_INCHES)
              / (GRID_TOP - GRID_BOTTOM))
    fig = plt.figure(figsize=(FIGURE_WIDTH, height), facecolor="white")
    grid = fig.add_gridspec(
        2, 3,
        height_ratios=[TOP_ROW_HEIGHT, BOTTOM_ROW_HEIGHT],
        # The setting names are the longest row labels, the modes the shortest.
        width_ratios=[1.12, 1.0, 0.86],
        left=GRID_LEFT, right=GRID_RIGHT,
        top=GRID_TOP - timeline_inches / height, bottom=GRID_BOTTOM,
        # hspace is relative to the mean axes height.
        hspace=2 * ROW_GAP_INCHES / (TOP_ROW_HEIGHT + BOTTOM_ROW_HEIGHT),
        wspace=COLUMN_GAP,
    )
    date_ax = fig.add_subplot(grid[0, :])
    _draw_by_date(date_ax, by_date)
    timeline_ax = _add_timeline(fig, date_ax, list(by_date["forecast_date"]))

    widest = max(len(by_category[key]) for key in CATEGORY_KEYS)
    limit = _category_limit([by_category[key] for key in CATEGORY_KEYS])
    axes = {}
    for column, key in enumerate(CATEGORY_KEYS):
        ax = fig.add_subplot(grid[1, column])
        _draw_by_category(ax, by_category[key], key,
                          row_scale=len(by_category[key]) / widest, limit=limit)
        axes[key] = ax
    _draw_focus_zoom(fig, axes["setting"], axes[FOCUS_KEYS[0]],
                     focus_rows(by_category["setting"]), limit)
    _add_row_letters(fig, [timeline_ax, date_ax, axes[CATEGORY_KEYS[0]]])

    handles = [
        Patch(facecolor=color, edgecolor=BAR_EDGE, linewidth=BAR_EDGE_WIDTH,
              label=label)
        for _, color, label in STACK
    ]
    # Centred on the span the panels cover together, so it reads as one key for
    # all of them rather than as a note under any one.
    centre = (date_ax.get_position().x0 + date_ax.get_position().x1) / 2
    fig.legend(handles=handles, ncol=3, loc="upper center", frameon=False,
               fontsize=LEGEND_FONT_SIZE, columnspacing=2.2, handlelength=1.6,
               bbox_transform=fig.transFigure, bbox_to_anchor=(centre, LEGEND_Y))
    return fig


def apply_paper_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 220,
        "font.size": BASE_FONT_SIZE,
        "axes.titlesize": TITLE_FONT_SIZE,
        "axes.labelsize": AXIS_LABEL_FONT_SIZE,
        "xtick.labelsize": TICK_FONT_SIZE,
        "ytick.labelsize": TICK_FONT_SIZE,
        "legend.fontsize": LEGEND_FONT_SIZE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


def main() -> None:
    apply_paper_style()
    subtasks = collect_subtasks(CODEX_ROOT)
    subtasks = subtasks[config.up_to_last_date(subtasks["forecast_date"])]
    figure = build_figure(summarize_by_forecast_date(subtasks), category_summaries(subtasks))
    path = config.FIGURES / "biorisk_flagging.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    flagged = int(subtasks["biorisk_flagged"].sum())
    lost = int(subtasks["failed_after_flag"].sum())
    total = len(subtasks)
    print(f"Codex forecast task runs: {total}")
    print(f"  flagged for biological risk: {flagged} ({100 * flagged / total:.1f}%)")
    print(f"  lost to it (no model succeeded): {lost} ({100 * lost / total:.1f}%)")
    print(f"Saved {path.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
