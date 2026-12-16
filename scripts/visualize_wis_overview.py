"""WIS of the 13 standard Claude configurations against each baseline, at +1.

The paper figure (compact, with deaths): the cases and deaths boxplots side by
side, a box per configuration of its WIS over the forecast rounds and, lowest,
one of the baseline's WIS (dashed line: its median, dotted: its mean), then one
strip of per-round WIS panels per metric, one panel per data family.

Settings of one round can declare different anchors (data cutoffs) and, rarely,
different target dates, and the baseline depends on both. Each round therefore
takes one baseline value: that of the anchor the most settings declared, and
within it the target the most of them forecast; ties go to the later anchor and
target. The boxplots count over all settings, each family panel over its own.

The forecasts are the canonical cohort whose WIS is scored. The boxplots use
only forecasts whose target date is a Sunday, the weekly reporting day
(Claude's do-it-all forecast Fridays and Saturdays from late October); the
panels show every forecast. Axes are linear and capped (BOX_CAPS for the
boxplots, visualize_forecasts.SCORE_YMAX for the panels); values above a cap
are drawn as markers at the edge.

The figure is drawn once per baseline (BASELINES): persistence (main text),
INARCH Poisson and INARCH negative binomial (supplement).

Run: python scripts/visualize_wis_overview.py   (after the three collectors)
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

import collect_forecast_wis as cfw
import collect_inarch_baseline as ib
import collect_persistence_baseline as pb
import config
import visualize_forecasts as vf

# The baselines compared with the forecasts: key -> (name, table).
BASELINES = {
    "persistence": ("Persistence baseline", pb.OUT_PATH),
    "inarch": ("INARCH Poisson baseline", ib.OUT_PATH),
    "inarch_nb": ("INARCH negative-binomial baseline", ib.NB_OUT_PATH),
}
DATE_COLUMNS = ["forecast_date", "anchor_date", "interval_start", "horizon_date"]
# Where each baseline's paper figure goes, relative to results/figures/.
PAPER_FIGURES = {
    "persistence": "wis_overview_paper_h1_compact_with_deaths",
    "inarch": "Supplement/wis_overview_paper_h1_compact_with_deaths",
    "inarch_nb": "Supplement/inarch_nb_wis_overview_paper_h1_compact_with_deaths",
}
CAPS = vf.SCORE_YMAX["mean_wis"]           # the per-round line panels
BOX_CAPS = {"cases": 175, "deaths": 120}    # the boxplots: tighter, the boxes lie low
BASELINE_COLOR = "0.1"         # weekly persistence baseline, edge of its box
BASELINE_FACE = "0.78"         # fill of the persistence-baseline box
BASELINE_MEDIAN_COLOR = "0.4"  # its median and mean, the vertical lines of the boxplots
INK = "#222222"
MEAN_MARKER = dict(marker="D", ms=7, mfc="white", mec=INK, mew=1.4)   # box means
BOX_FACE_ALPHA = 0.55          # every box face, so the baseline lines show through
SHORT_SPAN_DAYS = 90           # panels spanning fewer days get dated ticks, not months

# Paper figure: Claude, cases +1 overview with the deaths +1 boxplot row below.
# Width and font sizes of visualize_claude_sources_methods; heights in inches.
PAPER_SOURCE = "Claude"
PAPER_HORIZON = "+1"
PAPER_WIDTH = 19.93
PAPER_TOP = 0.2
PAPER_BOX_HEIGHT = 5.6         # 13 settings and the baseline
PAPER_PANEL_GAP = 1.25         # between the two panel rows (month labels, family titles)
PAPER_GAP = 1.6                # below a boxplot or panel row (x tick labels and label)
PAPER_BOX_LEFT = 0.355         # room for the setting labels
PAPER_PANEL_LEFT = 0.06
PAPER_RIGHT = 0.985
PAPER_TICK_SIZE = 14
PAPER_LABEL_SIZE = 17
PAPER_TITLE_SIZE = 16
PAPER_LEGEND_SIZE = 14
PANEL_LETTERS = "abcdefghijklmnopqrstuvwxyz"
# Outlier dots and hatching that stay visible at one text width.
PAPER_BOX_STYLE = dict(flier_size=8, hatch_width=2.0)
# Compact variant: cases and deaths boxplots side by side, panels as a strip.
COMPACT_STRIP_HEIGHT = 3.6
COMPACT_BOX_GAP = 0.06         # between the cases and deaths boxplots (axis fraction)
COMPACT_BOTTOM = 2.6           # strip x label and the legend


def load_tables(wis_csv: Path, baseline_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    tables = []
    for path in (wis_csv, baseline_csv):
        table = pd.read_csv(path, dtype={"horizon": str}, parse_dates=DATE_COLUMNS)
        tables.append(table)
    return tables[0], tables[1]


def standard_settings(wis: pd.DataFrame, source: str) -> list[str]:
    """The provider's settings in the canonical cohort, in figure order."""
    main = wis[wis["source"].eq(source) & wis["selected"] & wis["experiment"].eq("main")]
    return sorted(main["setting"].unique(), key=vf.setting_sort_key)


def forecast_rows(wis: pd.DataFrame, baseline: pd.DataFrame | None, source: str,
                  metric: str, horizon: str,
                  experiments: tuple[str, ...] = ("main",)) -> pd.DataFrame:
    """Scored canonical forecasts of ``experiments`` at one metric and
    horizon, each with the WIS of the persistence baseline for its own target
    as ``pb_wis``; without a ``baseline`` table, the forecasts alone."""
    rows = wis[wis["source"].eq(source) & wis["selected"]
               & wis["experiment"].isin(experiments)
               & wis["metric"].eq(metric) & wis["horizon"].eq(horizon)
               & wis["wis_status"].eq("scored")]
    if baseline is None:
        if rows.duplicated(["setting", "forecast_date"]).any():
            raise ValueError(f"{source} {metric} {horizon}: a setting has two forecasts "
                             "on one date")
        return rows.copy()
    rows = rows.merge(baseline[pb.TARGET_KEYS + ["wis"]].rename(columns={"wis": "pb_wis"}),
                      on=pb.TARGET_KEYS, how="left", validate="many_to_one",
                      indicator=True)
    # A target missing from the baseline table means a stale table; one the
    # table holds unscored (no_baseline, not_converged) has pb_wis NaN and is
    # left out of the baseline's box and lines.
    if rows["_merge"].eq("left_only").any():
        missing = rows.loc[rows["_merge"].eq("left_only"), pb.TARGET_KEYS].drop_duplicates()
        raise ValueError(f"{len(missing)} scored {source} {metric} {horizon} target(s) "
                         "missing from the baseline table; rerun its collector:\n"
                         + missing.to_string(index=False))
    rows = rows.drop(columns="_merge")
    if rows.duplicated(["setting", "forecast_date"]).any():
        raise ValueError(f"{source} {metric} {horizon}: a setting has two forecasts "
                         "on one date")
    return rows


def round_baseline(rows: pd.DataFrame) -> pd.DataFrame:
    """Per forecast date, the baseline target of the anchor most of ``rows``
    declared and, within it, of the interval most of them forecast (ties: the
    later anchor, then the later target). Columns: the target, ``n_anchor`` and
    ``n_target`` (forecasts naming it) and its ``pb_wis``."""
    targets = (rows.groupby(["forecast_date", *pb.BASELINE_KEYS])
                   .agg(n_target=("setting", "size"), pb_wis=("pb_wis", "first"))
                   .reset_index())
    targets["n_anchor"] = targets.groupby(["forecast_date", "anchor_date"])[
        "n_target"].transform("sum")
    best = targets.sort_values(
        ["forecast_date", "n_anchor", "anchor_date", "n_target", "horizon_date"],
        ascending=[True, False, False, False, False]).drop_duplicates("forecast_date")
    return best.set_index("forecast_date")


def weekly_baseline(rows: pd.DataFrame) -> pd.Series:
    """Baseline WIS per forecast date, from the round's most named anchor."""
    return round_baseline(rows)["pb_wis"]


def baseline_values(rows: pd.DataFrame) -> pd.Series:
    """The baseline values of the boxplot row: one per round with a scored
    baseline."""
    return weekly_baseline(rows).dropna()


def setting_color(setting: str) -> str:
    return vf.WIS_OVERVIEW_COLORS[(vf.setting_task(setting), vf.setting_is_full(setting))]


def setting_label(setting: str) -> str:
    return vf.setting_display(setting)


def standard_legend(settings: list[str]) -> tuple[list, list]:
    """Legend entries of the settings: one per task and mode."""
    return vf._wis_overview_legend(settings, False)


@dataclass(frozen=True)
class Encoding:
    """How settings are drawn: colour and label of each, the group that gets
    its own panel (and a rule between groups in the boxplots), the group's
    title and order, and the legend entries of the settings. The default is
    the standard settings' encoding; other figures pass their own."""
    color: Callable[[str], str] = setting_color
    label: Callable[[str], str] = setting_label
    group: Callable[[str], str] = vf.setting_family
    group_label: Callable[[str], str] = lambda g: vf.SETTING_FAMILY_LABELS.get(g, g)
    group_order: Callable[[str], object] = vf.family_order_key
    legend: Callable[[list[str]], tuple[list, list]] = standard_legend
    # The baseline's name in box and legend; None draws no baseline at all
    # (no box, median and mean lines, per-round line or legend entries).
    baseline: str | None = "Persistence baseline"


STANDARD = Encoding()


def axis_top(values, cap: float) -> float:
    """The axis end: 8% above the largest value, but never past the cap."""
    values = pd.Series(list(values), dtype=float).dropna()
    return cap if values.empty else min(float(values.max()) * 1.08, cap)


def sunday_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """The forecasts whose target date is a Sunday, the weekly reporting day
    every setting is asked to forecast. Claude's do-it-all forecast Fridays and
    Saturdays from late October; the boxplots leave those out, the per-round
    panels show them."""
    return rows[rows["horizon_date"].dt.day_of_week.eq(6)]


def draw_box(ax, values: np.ndarray, position: int, top: float, color: str,
             face: str, hatch: str | None, alpha: float, flier_size: float = 4,
             hatch_width: float | None = None) -> bool:
    """One horizontal box at ``position``. Values beyond ``top`` are counted at
    a marker on the edge; returns whether there were any."""
    box = ax.boxplot(values, positions=[position], orientation="horizontal", widths=0.6,
                     patch_artist=True, manage_ticks=False, showmeans=True,
                     meanprops={**MEAN_MARKER, "zorder": 5},
                     medianprops=dict(color=INK, lw=2),
                     whiskerprops=dict(color=color, lw=1.4),
                     capprops=dict(color=color, lw=1.4),
                     flierprops=dict(marker="o", ms=flier_size, mfc=color, mec="none",
                                     alpha=0.7))
    # Only the face is translucent; outline and hatch stay opaque.
    for patch in box["boxes"]:
        patch.set(facecolor=mcolors.to_rgba(face, alpha), edgecolor=color, lw=1.6,
                  hatch=hatch)
        if hatch_width is not None:
            patch.set_hatch_linewidth(hatch_width)
    over = values > top
    if over.any():
        ax.plot([top], [position], marker=">", ms=9, color=color, clip_on=False, zorder=4)
        ax.annotate(f"{over.sum()}", (top, position), xytext=(-12, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=11,
                    color=INK)
    return bool(over.any())


def draw_boxplots(ax, rows: pd.DataFrame, settings: list[str], top: float,
                  enc: Encoding = STANDARD, **box_style) -> bool:
    """One horizontal box per setting, the first at the top, and the
    persistence baseline's box below them with a dashed line at its median and
    a dotted one at its mean through the whole axis (unless ``enc.baseline``
    is None). Returns whether a value lies beyond ``top`` and is drawn as a
    marker at the edge. ``box_style`` goes to ``draw_box`` (flier size, hatch
    width)."""
    clipped = False
    for i, setting in enumerate(settings):
        values = rows.loc[rows["setting"].eq(setting), "wis"].to_numpy(float)
        if not len(values):
            continue
        color, online = enc.color(setting), vf.setting_is_full(setting)
        clipped |= draw_box(ax, values, i, top, color, face="white" if online else color,
                            hatch="////" if online else None, alpha=BOX_FACE_ALPHA,
                            **box_style)
    counts = rows["setting"].value_counts()
    labels = [f"{enc.label(s)} (n={counts.get(s, 0)})" for s in settings]
    if enc.baseline is not None:
        baseline = baseline_values(rows).to_numpy(float)
        clipped |= draw_box(ax, baseline, len(settings), top, BASELINE_COLOR,
                            face=BASELINE_FACE, hatch=None, alpha=BOX_FACE_ALPHA,
                            **box_style)
        # Behind every box (boxes are at zorder 2), showing through their
        # semi-transparent faces alike; above the grid.
        ax.axvline(float(np.median(baseline)), color=BASELINE_MEDIAN_COLOR, ls="--",
                   lw=1.8, zorder=1)
        ax.axvline(float(np.mean(baseline)), color=BASELINE_MEDIAN_COLOR, ls=":", lw=2.2,
                   zorder=1)
        labels.append(f"{enc.baseline} (n={len(baseline)})")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=12)
    if enc.baseline is not None:
        ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xlim(0, top)
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
    # Light rules between the groups, a darker one above the baseline.
    families = [enc.group(s) for s in settings]
    for i in range(1, len(settings)):
        if families[i] != families[i - 1]:
            ax.axhline(i - 0.5, color="0.85", lw=0.8, zorder=0)
    if enc.baseline is not None:
        ax.axhline(len(settings) - 0.5, color="0.6", lw=1.0, zorder=0)
    return clipped


def plot_clipped_line(ax, dates: pd.DatetimeIndex, values: pd.Series, top: float,
                      **style) -> bool:
    """A line over ``dates`` with values above ``top`` drawn as ^ at the edge;
    missing rounds break the line."""
    y = values.reindex(dates).to_numpy(float)
    over = y > top
    ax.plot(dates, np.where(over, top, y), **style)
    if over.any():
        marker_style = {k: v for k, v in style.items() if k in ("color", "zorder")}
        ax.plot(dates[over], np.full(over.sum(), top), ls="none", marker="^", ms=9,
                clip_on=False, **marker_style)
    return bool(over.any())


def draw_family_panel(ax, rows: pd.DataFrame, family: str, settings: list[str],
                      dates: pd.DatetimeIndex, top: float,
                      enc: Encoding = STANDARD) -> bool:
    clipped = False
    members = [s for s in settings if enc.group(s) == family]
    for setting in members:
        values = rows.loc[rows["setting"].eq(setting)].set_index("forecast_date")["wis"]
        clipped |= plot_clipped_line(ax, dates, values, top, color=enc.color(setting),
                                     ls=vf.setting_linestyle(setting), lw=1.8, marker="o",
                                     ms=5, zorder=3)
    if enc.baseline is not None:
        family_rows = rows[rows["setting"].isin(members)]
        clipped |= plot_clipped_line(ax, dates, weekly_baseline(family_rows), top,
                                     color=BASELINE_COLOR, lw=2.4, marker="s", ms=5,
                                     zorder=2)
    ax.set_title(enc.group_label(family), loc="left", fontsize=15)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    return clipped


def draw_box_row(ax, rows: pd.DataFrame, settings: list[str], metric: str,
                 horizon: str, enc: Encoding = STANDARD, **box_style) -> bool:
    """The boxplot row of one metric from its Sunday-target forecasts, its WIS
    axis capped at BOX_CAPS; returns whether a value is clipped."""
    rows = sunday_rows(rows)
    values = [rows["wis"]] + ([baseline_values(rows)] if enc.baseline is not None else [])
    top = axis_top(pd.concat(values), BOX_CAPS[metric])
    clipped = draw_boxplots(ax, rows, settings, top, enc=enc, **box_style)
    ax.set_xlabel(f"{metric.capitalize()} WIS at {horizon} (lower is better)")
    return clipped


def draw_family_panels(fig, grid, rows: pd.DataFrame, settings: list[str],
                       metric: str, ncols: int = 2, enc: Encoding = STANDARD,
                       dates: pd.DatetimeIndex | None = None) -> bool:
    """The group panels of one metric in ``grid`` (``ncols`` per row), sharing
    both axes, from all forecasts, over ``dates`` (default: the forecast dates
    of ``rows``); returns whether a value is clipped."""
    if dates is None:
        dates = pd.DatetimeIndex(sorted(rows["forecast_date"].unique()))
    families = sorted({enc.group(s) for s in settings}, key=enc.group_order)
    weekly = ([] if enc.baseline is None else
              [weekly_baseline(rows[rows["setting"].map(enc.group).eq(f)])
               for f in families])
    top = axis_top(pd.concat([rows["wis"], *weekly]), CAPS[metric])
    clipped, panels = False, []
    for k, family in enumerate(families[:4]):
        share = panels[0] if panels else None
        ax = fig.add_subplot(grid[k // ncols, k % ncols], sharex=share, sharey=share)
        clipped |= draw_family_panel(ax, rows, family, settings, dates, top, enc)
        panels.append(ax)
    panels[0].set_ylim(0, top)
    last_row = (len(panels) - 1) // ncols
    # Months over a season; a span of a few weeks is labelled at its forecast
    # dates instead (every second one beyond four), or it would show a single
    # month name.
    short = (dates.max() - dates.min()).days < SHORT_SPAN_DAYS
    for k, ax in enumerate(panels):
        ax.xaxis.set_major_locator(
            mticker.FixedLocator(mdates.date2num(dates if len(dates) <= 4 else dates[::2]))
            if short else mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d" if short else "%b"))
        ax.xaxis.set_minor_locator(mdates.WeekdayLocator(byweekday=mdates.TU))
        # Every panel keeps its month labels; only the y labels are shared.
        ax.tick_params(labelbottom=True)
        if k % ncols:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel(f"{metric.capitalize()} WIS")
        if k // ncols == last_row:
            ax.set_xlabel("Forecast date")
    return clipped


def legend_entries(settings: list[str], line_clipped: bool, box_clipped: bool,
                   rows: pd.DataFrame | None = None,
                   enc: Encoding = STANDARD) -> tuple[list, list]:
    """Shared legend; with ``rows`` the baseline median and mean carry their
    values (one metric per figure). The clip markers are listed when used:
    ^ for a line point, > with a count for box values."""
    handles, labels = enc.legend(settings)
    if line_clipped:
        handles.append(Line2D([], [], marker="^", ls="none", color="0.2"))
        labels.append("line value above displayed WIS range")
    if box_clipped:
        handles.append(Line2D([], [], marker=">", ls="none", ms=9, color="0.2"))
        labels.append("box values above displayed WIS range (number: how many)")
    if enc.baseline is not None:
        handles += [Line2D([], [], color=BASELINE_COLOR, lw=2.4, marker="s", ms=5),
                    Line2D([], [], color=BASELINE_MEDIAN_COLOR, lw=1.8, ls="--"),
                    Line2D([], [], color=BASELINE_MEDIAN_COLOR, lw=2.2, ls=":")]
        median = "" if rows is None else f" ({baseline_median(rows):.1f})"
        mean = "" if rows is None else f" ({baseline_mean(rows):.1f})"
        labels += [f"{enc.baseline}, per round", f"{enc.baseline}, median{median}",
                   f"{enc.baseline}, mean{mean}"]
    handles.append(Line2D([], [], ls="none", **MEAN_MARKER))
    labels.append("Mean of a box")
    return handles, labels


def plot_paper_compact(cases: pd.DataFrame, deaths: pd.DataFrame, settings: list[str],
                       horizon: str, enc: Encoding = STANDARD,
                       deaths_strip: bool = False) -> plt.Figure:
    """Compact paper figure (reviewer suggestion 3): the cases and deaths
    boxplot rows side by side, sharing one column of setting labels, and the
    cases family panels as one strip of four below them. With
    ``deaths_strip`` a second strip below it holds the deaths family panels.
    Same width, font sizes and box style as ``plot_paper``."""
    rows_in = [PAPER_TOP, PAPER_BOX_HEIGHT, PAPER_GAP, COMPACT_STRIP_HEIGHT]
    if deaths_strip:
        rows_in += [PAPER_PANEL_GAP, COMPACT_STRIP_HEIGHT]
    rows_in.append(COMPACT_BOTTOM)
    height = sum(rows_in)
    edges = 1 - np.cumsum(rows_in) / height
    fig = plt.figure(figsize=(PAPER_WIDTH, height))
    box_grid = fig.add_gridspec(1, 2, left=PAPER_BOX_LEFT, right=PAPER_RIGHT,
                                top=edges[0], bottom=edges[1], wspace=COMPACT_BOX_GAP)
    cases_box = fig.add_subplot(box_grid[0, 0])
    deaths_box = fig.add_subplot(box_grid[0, 1], sharey=cases_box)
    box_clipped = draw_box_row(cases_box, cases, settings, "cases", horizon, enc=enc,
                               **PAPER_BOX_STYLE)
    box_clipped |= draw_box_row(deaths_box, deaths, settings, "deaths", horizon, enc=enc,
                                **PAPER_BOX_STYLE)
    deaths_box.tick_params(labelleft=False)   # one label column for both
    strips = [("cases", cases, edges[2], edges[3])]
    if deaths_strip:
        strips.append(("deaths", deaths, edges[4], edges[5]))
    line_clipped = False
    for k, (metric, rows, top, bottom) in enumerate(strips):
        strip = fig.add_gridspec(1, 4, left=PAPER_PANEL_LEFT, right=PAPER_RIGHT,
                                 top=top, bottom=bottom, wspace=0.06)
        first = len(fig.axes)
        line_clipped |= draw_family_panels(fig, strip, rows, settings, metric, ncols=4,
                                           enc=enc)
        if k < len(strips) - 1:
            for ax in fig.axes[first:]:
                ax.set_xlabel("")            # the strip below names the axis
    apply_paper_fonts(fig)

    handles, labels = legend_entries(settings, line_clipped, box_clipped, enc=enc)
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               fontsize=PAPER_LEGEND_SIZE, bbox_to_anchor=(0.5, strips[-1][3] - 0.9 / height))
    return fig


def apply_paper_fonts(fig: plt.Figure) -> None:
    """The paper font sizes on every axis of ``fig``, and a bold panel letter
    a), b), ... in reading order (the order the axes were added) before each
    axis' left title, for the figure caption to refer to."""
    for k, ax in enumerate(fig.axes):
        ax.tick_params(labelsize=PAPER_TICK_SIZE)
        ax.xaxis.label.set_size(PAPER_LABEL_SIZE)
        ax.yaxis.label.set_size(PAPER_LABEL_SIZE)
        title = f"{PANEL_LETTERS[k]}) {ax.get_title(loc='left')}".rstrip()
        ax.set_title(title, loc="left", fontsize=PAPER_TITLE_SIZE, fontweight="bold")


def main() -> None:
    """The compact Claude paper figure, once per baseline."""
    for key, (name, path) in BASELINES.items():
        wis, baseline = load_tables(cfw.OUT_DIR / "forecast_wis.csv", path)
        settings = standard_settings(wis, PAPER_SOURCE)
        cases, deaths = (forecast_rows(wis, baseline, PAPER_SOURCE, metric, PAPER_HORIZON)
                         for metric in ("cases", "deaths"))
        save(plot_paper_compact(cases, deaths, settings, PAPER_HORIZON,
                                replace(STANDARD, baseline=name), deaths_strip=True),
             config.FIGURES / PAPER_FIGURES[key])


def save(fig: plt.Figure, stem: Path) -> None:
    path = stem.with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {path.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
