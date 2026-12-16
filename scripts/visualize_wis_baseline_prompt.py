"""WIS of the baseline-comparison prompt against the standard prompt.

The baseline-in-prompt experiment ran Claude's isolated Counts task with two
prompts, the standard one and one that also asks for a comparison with a
baseline, each Restricted and Tool Enabled, from collect_forecast_wis.
BASE_START_DATE on. Two paper figures:

* wis_overview_h1: at +1, in the layout of visualize_wis_overview's figure,
  with the persistence baseline: the cases and deaths boxplots per setting,
  then the WIS per round, one panel per prompt;
* Supplement/wis_overview_h2_h4: the two prompts alone at +2, +3 and +4 (not
  covered by the baselines), one row per horizon with the boxplots and the WIS
  per round of all four settings; the WIS axes of a metric are shared by all
  three horizons.

Tables, cohort, Sunday targets in the boxplots, the per-round baseline, caps
and box style are those of visualize_wis_overview. One colour per prompt; Tool
Enabled settings are hatched boxes and dashed lines.

Run: python scripts/visualize_wis_baseline_prompt.py   (after the collectors)
"""
from __future__ import annotations

from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

import collect_forecast_wis as cfw
import config
import visualize_forecasts as vf
import visualize_wis_overview as ow

SOURCE = "Claude"
EXPERIMENTS = ("main", "baseline_in_prompt")
# The experiment's settings in figure order: (prompt, mode).
PROMPT_SETTINGS = {
    "counts-isolated-task": ("Standard prompt", vf.MODE_LABELS[False]),
    "counts-isolated-task-Free": ("Standard prompt", vf.MODE_LABELS[True]),
    "counts-base-isolated-task": ("Baseline-comparison prompt", vf.MODE_LABELS[False]),
    "counts-base-isolated-task-Free": ("Baseline-comparison prompt", vf.MODE_LABELS[True]),
}
GROUP_LABELS = {"counts": "Standard prompt", "counts-base": "Baseline-comparison prompt"}
PROMPT_COLORS = {"Standard prompt": "#0072B2", "Baseline-comparison prompt": "#D55E00"}

BOX_HEIGHT = 2.6               # inches: four settings and the baseline
BOX_LEFT = 0.27                # room for the setting labels
GAP = 1.6                      # below the boxplots (tick labels and x label)
PANEL_HEIGHT = 3.6
PANEL_GAP = 0.05               # between the cases and the deaths panels (figure fraction)
BOTTOM = 2.0                   # panel x labels and the legend
# The later-horizon figure: no baseline, two rows per horizon.
LATER_HORIZONS = ["+2", "+3", "+4"]
LATER_ROW_HEIGHT = 3.0         # inches: the four boxes, or a per-round axis
LATER_ROW_GAP = 1.7            # x tick labels and x labels, the next row's titles
LATER_BOX_RIGHT = 0.60         # the boxplots from BOX_LEFT to here, the lines after
LATER_LINE_LEFT = 0.655        # room for the per-round axes' WIS ticks
LATER_LINE_GAP = 0.24          # between the cases and the deaths lines (axis fraction)
LATER_STEM = "wis_overview_h2_h4"
DATE_PAD = pd.Timedelta(days=3)   # beyond the first and last round, so neighbouring
                                  # panels' edge date labels do not run together


def prompt_color(setting: str) -> str:
    return PROMPT_COLORS[PROMPT_SETTINGS[setting][0]]


def prompt_label(setting: str) -> str:
    prompt, mode = PROMPT_SETTINGS[setting]
    return f"{prompt} · {mode}"


def prompt_legend(settings: list[str]) -> tuple[list, list]:
    handles = [Line2D([], [], color=prompt_color(s), ls=vf.setting_linestyle(s), lw=2.2,
                      marker="o") for s in settings]
    return handles, [prompt_label(s) for s in settings]


PROMPT = ow.Encoding(color=prompt_color, label=prompt_label, group=vf.setting_family,
                     group_label=GROUP_LABELS.get,
                     group_order=lambda group: list(GROUP_LABELS).index(group),
                     legend=prompt_legend)
NO_BASELINE = replace(PROMPT, baseline=None)
# All four settings in one per-round axis: a single group.
ONE_AXIS = replace(NO_BASELINE, group=lambda setting: "all", group_label=lambda group: "",
                   group_order=lambda group: 0)


def prompt_rows(wis: pd.DataFrame, baseline: pd.DataFrame | None, metric: str,
                horizon: str) -> pd.DataFrame:
    """The experiment's four settings from the fork date on, scored, each with
    its own persistence-baseline WIS (``pb_wis``) unless ``baseline`` is None."""
    rows = ow.forecast_rows(wis, baseline, SOURCE, metric, horizon, EXPERIMENTS)
    return rows[rows["setting"].isin(PROMPT_SETTINGS)
                & rows["forecast_date"].ge(cfw.BASE_START_DATE)].copy()


def plot_prompt_overview(cases: pd.DataFrame, deaths: pd.DataFrame, horizon: str,
                         enc: ow.Encoding = PROMPT) -> plt.Figure:
    settings = list(PROMPT_SETTINGS)
    rows_in = [ow.PAPER_TOP, BOX_HEIGHT, GAP, PANEL_HEIGHT, BOTTOM]
    height = sum(rows_in)
    edges = 1 - np.cumsum(rows_in) / height
    fig = plt.figure(figsize=(ow.PAPER_WIDTH, height))
    box_grid = fig.add_gridspec(1, 2, left=BOX_LEFT, right=ow.PAPER_RIGHT,
                                top=edges[0], bottom=edges[1], wspace=ow.COMPACT_BOX_GAP)
    cases_box = fig.add_subplot(box_grid[0, 0])
    deaths_box = fig.add_subplot(box_grid[0, 1], sharey=cases_box)
    box_clipped = ow.draw_box_row(cases_box, cases, settings, "cases", horizon,
                                  enc=enc, **ow.PAPER_BOX_STYLE)
    box_clipped |= ow.draw_box_row(deaths_box, deaths, settings, "deaths", horizon,
                                   enc=enc, **ow.PAPER_BOX_STYLE)
    deaths_box.tick_params(labelleft=False)   # one label column for both

    # Cases panels left, deaths panels right, each pair sharing its WIS axis.
    halves = fig.add_gridspec(1, 2, left=ow.PAPER_PANEL_LEFT, right=ow.PAPER_RIGHT,
                              top=edges[2], bottom=edges[3], wspace=PANEL_GAP * 4)
    line_clipped = False
    for half, (metric, rows) in zip(halves, (("cases", cases), ("deaths", deaths))):
        grid = half.subgridspec(1, 2, wspace=0.06)
        line_clipped |= ow.draw_family_panels(fig, grid, rows, settings, metric,
                                              ncols=2, enc=enc)
    ow.apply_paper_fonts(fig)

    handles, labels = ow.legend_entries(settings, line_clipped, box_clipped, enc=enc)
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               fontsize=ow.PAPER_LEGEND_SIZE, bbox_to_anchor=(0.5, edges[3] - 0.9 / height))
    return fig


def plot_later_horizons(rows: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
                        enc: ow.Encoding = NO_BASELINE) -> plt.Figure:
    """``rows[horizon]``: the (cases, deaths) rows of ``prompt_rows`` of each
    horizon, in figure order. One row per horizon: the cases and deaths
    boxplots, then the WIS per round of all four settings in one axis per
    metric."""
    settings = list(PROMPT_SETTINGS)
    horizons = list(rows)
    height = (ow.PAPER_TOP + LATER_ROW_HEIGHT * len(horizons)
              + LATER_ROW_GAP * (len(horizons) - 1) + BOTTOM)
    fig = plt.figure(figsize=(ow.PAPER_WIDTH, height))
    dates = pd.DatetimeIndex(sorted(pd.concat(
        [r["forecast_date"] for pair in rows.values() for r in pair]).unique()))
    boxes = {"cases": [], "deaths": []}
    lines = {"cases": [], "deaths": []}
    line_clipped = box_clipped = False
    top = 1 - ow.PAPER_TOP / height
    for k, (horizon, (cases, deaths)) in enumerate(rows.items()):
        bottom = top - LATER_ROW_HEIGHT / height
        box_grid = fig.add_gridspec(1, 2, left=BOX_LEFT, right=LATER_BOX_RIGHT, top=top,
                                    bottom=bottom, wspace=ow.COMPACT_BOX_GAP)
        cases_box = fig.add_subplot(box_grid[0, 0])
        deaths_box = fig.add_subplot(box_grid[0, 1], sharey=cases_box)
        for ax, metric, metric_rows in ((cases_box, "cases", cases),
                                        (deaths_box, "deaths", deaths)):
            box_clipped |= ow.draw_box_row(ax, metric_rows, settings, metric, horizon,
                                           enc=enc, **ow.PAPER_BOX_STYLE)
            # Narrow boxplots: the label without "(lower is better)", or the
            # two would run together.
            ax.set_xlabel(f"{metric.capitalize()} WIS at {horizon}")
            boxes[metric].append(ax)
        deaths_box.tick_params(labelleft=False)   # one label column for both
        cases_box.set_title(f"Horizon {horizon}", loc="left")

        line_grid = fig.add_gridspec(1, 2, left=LATER_LINE_LEFT, right=ow.PAPER_RIGHT,
                                     top=top, bottom=bottom, wspace=LATER_LINE_GAP)
        for cell, (metric, metric_rows) in zip(line_grid, (("cases", cases),
                                                          ("deaths", deaths))):
            line_clipped |= ow.draw_family_panels(fig, cell.subgridspec(1, 1), metric_rows,
                                                  settings, metric, ncols=1,
                                                  enc=replace(ONE_AXIS, legend=enc.legend),
                                                  dates=dates)
            ax = fig.axes[-1]
            ax.set_title(f"{metric.capitalize()} per round", loc="left")
            ax.set_ylabel("WIS")
            if k < len(horizons) - 1:
                ax.set_xlabel("")            # the lowest row names the axis
            lines[metric].append(ax)
        top = bottom - LATER_ROW_GAP / height

    # One WIS scale per metric over all horizons (boxes and lines apart, as
    # their caps differ); each row's own end is at most the shared one, so the
    # clip markers stay at the cap. Every line axis spans the same rounds: a
    # later horizon's line ends early.
    for metric in boxes:
        end = max(ax.get_xlim()[1] for ax in boxes[metric])
        for ax in boxes[metric]:
            ax.set_xlim(0, end)
        end = max(ax.get_ylim()[1] for ax in lines[metric])
        for ax in lines[metric]:
            ax.set_ylim(0, end)
            ax.set_xlim(dates.min() - DATE_PAD, dates.max() + DATE_PAD)
    ow.apply_paper_fonts(fig)

    handles, labels = ow.legend_entries(settings, line_clipped, box_clipped, enc=enc)
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               fontsize=ow.PAPER_LEGEND_SIZE, bbox_to_anchor=(0.5, bottom - 0.9 / height))
    return fig


def main() -> None:
    """The +1 figure against the persistence baseline, and the later horizons."""
    name, path = ow.BASELINES["persistence"]
    wis, baseline = ow.load_tables(cfw.OUT_DIR / "forecast_wis.csv", path)
    cases, deaths = (prompt_rows(wis, baseline, metric, "+1") for metric in ("cases", "deaths"))
    ow.save(plot_prompt_overview(cases, deaths, "+1", replace(PROMPT, baseline=name)),
            config.FIGURES / "wis_overview_h1")
    later = {horizon: tuple(prompt_rows(wis, None, metric, horizon) for metric in ("cases", "deaths"))
             for horizon in LATER_HORIZONS}
    ow.save(plot_later_horizons(later), config.FIGURES / "Supplement" / LATER_STEM)


if __name__ == "__main__":
    main()
