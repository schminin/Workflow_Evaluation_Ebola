"""Compare the do-it-all forecasts of Claude Opus 5.5 and Claude Fable 5.1.

Both newer-model clones, ``Ebola_Forecast_Opus`` and ``Ebola_Forecast_Fable``,
were forked from the original do-it-all clone (``Ebola-Forecast-Claude-no-limits``,
Claude Opus 5) on 2026-09-28. Their forecasts up to 2026-09-22 are byte-identical
copies of the original's and are left out. From 2026-09-30 each produced its own
weekly forecasts on Wednesdays, in parallel with the original agent, which
issued its forecasts on Tuesdays. The original therefore enters as a reference,
and the three forecasts of one week form a round. The transcripts confirm the
models: claude-opus-5 for the original in every round, claude-opus-5-5 and
claude-fable-5-1 for the newer clones. On 2026-10-28, 11-04 and 11-11 the Fable
agent delegated some web research to Opus 5.5 subagents; Fable wrote every
forecast.

The paper figure: a) and b) each
model's +1 median, 50 % and 90 % prediction intervals per round against the
observed interval-new count of that forecast's own interval; c) and d) mean
interval-new WIS by ordinal horizon over the rounds in which every model is
scored, with a star on the lowest mean per metric and horizon (all tied models
get one). There are no panel titles; the y labels name the metric. The legend
gives each model's issue weekday, read from its forecast dates. The forecasts use the canonical score-blind selection
(``forecast_selection.py``) and the interval-new observations and WIS of
``visualize_forecasts.py``.

Opus 5.5 and Fable 5.1 declared the same anchor in every round. From October 27
the original anchored one or two days earlier, so its targets (and observations)
can differ from theirs.

Run: python scripts/visualize_newer_models.py
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/newer-models-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

import config
import paper_figure_style as style
import visualize_forecasts as vf
from forecast_selection import select_forecast_outputs


DATA_ROOT = config.DATA_ROOT
FIGURE_STEM = "newer_models_do_it_all"
# The first forecast after the fork; earlier files are shared copies.
START_DATE = pd.Timestamp("2026-09-29")

# Left-to-right order within a round. The original keeps the orange of "do it
# all" in score_wis_by_data_setting; the newer models take the blue and reddish
# purple of the same colour-vision-safe palette (validated: worst CVD Delta E 9.6).
MODEL_SPECS = [
    {"setting": "opus-5", "repo": "Ebola-Forecast-Claude-no-limits",
     "label": "Claude Opus 5 (original)", "color": "#E69F00"},
    {"setting": "opus-5.5", "repo": "Ebola_Forecast_Opus",
     "label": "Claude Opus 5.5", "color": "#0072B2"},
    {"setting": "fable-5.1", "repo": "Ebola_Forecast_Fable",
     "label": "Claude Fable 5.1", "color": "#CC79A7"},
]
MODEL_ORDER = [spec["setting"] for spec in MODEL_SPECS]
MODEL_META = {spec["setting"]: spec for spec in MODEL_SPECS}
METRICS = ["cases", "deaths"]
FIRST_HORIZON = vf.HORIZON_ORDER[0]

ROUND_GROUP_WIDTH = 0.8
MODEL_BOX_SHARE = 0.68
WIS_LINE_WIDTH = 2.2
WIS_MARKER_SIZE = 8
# The best-model star of score_wis_by_data_setting.
STAR_SIZE = 360
STAR_DODGE = 0.10
# Physical sizes in inches, so the panels keep their proportions.
TOP_MARGIN = 0.65
FORECAST_ROW = 3.6
WIS_ROW = 2.8
ROW_GAP = 1.6
BOTTOM_MARGIN = 1.25


def load_model_forecasts() -> pd.DataFrame:
    """Joint-task number forecasts of the three do-it-all clones after the fork."""
    frames, missing = [], []
    for spec in MODEL_SPECS:
        number_dir = DATA_ROOT / spec["repo"] / "forecasts" / "all" / "numbers"
        files = sorted(number_dir.glob("*.csv")) if number_dir.is_dir() else []
        if not files:
            missing.append(str(number_dir.relative_to(DATA_ROOT)))
        for path in files:
            frame = pd.read_csv(path)
            frame["setting"] = spec["setting"]
            frame["source"] = "Claude"
            frame["forecast_file"] = str(path.relative_to(DATA_ROOT))
            frames.append(frame)
    if missing:
        raise FileNotFoundError("Missing do-it-all forecast directories or CSVs: "
                                + ", ".join(missing))
    forecasts = vf.clean_forecasts(pd.concat(frames, ignore_index=True))
    forecasts = forecasts[forecasts["forecast_date"].ge(START_DATE)]
    annotated = select_forecast_outputs(forecasts)
    return annotated[annotated["selected"]].drop(columns="selected")


def assign_rounds(scored: pd.DataFrame) -> pd.DataFrame:
    """Group forecasts by calendar week; each model must forecast once per week.

    A round is labelled with its latest forecast date, the newer models' date.
    """
    d = scored.copy()
    dates = d["forecast_date"]
    d["round_week"] = dates - pd.to_timedelta(dates.dt.weekday, unit="D")
    per_model = d.groupby(["round_week", "setting"])["forecast_date"].nunique()
    if per_model.gt(1).any():
        raise ValueError("A model forecast more than once in one week:\n"
                         + per_model[per_model.gt(1)].to_string())
    d["round_date"] = d.groupby("round_week")["forecast_date"].transform("max")
    return d


def mean_wis_by_horizon(scored: pd.DataFrame) -> pd.DataFrame:
    """Mean WIS per model, metric and horizon over rounds scored for every model."""
    rows = []
    for (metric, horizon), group in scored.groupby(["metric", "horizon"]):
        wide = group.pivot_table(index="round_date", columns="setting", values="wis")
        wide = wide.reindex(columns=MODEL_ORDER).dropna()
        for setting in MODEL_ORDER:
            rows.append({"metric": metric, "horizon": horizon,
                         "horizon_rank": vf.HORIZON_RANK[horizon], "setting": setting,
                         "n_rounds": len(wide), "mean_wis": wide[setting].mean()})
    summary = pd.DataFrame(rows)
    # Every tied model is best, as in score_wis_by_data_setting.
    lowest = summary.groupby(["metric", "horizon"])["mean_wis"].transform("min")
    summary["best"] = np.isclose(summary["mean_wis"], lowest, rtol=1e-10, atol=1e-12)
    return summary.sort_values(["metric", "horizon_rank", "setting"])


def issue_weekdays(forecasts: pd.DataFrame) -> dict[str, str]:
    """The weekday each model issued its forecasts on, e.g. ``"Tuesdays"``."""
    days = {}
    for setting, dates in forecasts.groupby("setting")["forecast_date"]:
        names = dates.dt.day_name().unique()
        if len(names) != 1:
            raise ValueError(f"{setting} issued forecasts on several weekdays: {names}")
        days[setting] = f"{names[0]}s"
    return days


def _slot_offsets(count: int) -> tuple[np.ndarray, float]:
    slot = ROUND_GROUP_WIDTH / count
    return slot * (np.arange(count) - (count - 1) / 2), slot


def _draw_first_horizon(ax: plt.Axes, data: pd.DataFrame, rounds: list) -> None:
    offsets, slot = _slot_offsets(len(MODEL_ORDER))
    position = {date: i for i, date in enumerate(rounds)}
    for setting, offset in zip(MODEL_ORDER, offsets):
        color = MODEL_META[setting]["color"]
        for _, row in data[data["setting"].eq(setting)].iterrows():
            x = position[row["round_date"]] + offset
            style.draw_forecast_interval(ax, x, slot * MODEL_BOX_SHARE, row, color=color)
            # Each forecast is scored on its own interval; where the models
            # share a target these bars join into one across the round.
            style.draw_observed(ax, x - slot / 2, x + slot / 2, row["actual_new"])
    ax.set_xticks(range(len(rounds)))
    ax.set_xticklabels([f"{date:%b %-d}" for date in rounds], rotation=45, ha="right",
                       rotation_mode="anchor")
    ax.set_xlim(-0.6, len(rounds) - 0.4)
    top = np.nanmax([data["hi90"].max(), data["actual_new"].max()])
    ax.set_ylim(0, top * 1.06)
    ax.set_xlabel("Forecast week (date of the Wednesday forecasts)")
    style.style_value_axis(ax)


def _draw_mean_wis(ax: plt.Axes, summary: pd.DataFrame) -> None:
    for setting in MODEL_ORDER:
        sub = summary[summary["setting"].eq(setting)].sort_values("horizon_rank")
        ax.plot(sub["horizon_rank"], sub["mean_wis"], color=MODEL_META[setting]["color"],
                lw=WIS_LINE_WIDTH, marker="o", markersize=WIS_MARKER_SIZE, zorder=3)
    # Tied winners sit side by side so that every star stays visible.
    best = summary[summary["best"]].copy()
    tied = best.groupby("horizon_rank")["setting"]
    best["star_x"] = best["horizon_rank"] + STAR_DODGE * (
        tied.cumcount() - (tied.transform("size") - 1) / 2)
    for row in best.itertuples():
        ax.scatter(row.star_x, row.mean_wis, marker="*", s=STAR_SIZE,
                   color=MODEL_META[row.setting]["color"], edgecolor="white",
                   linewidth=1.1, zorder=7)
    ticks = summary.drop_duplicates("horizon_rank").sort_values("horizon_rank")
    ax.set_xticks(ticks["horizon_rank"].tolist())
    ax.set_xticklabels([f"{h}\nn = {n}" for h, n in zip(ticks["horizon"], ticks["n_rounds"])])
    ax.set_xlim(ticks["horizon_rank"].min() - 0.3, ticks["horizon_rank"].max() + 0.3)
    ax.set_ylim(0, summary["mean_wis"].max() * 1.1)
    ax.set_xlabel("Ordinal horizon · scored rounds")
    style.style_value_axis(ax)


def plot_figure(scored: pd.DataFrame, summary: pd.DataFrame, weekdays: dict[str, str],
                stem: Path) -> list[Path]:
    first = scored[scored["horizon"].eq(FIRST_HORIZON)]
    rounds = sorted(first["round_date"].unique())
    height = TOP_MARGIN + FORECAST_ROW + ROW_GAP + WIS_ROW + BOTTOM_MARGIN
    with plt.rc_context(style.RC):
        fig = plt.figure(figsize=(style.FIGURE_WIDTH, height), facecolor="white")
        grid = fig.add_gridspec(
            2, 2, height_ratios=[FORECAST_ROW, WIS_ROW], left=0.06, right=0.985,
            top=1 - TOP_MARGIN / height, bottom=BOTTOM_MARGIN / height, wspace=0.16,
            hspace=ROW_GAP / ((FORECAST_ROW + WIS_ROW) / 2),
        )
        forecast_axes = [fig.add_subplot(grid[0, i]) for i in range(2)]
        wis_axes = [fig.add_subplot(grid[1, i]) for i in range(2)]
        # No panel titles: the y labels name the metric.
        for ax, metric in zip(forecast_axes, METRICS):
            _draw_first_horizon(ax, first[first["metric"].eq(metric)], rounds)
            ax.set_ylabel(f"New {metric} at +1")
        for ax, metric in zip(wis_axes, METRICS):
            _draw_mean_wis(ax, summary[summary["metric"].eq(metric)])
            ax.set_ylabel(f"Mean WIS ({metric})")
        style.add_panel_letters(fig, [*forecast_axes, *wis_axes])

        legend_y = style.legend_top(fig, wis_axes)
        model_handles = [
            Line2D([0], [0], color=spec["color"], lw=WIS_LINE_WIDTH, marker="o",
                   markersize=WIS_MARKER_SIZE,
                   label=f"{spec['label']} · issued {weekdays[spec['setting']]}")
            for spec in MODEL_SPECS
        ]
        model_handles.append(Line2D(
            [], [], marker="*", markersize=17, ls="none", color="0.2",
            markeredgecolor="white", markeredgewidth=1.0,
            label="Lowest mean WIS at horizon",
        ))
        style.add_legend(fig, model_handles, wis_axes[0].get_position().x0, legend_y)
        style.add_legend(fig, style.interval_legend_handles(color="0.35"),
                         wis_axes[1].get_position().x0, legend_y, ncol=2)
        return style.save_png(fig, stem)


def main() -> None:
    forecasts = load_model_forecasts()
    scored = vf.add_scores(vf.augment_with_truth_and_baseline(forecasts, vf.load_observations()))
    scored = assign_rounds(scored)
    summary = mean_wis_by_horizon(scored)
    stem = config.FIGURES / "Supplement" / FIGURE_STEM
    stem.parent.mkdir(parents=True, exist_ok=True)
    saved = plot_figure(scored, summary, issue_weekdays(forecasts), stem)
    print(summary.pivot_table(index=["metric", "horizon", "n_rounds"], columns="setting",
                              values="mean_wis")[MODEL_ORDER].round(1).to_string())
    for path in saved:
        print(f"Saved {path.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
