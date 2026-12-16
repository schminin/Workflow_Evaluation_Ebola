"""Paper figures of interval-average daily cases and deaths by forecast horizon.

Run: python scripts/visualize_predictions_vs_observations.py
"""
from __future__ import annotations

import math
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/predictions-observations-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

import config
import visualize_forecasts as vf


# Match sources_and_forecast_methods at the same physical publication width.
FIGURE_WIDTH = 19.93
PREDICTION = "#0072B2"
INTERVAL_50 = "#B3D5E8"
INTERVAL_90 = "#E5F0F6"
OBSERVATION = "#000000"
PAPER_STYLE = {
    "font.size": 15,
    "axes.titlesize": 16,
    "axes.labelsize": 17,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 220,
    "svg.fonttype": "none",
}


def prepare_plot_data(forecasts: pd.DataFrame, observations: pd.Series,
                      metric: str = "cases") -> pd.DataFrame:
    """Match each submitted new-count forecast to its exact observation window.

    Later horizons require the preceding target from the same selected output.
    A missing horizon must not silently extend the observation window. Missing
    endpoint observations remain missing; pending forecasts are retained.
    """
    if metric not in vf.METRICS:
        raise ValueError(f"Unknown forecast metric: {metric}")
    data = forecasts.loc[forecasts["metric"].eq(metric)].copy()
    keys = ["source", "setting", "forecast_date", "anchor_date", "forecast_file"]
    data["horizon_number"] = data["horizon"].map(
        {h: i + 1 for i, h in enumerate(vf.HORIZON_ORDER)}
    )
    if data["horizon_number"].isna().any():
        raise ValueError(f"Unknown forecast horizon in {metric} forecasts")
    previous = data[keys + ["horizon_number", "horizon_date"]].copy()
    previous["horizon_number"] += 1
    previous = previous.rename(columns={"horizon_date": "interval_start"})
    data = data.merge(previous, on=keys + ["horizon_number"], how="left",
                      validate="one_to_one")
    first = data["horizon_number"].eq(1)
    data.loc[first, "interval_start"] = data.loc[first, "anchor_date"]
    data["interval_days"] = (data["horizon_date"] - data["interval_start"]).dt.days
    data["actual_new"] = [
        vf.observed_exact(observations, end) - vf.observed_exact(observations, start)
        if pd.notna(start) and end > start else np.nan
        for start, end in zip(data["interval_start"], data["horizon_date"])
    ]
    for level in (50, 90):
        columns = [f"lo{level}", "median", f"hi{level}"]
        data[f"valid_{level}"] = (
            np.isfinite(data[columns]).all(axis=1)
            & data[columns[0]].le(data["median"])
            & data["median"].le(data[columns[2]])
        )
    nested = data["lo90"].le(data["lo50"]) & data["hi50"].le(data["hi90"])
    crossed = data["valid_50"] & data["valid_90"] & ~nested
    data.loc[crossed, ["valid_50", "valid_90"]] = False
    # A fixed positive duration scales the median and all interval quantiles.
    # Unknown/non-positive windows cannot define a daily average.
    days = data["interval_days"].where(data["interval_days"].gt(0))
    for column in ("median", "lo50", "hi50", "lo90", "hi90", "actual_new"):
        data[f"daily_{column}"] = data[column] / days
    return data.sort_values(["setting", "horizon_number", "horizon_date"])


def panel_title(setting: str) -> str:
    family = vf.setting_family(setting)
    label = vf.SETTING_FAMILY_LABELS.get(family, family)
    if setting == "do-it-all":
        return label + "\nAll tasks · online"
    task = "Isolated task" if vf.setting_task(setting) == vf.ISOLATED_TASK else "All tasks"
    mode = "online" if vf.setting_is_full(setting) else "offline"
    return f"{label}\n{task} · {mode}"


def panel_series(data: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Insert gaps for missing forecast rounds; never average distinct outputs."""
    if data["horizon_date"].duplicated().any():
        raise ValueError("Multiple forecasts for one setting/horizon/target date")
    return data.set_index("horizon_date").reindex(dates)


def panel_dates(data: pd.DataFrame, schedule: pd.Series) -> pd.DatetimeIndex:
    """Use actual targets; add a gap only for a round missing from this setting.

    Settings sometimes target different weekdays in the same round. Inserting
    every other setting's target would introduce artificial breaks in all lines.
    """
    missing = schedule.loc[~schedule.index.isin(data["forecast_date"])]
    return pd.DatetimeIndex(sorted(set(data["horizon_date"]) | set(missing)))


def build_figure(data: pd.DataFrame, horizon: str, source: str):
    subset = data.loc[data["horizon"].eq(horizon)]
    if subset.empty:
        raise ValueError(f"No {source} forecasts for horizon {horizon}")
    metrics = data["metric"].unique()
    if len(metrics) != 1 or metrics[0] not in vf.METRICS:
        raise ValueError("Each figure must contain exactly one metric: cases or deaths")
    metric = metrics[0]
    settings = sorted(data["setting"].unique(), key=vf.setting_sort_key)
    ncols = 4
    # Reserve the cells beside the last panel for the legend.
    nrows = math.ceil((len(settings) + 1) / ncols)
    show_duration = horizon == "+1"
    dates = pd.DatetimeIndex(sorted(subset["horizon_date"].unique()))
    schedule = subset.groupby("forecast_date")["horizon_date"].agg(lambda s: s.mode().iloc[0])
    with plt.rc_context(PAPER_STYLE):
        # Increase row gaps while retaining approximately the same panel height.
        fig = plt.figure(figsize=(FIGURE_WIDTH, (4.45 if show_duration else 3.65) * nrows + 0.7))
        grid = fig.add_gridspec(nrows, ncols, left=0.075, right=0.99,
                               top=0.96, bottom=0.035, wspace=0.16,
                               hspace=0.75 if show_duration else 0.70)
        axes, strips = [], []
        for i, setting in enumerate(settings):
            row, col = divmod(i, ncols)
            cell = grid[row, col]
            if show_duration:
                inner = cell.subgridspec(2, 1, height_ratios=[3.6, 0.85], hspace=0.12)
                cell = inner[0]
            ax = fig.add_subplot(cell, sharex=axes[0] if axes else None,
                                 sharey=axes[0] if axes else None)
            axes.append(ax)
            setting_data = subset.loc[subset["setting"].eq(setting)]
            targets = panel_dates(setting_data, schedule)
            series = panel_series(setting_data, targets)
            # Marginal prediction intervals scaled to daily rates.
            for level, color in ((90, INTERVAL_90), (50, INTERVAL_50)):
                valid = series[f"valid_{level}"].eq(True)
                low = series[f"daily_lo{level}"].where(valid)
                high = series[f"daily_hi{level}"].where(valid)
                ax.fill_between(targets, low.to_numpy(float), high.to_numpy(float),
                                color=color, linewidth=0, zorder=1)
                # A filled band has no width for an isolated forecast round.
                ax.vlines(targets, low, high, color=color,
                          linewidth=3 if level == 90 else 5, zorder=2)
            ax.plot(targets, series["daily_median"], color=PREDICTION, marker="o",
                    markersize=4, linewidth=2.2, zorder=3)
            ax.plot(targets, series["daily_actual_new"], color=OBSERVATION,
                    marker="s", markersize=4, linewidth=2.0, zorder=4)
            ax.set_title(panel_title(setting), pad=13)
            ax.grid(axis="y", alpha=0.18, linewidth=0.7)
            ax.set_axisbelow(True)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.tick_params(axis="y", labelleft=col == 0)
            date_ax = ax
            if show_duration:
                strip = fig.add_subplot(inner[1], sharex=ax,
                                        sharey=strips[0] if strips else None)
                strips.append(strip)
                strip.plot(targets, series["interval_days"].where(series["interval_days"].gt(0)),
                           color="0.45", linewidth=1.4, marker="s", markersize=3)
                strip.axhline(7, color="0.7", linewidth=0.8, linestyle=":")
                strip.tick_params(axis="y", labelleft=col == 0)
                strip.grid(axis="y", alpha=0.12, linewidth=0.7)
                ax.tick_params(axis="x", bottom=False, labelbottom=False)
                if col == 0:
                    strip.set_ylabel("Days")
                date_ax = strip
            date_ax.xaxis.set_major_locator(mdates.MonthLocator())
            date_ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
            date_ax.tick_params(axis="x", labelbottom=True)
            if col == 0:
                ax.set_ylabel(f"Average new {metric}\nper day")
        # Include all valid intervals and negative corrections on shared axes.
        plotted = pd.concat([
            subset["daily_median"],
            subset.loc[subset["valid_50"], "daily_lo50"],
            subset.loc[subset["valid_50"], "daily_hi50"],
            subset.loc[subset["valid_90"], "daily_lo90"],
            subset.loc[subset["valid_90"], "daily_hi90"],
        ]).dropna()
        plotted = pd.concat([plotted, subset["daily_actual_new"].dropna()])
        axes[0].set_ylim(min(0, plotted.min()) * 1.05, max(1, plotted.max()) * 1.05)
        axes[0].set_xlim(dates.min() - pd.Timedelta(days=3),
                         dates.max() + pd.Timedelta(days=3))
        if strips:
            max_days = max(7, subset["interval_days"].max())
            strips[0].set_ylim(0, max_days * 1.12)
            strips[0].set_yticks([7, max_days] if max_days > 14 else [0, max_days])
        handles = [
            Line2D([], [], color=PREDICTION, marker="o", markersize=5,
                   label="Predicted median"),
            Line2D([], [], color=OBSERVATION, marker="s", markersize=5,
                   label="Observed"),
            Patch(facecolor=INTERVAL_50, label="50% prediction interval"),
            Patch(facecolor=INTERVAL_90, label="90% prediction interval"),
        ]
        if show_duration:
            handles.append(Line2D([], [], color="0.45", marker="s", markersize=3,
                                  label="Interval length (days)"))
        legend_row, legend_col = divmod(len(settings), ncols)
        legend_ax = fig.add_subplot(grid[legend_row, legend_col:])
        legend_ax.set_axis_off()
        legend_ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 0.9),
                         ncol=2 if ncols - legend_col >= 2 else 1, frameon=False)
    return fig


def main() -> None:
    """The paper's Claude figures, one per metric and horizon."""
    observations = vf.load_observations()
    forecasts = vf.load_source_forecasts("Claude")
    out = config.FIGURES / "Supplement"
    out.mkdir(parents=True, exist_ok=True)
    for metric in vf.METRICS:
        data = prepare_plot_data(forecasts, observations[metric], metric)
        for horizon in vf.HORIZON_ORDER:
            fig = build_figure(data, horizon, "Claude")
            path = out / f"predictions_vs_observations_{metric}_h{horizon[1:]}.png"
            with plt.rc_context(PAPER_STYLE):
                fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            print(f"Saved {path.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
