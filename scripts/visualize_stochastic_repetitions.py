"""Paper figure of the repeated Claude Counts forecasts of 2026-09-08.

The four repetitions (data/stochastic_repetitions/2026-09-08/run<n>.csv) and the
original forecast of that date (labelled run0) are treated as independent
realizations. a) and b): every run's median, 50 % and 90 % prediction intervals
per horizon against the observed interval-new count; c) and d): the standard
deviation across runs of the median and of the 50 % and 90 % interval widths.
All runs share one anchor and one set of targets, so one observation scores
every run.

Run: python scripts/visualize_stochastic_repetitions.py
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

import config
import paper_figure_style as style
import visualize_forecasts as vf


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
DATA_ROOT = config.DATA_ROOT
STOCHASTIC_ROOT = config.INPUTS / "stochastic_repetitions"   # <date>/run<n>.csv
ORIGINAL_DIR = DATA_ROOT / "Ebola-Forecast-Claude-Numbers" / "forecasts" / "numbers"
STOCHASTIC_DATE = "2026-09-08"

DEFAULT_COUNTRY = "DRC"
DEFAULT_FORECAST_TYPE = "new"

VALUE_COLS = ["median", "lo50", "hi50", "lo90", "hi90"]
DATE_COLS = ["forecast_date", "anchor_date", "horizon_date"]
REQUIRED_COLS = [
    "forecast_date", "anchor_date", "days_from_anchor", "country", "metric",
    "type", "horizon", "horizon_date", *VALUE_COLS,
]
HORIZON_ORDER = ["+1", "+2", "+3", "+4"]
RUN_RE = re.compile(r"^run(?P<n>\d+)$")
# Reuse the forecast figure palette.
SETTING_PALETTE = ["#DD5757", "#43B088", "#7953CA", "#EAB137", "#2CCED4"]
PAPER_METRICS = ["cases", "deaths"]
RUN_GROUP_WIDTH = 0.8
RUN_BOX_SHARE = 0.68
# (column, legend label, bar colour): the spread of the forecast's location and
# of its two interval widths. The bars take the cohort purples of
# sources_effects_additive, so that no colour of the blue forecast panels
# carries a second meaning here.
SPREAD_QUANTITIES = [
    ("median", "SD of median", "#54278F"),
    ("width50", "SD of 50% interval width", "#9E9AC8"),
    ("width90", "SD of 90% interval width", "#DADAEB"),
]
SPREAD_BAR_WIDTH = 0.24
# Physical sizes in inches, so the panels keep their proportions.
PAPER_TOP_MARGIN = 0.65
PAPER_FORECAST_ROW = 3.6
PAPER_SPREAD_ROW = 2.6
PAPER_ROW_GAP = 1.3
PAPER_BOTTOM_MARGIN = 1.25

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 220,
    "figure.max_open_warning": 0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 15,
    "axes.labelsize": 17,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
    "lines.linewidth": 2.2,
    "lines.markersize": 7,
})


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def run_sort_key(name: str) -> tuple[int, str]:
    match = RUN_RE.match(name)
    return (int(match.group("n")) if match else 10_000, name)


def normalize_horizon(value) -> str:
    text = str(value)
    if text.lstrip("+-").isdigit():
        return f"+{int(text)}"
    return text


def horizon_rank(value: str) -> int:
    value = normalize_horizon(value)
    if value in HORIZON_ORDER:
        return HORIZON_ORDER.index(value)
    try:
        return int(value.lstrip("+")) - 1
    except ValueError:
        return 10_000


def check_required_columns(df: pd.DataFrame, path: Path) -> None:
    missing = [col for col in REQUIRED_COLS if col not in df.columns]
    if missing:
        raise ValueError(
            f"{path.relative_to(DATA_ROOT)} is missing columns: {', '.join(missing)}"
        )


def normalize_forecast(
    path: Path,
    *,
    true_date: str,
    realization: str,
    source: str,
) -> pd.DataFrame:
    df = pd.read_csv(path)
    check_required_columns(df, path)

    df = df.copy()
    df["file_forecast_date"] = df["forecast_date"].astype(str)
    df["forecast_date"] = true_date
    for col in DATE_COLS:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    df["horizon"] = df["horizon"].map(normalize_horizon)
    df["horizon_rank"] = df["horizon"].map(horizon_rank)
    for col in [*VALUE_COLS, "days_from_anchor"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["source"] = source
    df["realization"] = realization
    return df.sort_values(["country", "metric", "type", "horizon_rank"])


def load_repetitions_for_date(date_dir: Path) -> pd.DataFrame:
    """The repeated runs' number forecasts, one CSV per run (run1.csv, ...)."""
    files = sorted(date_dir.glob("run*.csv"), key=lambda path: run_sort_key(path.stem))
    if not files:
        raise RuntimeError(f"No stochastic runs found in {date_dir}")
    return pd.concat([normalize_forecast(path, true_date=date_dir.name, realization=path.stem,
                                         source="stochastic") for path in files], ignore_index=True)


def load_original_for_date(true_date: str) -> pd.DataFrame:
    path = ORIGINAL_DIR / f"{true_date}.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing original Claude Numbers forecast: {path.relative_to(DATA_ROOT)}"
        )
    return normalize_forecast(
        path,
        true_date=true_date,
        realization="run0",
        source="original",
    )


def load_combined_for_date(date_dir: Path) -> pd.DataFrame:
    true_date = date_dir.name
    original = load_original_for_date(true_date)
    repetitions = load_repetitions_for_date(date_dir)
    return pd.concat([original, repetitions], ignore_index=True)


def filter_target(
    data: pd.DataFrame,
    *,
    country: str,
    metric: str,
    forecast_type: str,
) -> pd.DataFrame:
    filtered = data[
        data["country"].eq(country)
        & data["metric"].eq(metric)
        & data["type"].eq(forecast_type)
    ].copy()
    if filtered.empty:
        raise RuntimeError(
            f"No rows found for country={country!r}, metric={metric!r}, "
            f"type={forecast_type!r}"
        )
    return filtered.sort_values(["realization", "horizon_rank"])


# --------------------------------------------------------------------------- #
# Plot helpers
# --------------------------------------------------------------------------- #
def realization_order(data: pd.DataFrame) -> list[str]:
    return sorted(data["realization"].unique(), key=run_sort_key)


# --------------------------------------------------------------------------- #
# Paper figure
# --------------------------------------------------------------------------- #
def observed_by_horizon(data: pd.DataFrame, observations: dict[str, pd.Series]) -> pd.DataFrame:
    """Observed interval-new count per metric and horizon.

    Intervals chain as in the score figures (anchor -> +1 -> +2 ...). The runs
    must agree on anchor and targets, otherwise one observation per horizon is
    undefined. A missing endpoint leaves that interval and the next one missing.
    """
    keys = ["metric", "anchor_date", "horizon_rank", "horizon_date"]
    targets = data[keys].drop_duplicates()
    if targets.duplicated(["metric", "horizon_rank"]).any():
        raise ValueError("Runs disagree on anchor or target dates")
    rows = []
    for metric, group in targets.groupby("metric"):
        series = observations[metric]
        previous = vf.observed_exact(series, group["anchor_date"].iloc[0])
        for row in group.sort_values("horizon_rank").itertuples():
            end = vf.observed_exact(series, row.horizon_date)
            rows.append({"metric": metric, "horizon_rank": row.horizon_rank,
                         "actual_new": end - previous})
            previous = end
    return pd.DataFrame(rows)


def run_spread(data: pd.DataFrame) -> pd.DataFrame:
    """Mean and sample SD across runs of each quantile and interval width."""
    d = data.assign(width50=data["hi50"] - data["lo50"],
                    width90=data["hi90"] - data["lo90"])
    columns = [*VALUE_COLS, "width50", "width90"]
    keys = ["metric", "horizon_rank", "horizon", "horizon_date"]
    grouped = d.groupby(keys)
    spread = grouped[columns].std().add_prefix("sd_")
    means = grouped[columns].mean().add_prefix("mean_")
    runs = grouped["realization"].nunique().rename("n_runs")
    return pd.concat([runs, means, spread], axis=1).reset_index().sort_values(keys)


def _horizon_ticks(ax: plt.Axes, data: pd.DataFrame) -> None:
    lookup = data[["horizon_rank", "horizon"]].drop_duplicates().sort_values("horizon_rank")
    ax.set_xticks(lookup["horizon_rank"].astype(int).tolist())
    ax.set_xticklabels(lookup["horizon"].tolist())
    ax.set_xlim(lookup["horizon_rank"].min() - 0.55, lookup["horizon_rank"].max() + 0.55)
    ax.set_xlabel("Horizon")


def _draw_run_forecasts(ax: plt.Axes, data: pd.DataFrame, observed: pd.DataFrame) -> None:
    runs = realization_order(data)
    slot = RUN_GROUP_WIDTH / len(runs)
    offsets = slot * (np.arange(len(runs)) - (len(runs) - 1) / 2)
    for run, offset in zip(runs, offsets):
        for _, row in data[data["realization"].eq(run)].iterrows():
            style.draw_forecast_interval(ax, row["horizon_rank"] + offset,
                                         slot * RUN_BOX_SHARE, row)
    for row in observed.itertuples():
        style.draw_observed(ax, row.horizon_rank - RUN_GROUP_WIDTH / 2,
                            row.horizon_rank + RUN_GROUP_WIDTH / 2, row.actual_new)
    top = np.nanmax([data["hi90"].max(), observed["actual_new"].max()])
    ax.set_ylim(0, top * 1.06)
    style.style_value_axis(ax)


def _draw_run_spread(ax: plt.Axes, spread: pd.DataFrame, metric: str) -> None:
    offsets = SPREAD_BAR_WIDTH * (np.arange(len(SPREAD_QUANTITIES))
                                  - (len(SPREAD_QUANTITIES) - 1) / 2)
    for (column, label, color), offset in zip(SPREAD_QUANTITIES, offsets):
        ax.bar(spread["horizon_rank"] + offset, spread[f"sd_{column}"],
               width=SPREAD_BAR_WIDTH, color=color, edgecolor=style.BAR_EDGE,
               linewidth=style.BAR_EDGE_WIDTH, label=label)
    ax.set_ylim(0, spread[[f"sd_{c}" for c, *_ in SPREAD_QUANTITIES]].max().max() * 1.12)
    ax.set_ylabel(f"SD across runs ({metric})")
    style.style_value_axis(ax)


def plot_paper_figure(data: pd.DataFrame, observed: pd.DataFrame,
                      spread: pd.DataFrame, stem: Path) -> list[Path]:
    """Cases and deaths: run forecasts on top, their run-to-run SD below."""
    height = (PAPER_TOP_MARGIN + PAPER_FORECAST_ROW + PAPER_ROW_GAP
              + PAPER_SPREAD_ROW + PAPER_BOTTOM_MARGIN)
    with plt.rc_context(style.RC):
        fig = plt.figure(figsize=(style.FIGURE_WIDTH, height), facecolor="white")
        grid = fig.add_gridspec(
            2, 2, height_ratios=[PAPER_FORECAST_ROW, PAPER_SPREAD_ROW],
            left=0.06, right=0.985, top=1 - PAPER_TOP_MARGIN / height,
            bottom=PAPER_BOTTOM_MARGIN / height, wspace=0.16,
            hspace=PAPER_ROW_GAP / ((PAPER_FORECAST_ROW + PAPER_SPREAD_ROW) / 2),
        )
        forecast_axes = [fig.add_subplot(grid[0, i]) for i in range(2)]
        spread_axes = [fig.add_subplot(grid[1, i]) for i in range(2)]
        for ax, metric in zip(forecast_axes, PAPER_METRICS):
            sub = data[data["metric"].eq(metric)]
            _draw_run_forecasts(ax, sub, observed[observed["metric"].eq(metric)])
            _horizon_ticks(ax, sub)
            ax.set_ylabel(f"New {metric} in interval")
        # No panel titles: the y labels name the metric.
        for ax, metric in zip(spread_axes, PAPER_METRICS):
            _draw_run_spread(ax, spread[spread["metric"].eq(metric)], metric)
            _horizon_ticks(ax, data[data["metric"].eq(metric)])
        style.add_panel_letters(fig, [*forecast_axes, *spread_axes])

        legend_y = style.legend_top(fig, spread_axes)
        style.add_legend(fig, style.interval_legend_handles(),
                         spread_axes[0].get_position().x0, legend_y, ncol=2)
        spread_handles = [
            Patch(facecolor=color, edgecolor=style.BAR_EDGE,
                  linewidth=style.BAR_EDGE_WIDTH, label=label)
            for _, label, color in SPREAD_QUANTITIES
        ]
        style.add_legend(fig, spread_handles, spread_axes[1].get_position().x0,
                         legend_y, ncol=2)
        return style.save_png(fig, stem)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    """The paper figure for the repeated 2026-09-08 Counts forecasts."""
    combined = load_combined_for_date(STOCHASTIC_ROOT / STOCHASTIC_DATE)
    data = pd.concat([filter_target(combined, country=DEFAULT_COUNTRY, metric=metric,
                                    forecast_type=DEFAULT_FORECAST_TYPE)
                      for metric in PAPER_METRICS], ignore_index=True)
    observed = observed_by_horizon(data, vf.load_observations())
    stem = config.FIGURES / "Supplement" / f"stochastic_repetitions_DRC_new_{STOCHASTIC_DATE}"
    stem.parent.mkdir(parents=True, exist_ok=True)
    for path in plot_paper_figure(data, observed, run_spread(data), stem):
        print(f"Saved {path.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
