"""Paper figures of distinct cited source categories versus +1 interval-new WIS.

One figure per metric with a panel per data setting, for Claude forecasts.
Reads the citation features of analyze_forecast_success; no new scoring.

Run: python scripts/visualize_source_count_vs_wis.py
"""
from __future__ import annotations

import hashlib
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/source-count-wis-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

import config
from source_availability import SOURCE_GROUPS, DATA_SETTINGS, eligible_categories
from visualize_predictions_vs_observations import FIGURE_WIDTH, PAPER_STYLE
from visualize_forecasts import SETTING_PALETTE


KEYS = ["source", "metric", "forecast_file"]
METADATA = ["audit_run_id", "forecast_date", "model", "setting", "family", "mode", "task", "wis"]
FAMILIES = ["counts", "counts-report-summaries", "all-data", "do-it-all"]
FAMILY_LABELS = ["Counts", "Counts + report summaries", "All data", "Do it all"]
FAMILY_COLORS = dict(zip(FAMILIES, SETTING_PALETTE))
def prepare_plot_data(features: pd.DataFrame) -> pd.DataFrame:
    """One scored forecast/outcome row with a count of unique cited categories.

    A recorded zero is retained. Missing WIS is excluded, but missing citation
    evidence or category records raise an error rather than being read as zero.
    Repeated category records cannot inflate counts.
    """
    data = features.copy()
    mapping = {"true": True, "false": False, "1": True, "0": False,
               "1.0": True, "0.0": False}
    data["cited"] = data.cited.astype(str).str.strip().str.lower().map(mapping)
    if data.cited.isna().any():
        raise ValueError("Missing or invalid citation evidence; cannot interpret it as zero citations")
    if not data.category.isin(SOURCE_GROUPS).all():
        raise ValueError("Unknown source category; rebuild the source-citation analysis")
    category_counts = data.groupby(KEYS).category.nunique()
    if not category_counts.eq(len(SOURCE_GROUPS)).all():
        raise ValueError("Incomplete source-category records for a forecast")
    base = data[[*KEYS, *METADATA]].drop_duplicates()
    if base.duplicated(KEYS).any():
        raise ValueError("Conflicting WIS or metadata for the same forecast/outcome")
    if not base.family.isin(FAMILIES).all():
        raise ValueError("Unknown data family")
    eligibility = {(r.source, r.family, r.mode): eligible_categories(r.source, r.family, r.mode)
                   for r in base.itertuples()}
    for row in data[data.cited].itertuples():
        if row.category not in eligibility[row.source, row.family, row.mode]:
            raise ValueError(f"Ineligible cited category: {row.forecast_file}: {row.category}; rebuild source audit")
    base["eligible_categories"] = [";".join(sorted(eligibility[r.source, r.family, r.mode]))
                                   for r in base.itertuples()]
    base["n_available_categories"] = [len(eligibility[r.source, r.family, r.mode])
                                      for r in base.itertuples()]
    categories = data.groupby([*KEYS, "category"], as_index=False).cited.max()
    counts = categories.groupby(KEYS).cited.sum().rename("n_source_categories")
    cited_names = (categories[categories.cited].groupby(KEYS).category
                   .agg(lambda values: ";".join(sorted(values))).rename("cited_categories"))
    result = base.set_index(KEYS).join(counts).join(cited_names).reset_index()
    result["cited_categories"] = result.cited_categories.fillna("")
    result["n_source_categories"] = result.n_source_categories.astype(int)
    result["percent_available_cited"] = 100 * result.n_source_categories / result.n_available_categories
    result = result[result.wis.notna()].copy()
    if not (np.isfinite(result.wis) & result.wis.ge(0)).all():
        raise ValueError("WIS must be finite and nonnegative")
    return result.sort_values(["source", "metric", "n_source_categories", "forecast_file"]).reset_index(drop=True)


def summarize_by_setting(data: pd.DataFrame) -> pd.DataFrame:
    """Pool prompt scopes within each of the seven family × access settings."""
    return data.groupby(["source", "metric", "family", "mode", "n_available_categories",
                         "n_source_categories", "percent_available_cited"], as_index=False).agg(
        n_forecasts=("wis", "size"), n_dates=("forecast_date", "nunique"),
        n_settings=("setting", "nunique"), mean_wis=("wis", "mean"),
        median_wis=("wis", "median"), min_wis=("wis", "min"), max_wis=("wis", "max"))


def horizontal_jitter(filenames: pd.Series) -> np.ndarray:
    """Stable file-specific jitter, shared across outcomes and input ordering."""
    return np.array([
        (int.from_bytes(hashlib.blake2b(str(name).encode(), digest_size=8).digest(), "big")
         / (2**64 - 1) - .5) * .36 for name in filenames
    ])


def build_setting_figure(data: pd.DataFrame, summary: pd.DataFrame, metric: str,
                         *, normalized: bool = False) -> plt.Figure:
    """Seven panels, a common WIS scale, support strips and a spare legend panel."""
    sample = data[data.metric.eq(metric)]
    stats_all = summary[summary.metric.eq(metric)]
    if sample.empty or sample.source.nunique() != 1:
        raise ValueError("The figure requires one provider and a nonempty outcome")
    provider = sample.source.iloc[0]
    fig = plt.figure(figsize=(FIGURE_WIDTH, 10.4))
    grid = fig.add_gridspec(2, 4, hspace=.62, wspace=.27)
    ymax = sample.wis.max() * 1.09 or 1.
    max_n = stats_all.n_forecasts.max()
    for index, (family, mode) in enumerate(DATA_SETTINGS):
        cell = grid[index // 4, index % 4].subgridspec(2, 1, height_ratios=[4, 1], hspace=.12)
        ax = fig.add_subplot(cell[0])
        support = fig.add_subplot(cell[1], sharex=ax)
        group = sample[sample.family.eq(family) & sample['mode'].eq(mode)]
        stats = stats_all[stats_all.family.eq(family) & stats_all['mode'].eq(mode)]
        available = len(eligible_categories(provider, family, mode))
        scale = 100 / available if normalized else 1
        xmax = 100 if normalized else available
        for task, marker in [("numbers", "o"), ("all", "^")]:
            points = group[group.task.eq(task)]
            positions = np.clip(points.n_source_categories + horizontal_jitter(points.forecast_file),
                                0, available) * scale
            ax.scatter(positions,
                       points.wis, color=FAMILY_COLORS[family], marker=marker, s=75,
                       alpha=.7, edgecolors="white", linewidths=.3, zorder=2, clip_on=False)
        ax.scatter(stats.n_source_categories * scale, stats.mean_wis, marker="D", s=65,
                   facecolors="white", edgecolors="black", linewidths=1.4, zorder=3, clip_on=False)
        label = dict(zip(FAMILIES, FAMILY_LABELS))[family]
        title = "Do it all" if family == "do-it-all" else f"{label}\n{mode.title()}"
        ax.set_title(title, pad=18)
        ax.set_ylim(0, ymax)
        ax.set_xlim(0, xmax)
        ax.tick_params(axis="x", labelbottom=False)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
        if index % 4 == 0:
            ax.set_ylabel(f"{metric.title()} WIS")
            support.set_ylabel("n")
        else:
            ax.tick_params(axis="y", labelleft=False)
            support.tick_params(axis="y", labelleft=False)
        # Boundary bins end at zero/the eligible count, as does the axis.
        bar_left = np.maximum(0, stats.n_source_categories - .325) * scale
        bar_right = np.minimum(xmax, np.minimum(available, stats.n_source_categories + .325) * scale)
        support.bar(bar_left, stats.n_forecasts, width=bar_right - bar_left, align="edge",
                    color="#B3D5E8", edgecolor="0.35", linewidth=.7)
        for row in stats.itertuples():
            support.text(row.n_source_categories * scale, row.n_forecasts + max_n * .035,
                         str(row.n_forecasts), ha=("left" if row.n_source_categories == 0 else
                                                  "right" if row.n_source_categories == available else "center"),
                         va="bottom", fontsize=11)
        support.set_ylim(0, max_n * 1.35)
        support.yaxis.set_major_locator(MaxNLocator(nbins=2, integer=True))
        if normalized:
            support.set_xticks([0, 25, 50, 75, 100])
            support.set_xlabel("Eligible categories cited (%)")
        else:
            step = 1 if available <= 5 else 3
            ticks = list(range(0, available, step))
            if step > 1 and available - ticks[-1] == 1:
                ticks.pop()
            support.set_xticks([*ticks, available])
            support.set_xlabel("Source categories cited")
        support.get_xticklabels()[-1].set_fontweight("bold")
        support.grid(axis="y", alpha=.18)
        support.set_axisbelow(True)
        if group.empty:
            ax.text(.5, .5, "No scored forecasts", ha="center", transform=ax.transAxes)
    legend_ax = fig.add_subplot(grid[1, 3])
    legend_ax.axis("off")
    handles = [Line2D([], [], marker=marker, linestyle="none", color="0.35", markersize=12, label=label)
               for marker, label in [("o", "Isolated task"), ("^", "All tasks")]]
    handles += [Line2D([], [], marker="D", color="black", markerfacecolor="white",
                       linestyle="none", markersize=8, label="Mean WIS")]
    handles += [plt.Rectangle((0, 0), 1, 1, facecolor="#B3D5E8", edgecolor="0.35", label="Forecasts (n)")]
    legend_ax.legend(handles=handles, loc="center left", frameon=False, fontsize=14)
    fig.subplots_adjust(left=.065, right=.985, bottom=.08, top=.92)
    return fig


def main() -> None:
    """The paper's per-setting figures (cases, deaths) for Claude forecasts."""
    plt.rcParams.update(PAPER_STYLE)
    features = pd.read_csv(config.RESULTS / "forecast_success" / "source_citation_features.csv")
    sample = prepare_plot_data(features[features.source.eq("Claude")])
    if sample.empty:
        raise ValueError("No scored Claude forecasts with citation evidence")
    setting_summary = summarize_by_setting(sample)
    for metric in ["cases", "deaths"]:
        figure = build_setting_figure(sample, setting_summary, metric, normalized=False)
        path = config.FIGURES / "Supplement" / f"source_category_count_vs_wis_by_data_setting_{metric}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, bbox_inches="tight", facecolor="white")
        plt.close(figure)
        print(f"Saved {path.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
