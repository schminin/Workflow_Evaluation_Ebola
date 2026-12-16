"""Plot Claude source-use and forecast-method results in separate paper figures.

The figure reads the saved source audit, summary citations, source-citation
and method analysis tables.  It does not rerun extraction, scoring or method
labelling. It saves additive and Gamma/log-link multiplicative figures for
separate present/absent source and method analyses, controlling date, model and
exact setting. Identification requires citation/label
variation remaining after these controls; all eligible settings enter the fit.

Run: python scripts/visualize_claude_sources_methods.py
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/claude-sources-methods-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import offset_copy
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np
import pandas as pd

import analyze_forecast_methods as methods
import config
import analyze_forecast_success as success
import visualize_forecasts as forecasts
import multiplicative_effects
from citation_categories import cited_category_evidence, read_local_references
from source_availability import LOCAL_LABELS
from visualize_predictions_vs_observations import PAPER_STYLE


SOURCE_AUDIT = config.RESULTS / "source_audit"
SUCCESS_DIR = success.OUT
METHOD_DIR = methods.OUT  # analyze_forecast_methods.py output for the Claude annotations

# Colours are hard-coded so that they cannot drift with the palettes of
# visualize_forecasts.  The descriptive bars use one quiet hue family per row:
# purples (ColorBrewer Purples) for the source cohorts and, for the method
# metrics, a pale tint and the exact blue of score_wis_by_data_setting.  The
# effects carry the result: positive effects take that figure's exact green,
# negative effects a dark red, a range crossing zero black and an effect with
# too little support light gray.  Within a row every hue has one meaning, and
# every directly compared pair keeps a CVD-simulated OKLab Delta E of at least
# 8 (positive vs negative 12.8, cohort purples >= 18.9).  Bars wear the WIS
# observation-bar outline.
SUMMARY = "#DADAEB"
FORECAST = "#9E9AC8"
DO_IT_ALL = "#54278F"
CASES = "#B3D5E8"
DEATHS = "#0072B2"
POSITIVE = "#009E73"
NEGATIVE = "#B2182B"
UNCERTAIN = "#000000"
LOW_SUPPORT = "#B3B3B3"
LOW_SUPPORT_TEXT = "#8C8C8C"
TEXT = "black"
SECONDARY_TEXT = "0.35"
REFERENCE = "0.45"
BAR_EDGE = "0.35"
BAR_EDGE_WIDTH = 0.8
UNCERTAIN_LEGEND_LABEL = "Leave-one-date-out range crosses 0"
METRIC_COLORS = {"cases": CASES, "deaths": DEATHS}
METRIC_LEGEND_LABELS = {"cases": "Cases forecasts", "deaths": "Deaths forecasts"}

# Support describes settings whose citation/label status changes across dates.
# All eligible settings enter the regression, including constant-status settings
# that contribute to date adjustment. An association with
# fewer than MIN_EFFECT_SUPPORT scored forecasts on either side there, or with
# fewer than MIN_SWITCHING_SETTINGS such settings, is grayed out whatever its
# direction and never makes a row label bold.  Its leave-one-date-out range
# cannot reveal that dependence: deleting the date that holds the few forecasts
# leaves the estimate undefined, so that date never enters the range.
MIN_EFFECT_SUPPORT = 5
MIN_SWITCHING_SETTINGS = 2
SUPPORT_COLUMNS = ("n_with_switching", "n_without_switching")

# Method bars are 0.3 rows thick with centres 0.32 rows apart.  The source rows
# are taller, so their bars are rescaled to the same physical thickness.
METHOD_BAR_HEIGHT = 0.3
METHOD_BAR_STEP = 0.32

# score_wis_by_data_setting is saved 19.15 in wide (4213 px at 220 dpi, tight
# bounding box).  This width saves to about the same, so both figures print
# their identical font sizes at the same scale when set to one text width.
FIGURE_WIDTH = 19.93
# The height follows from fixed physical sizes: points per label row (the
# source rows hold three bars, so they keep a little more room between groups)
# with fixed margins for panel titles, x axes and legends.
METHOD_ROW_PITCH = 23.0
SOURCE_ROW_PITCH = 26.5
TOP_MARGIN_INCHES = 0.65
BOTTOM_MARGIN_INCHES = 1.85
LEGEND_GAP = 0.008
# Block brackets: gap to the widest row label, cap length and gap to the
# vertical block name, in points.
BRACKET_PAD = 8
BRACKET_CAP = 6
GROUP_LABEL_PAD = 5

# Both effect rows come from changes within a setting, adjusted for date; the
# caption states the design, so the axis labels stay on one line.
SOURCE_EFFECT_LABEL = "Adjusted WIS difference"
METHOD_EFFECT_LABEL = "Adjusted WIS difference"
RATIO_EFFECT_LABEL = "Adjusted WIS ratio"
WIS_OUTCOMES = ["wis_improvement", "wis_ratio"]

# Match the typography used by the main WIS, relative-MAE, and calibration
# figures.  Support annotations use the same 11 pt secondary-text size as the
# observation-summary legend in those figures.
BASE_FONT_SIZE = 15
TITLE_FONT_SIZE = 16
AXIS_LABEL_FONT_SIZE = 17
TICK_FONT_SIZE = 14
LEGEND_FONT_SIZE = 14
SECONDARY_FONT_SIZE = 11
EFFECT_RANGE_LINE_WIDTH = 4.0
ZERO_REFERENCE_LINE_WIDTH = 1.6
PANEL_TITLE_PAD = 20
PANEL_LETTER_FONT_SIZE = 18

WEB_SEARCH_TASKS = {"news", "social", "flexible"}
WEB_SEARCH_COHORT = "Web-facing summary agents"
SOURCE_COHORTS = [WEB_SEARCH_COHORT, "Forecast settings", "Do it all"]
SOURCE_COHORT_COLORS = {
    WEB_SEARCH_COHORT: SUMMARY,
    "Forecast settings": FORECAST,
    "Do it all": DO_IT_ALL,
}
SOURCE_COHORT_LEGEND_LABELS = {
    WEB_SEARCH_COHORT: "Web-facing summary agents (cited in summary)",
    "Forecast settings": "Forecast settings (cited in explanation/code)",
    "Do it all": "Do it all (cited in explanation/code)",
}

METHOD_DIMENSION_LABELS = {
    "central_method": "Central\nmethod",
    "parameter_selection": "Parameter\nselection",
    "uncertainty_methods": "Uncertainty",
    "computation": "Computation",
    "flags": "Flags",
    "spatial_information": "Spatial",
}

LOCAL_SOURCE_CATEGORIES = LOCAL_LABELS
SOURCE_LABELS = {
    "Prepared summaries": "Summaries",
    "Previous forecasts": "Prior forecasts",
    "Local numerical data": "Local case/death data",
    "Metadata / inventories": "Metadata",
    "Public-health agencies excluding WHO": "Non-WHO health agencies",
    "Peer-reviewed publications (presumed)": "Peer-reviewed papers\n(presumed)",
    "Other research sources": "Other research",
    "External forecasts / model results": "External model outputs",
    "Web data repositories": "Web data",
    "Repository code / documentation": "Code / docs",
    "Methods / teaching material": "Methods / teaching",
}
# Do-it-all can consult its own prior history, but receives no prepared outbreak
# inputs. Summary entries cite web URLs only, never local files.
SOURCE_NOT_APPLICABLE = {(cohort, category)
                        for cohort in ("Do it all", WEB_SEARCH_COHORT)
                        for category in LOCAL_SOURCE_CATEGORIES
                        if cohort == WEB_SEARCH_COHORT or category != "Previous forecasts"}

METHOD_LABELS = {
    "count_extrapolation": "Count extrapolation",
    "ratio_extrapolation": "Ratio extrapolation",
    "statistical_model": "Statistical model",
    "mechanistic_model": "Mechanistic model",
    "external_model": "External model",
    "judgement": "Judgement",
    "mixed": "Mixed",
    "none": "None",
    "unclear": "Unclear",
    "judgemental": "Judgemental",
    "data_derived": "Data derived",
    "literature_value": "Literature value",
    "distributional": "Distributional",
    "simulation": "Simulation",
    "scenario": "Scenario",
    "error_calibrated": "Error calibrated",
    "code": "Code",
    "hand_in_text": "Hand in text",
    "stated_without_derivation": "Stated without derivation",
    "reporting_adjustment": "Reporting adjustment",
    "cfr_based_deaths": "CFR-based deaths",
    "context_adjustment": "Context adjustment",
    "previous_forecast_scoring": "Previous-forecast scoring",
    "external_model_reference": "External-model reference",
    "spatial_model": "Spatial model",
    "spatial_adjustment": "Spatial adjustment",
    "spatial_prediction": "Spatial prediction",
    "spatial_context": "Spatial context",
}


def _as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.casefold().eq("true")


def _pretty(value: str) -> str:
    return METHOD_LABELS.get(value, value.replace("_", " ").capitalize())


def source_evidence_prevalence(
    runs: pd.DataFrame,
    run_sources: pd.DataFrame,
    sources: pd.DataFrame,
    summary_citations: pd.DataFrame,
    summary_runs: pd.DataFrame,
    local_references: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Share of runs citing each source category, by cohort.

    Summary agents cite in the entries their run added to the summary files;
    forecast agents cite in their saved explanation or generated Python.
    """
    eligible = runs[runs["source"].eq("Claude")]
    forecast_runs = eligible[
        eligible["reasoning_files"].ne("")
        & eligible["stage"].eq("forecast")
        & eligible["task"].isin(["numbers", "all"])
    ]
    forecast_cited = cited_category_evidence(run_sources, sources, local_references)
    summary_ids = summary_runs.loc[summary_runs["task"].isin(WEB_SEARCH_TASKS), "audit_run_id"]
    cohorts = {
        WEB_SEARCH_COHORT: (set(summary_ids), summary_citations, "cited_in_summary"),
        "Forecast settings": (
            set(forecast_runs.loc[forecast_runs["setting"].ne("do-it-all"), "audit_run_id"]),
            forecast_cited,
            "cited",
        ),
        "Do it all": (
            set(forecast_runs.loc[forecast_runs["setting"].eq("do-it-all"), "audit_run_id"]),
            forecast_cited,
            "cited",
        ),
    }

    records: list[dict] = []
    for cohort in SOURCE_COHORTS:
        ids, cited, evidence = cohorts[cohort]
        if not ids:
            raise ValueError(f"No eligible Claude runs for source group {cohort!r}")
        cohort_sources = cited[cited["audit_run_id"].isin(ids)]
        for category, raw_categories in success.SOURCE_GROUPS.items():
            applicable = (cohort, category) not in SOURCE_NOT_APPLICABLE
            n = cohort_sources.loc[
                cohort_sources["source_category"].isin(raw_categories), "audit_run_id"
            ].nunique()
            records.append(
                {
                    "cohort": cohort,
                    "evidence": evidence,
                    "category": category,
                    "applicable": applicable,
                    "n_citing": int(n) if applicable else pd.NA,
                    "n_runs": len(ids),
                    "percent": 100 * n / len(ids) if applicable else np.nan,
                }
            )
    return pd.DataFrame(records)


def method_prevalence_by_metric(features: pd.DataFrame) -> pd.DataFrame:
    """Pool every setting and mode, including do-it-all; separate the metrics."""
    data = features[
        features["source"].eq("Claude")
        & features["dimension_key"].isin(methods.EFFECT_DIMENSIONS)
    ]
    rows = []
    keys = ["metric", "dimension_key", "dimension", "level", "feature"]
    for key, group in data.groupby(keys, sort=False):
        rows.append(
            dict(
                zip(keys, key),
                n_present=int(group["present"].sum()),
                n_forecasts=len(group),
                percent=100 * group["present"].mean(),
            )
        )
    return pd.DataFrame(rows)


def source_effect_color(effect: float, low: float, high: float,
                        multiplicative: bool = False) -> str:
    """Black is reserved for sensitivity ranges that span the null value."""
    reference = 1 if multiplicative else 0
    if pd.notna(low) and pd.notna(high) and low <= reference <= high:
        return UNCERTAIN
    better = effect < 1 if multiplicative else effect >= 0
    return POSITIVE if better else NEGATIVE


def switching_support(
    features: pd.DataFrame, evidence: str, keys: list[str]
) -> pd.DataFrame:
    """Support of each within-setting estimate, inside its switching settings.

    Uses the estimator's sample (scored forecasts) and counts, per metric and
    key, the settings whose ``evidence`` changes across dates and the forecasts
    with and without it in those settings.
    """
    scored = features[features["wis"].notna()]
    rows = []
    for key, group in scored.groupby(["metric", *keys], sort=False):
        switching = group.groupby("setting")[evidence].transform("nunique").eq(2)
        inside = group.loc[switching, evidence].astype(bool)
        rows.append(dict(
            zip(["metric", *keys], key),
            n_switching_settings=int(group.loc[switching, "setting"].nunique()),
            n_with_switching=int(inside.sum()),
            n_without_switching=int((~inside).sum()),
        ))
    return pd.DataFrame(rows)


def attach_support(
    effects: pd.DataFrame, support: pd.DataFrame, keys: list[str]
) -> pd.DataFrame:
    """Add switching support to the plotted (Claude, WIS) effects.

    The support is derived from the scored WIS sample, so other providers and
    outcomes are dropped; the switching-setting count must match the
    estimator's own.
    """
    effects = effects[
        effects["source"].eq("Claude") & effects["outcome"].isin(WIS_OUTCOMES)
    ]
    merged = effects.merge(
        support, on=["metric", *keys], how="left", suffixes=("", "_support"),
        validate="many_to_one",
    )
    known = merged["n_switching_settings_support"].notna()
    mismatch = known & merged["n_switching_settings"].ne(
        merged["n_switching_settings_support"]
    )
    if mismatch.any():
        raise ValueError("Switching-setting counts disagree with the effect table")
    return merged.drop(columns="n_switching_settings_support")


def low_support(row: pd.Series) -> bool:
    """Whether a within-setting estimate rests on too little variation."""
    yes, no = SUPPORT_COLUMNS
    incomplete = row.get("n_loo_unavailable", 0) > 0
    if pd.isna(row.get(yes)) or pd.isna(row.get(no)):
        return incomplete
    return (
        incomplete or min(row[yes], row[no]) < MIN_EFFECT_SUPPORT
        or row.get("n_switching_settings", MIN_SWITCHING_SETTINGS) < MIN_SWITCHING_SETTINGS
    )


def _support_piece(row: pd.Series | None) -> str:
    """``"<s>s · with/without"``; only the setting count when not estimable."""
    if row is None:
        return "0s"
    settings = f"{int(row['n_switching_settings'])}s"
    if pd.isna(row["effect"]) or pd.isna(row.get(SUPPORT_COLUMNS[0])):
        return f"{settings} · n.e." if "fit_status" in row else settings
    yes, no = SUPPORT_COLUMNS
    return f"{settings} · {int(row[yes])}/{int(row[no])}"


def _draw_effect(ax: plt.Axes, row: pd.Series, y: float, size: float) -> None:
    """Draw one point estimate and its leave-one-date-out range.

    Supported effects get an open circle in their direction colour; effects
    with too little support get a filled light-gray dot.
    """
    sparse = low_support(row)
    color = (LOW_SUPPORT if sparse
             else source_effect_color(row["effect"], row["loo_low"], row["loo_high"],
                                      row.get("outcome") == "wis_ratio"))
    if pd.notna(row["loo_low"]) and pd.notna(row["loo_high"]):
        ax.plot(
            [row["loo_low"], row["loo_high"]],
            [y, y],
            color=color,
            lw=EFFECT_RANGE_LINE_WIDTH,
            solid_capstyle="round",
        )
    ax.scatter(
        row["effect"],
        y,
        s=size,
        facecolor=color if sparse else "white",
        edgecolor="white" if sparse else color,
        linewidth=0.5 if sparse else 1.6,
        zorder=3,
    )


def _effect_rank(
    effects: pd.DataFrame, keys: list[str], values: tuple
) -> tuple[int, float]:
    """Sort key: largest signed mean supported effect over cases and deaths.

    Positive effects indicate lower WIS, so beneficial associations precede
    harmful ones. Low-support estimates are left out of the mean; rows with
    only low-support estimates follow, then rows without any.
    """
    cell = effects[
        effects["source"].eq("Claude") & effects["outcome"].isin(WIS_OUTCOMES)
    ]
    for column, value in zip(keys, values):
        cell = cell[cell[column].eq(value)]
    estimated = cell[cell["effect"].notna()]
    benefit = lambda r: -np.log(r["effect"]) if r.get("outcome") == "wis_ratio" else r["effect"]
    supported = [benefit(r) for _, r in estimated.iterrows() if not low_support(r)]
    if supported:
        return 0, -float(np.mean(supported))
    if not estimated.empty:
        return 1, -float(np.mean([benefit(r) for _, r in estimated.iterrows()]))
    return 2, 0.0


def _method_order(
    prevalence: pd.DataFrame, effects: pd.DataFrame
) -> list[tuple[str, str]]:
    """Observed labels per dimension, largest signed mean effect first."""
    present = prevalence[prevalence["n_present"].gt(0)]
    observed = set(map(tuple, present[["dimension_key", "level"]].drop_duplicates().to_numpy()))
    order = []
    for field, _, allowed, _ in methods.DIMENSIONS:
        if field not in methods.EFFECT_DIMENSIONS:
            continue
        levels = [level for level in allowed if (field, level) in observed]
        levels.sort(key=lambda level: (
            *_effect_rank(effects, ["dimension_key", "level"], (field, level)),
            _pretty(level),
        ))
        order.extend((field, level) for level in levels)
    return order


def _source_order(effects: pd.DataFrame) -> list[str]:
    """Categories within local/web blocks, largest signed mean effect first."""
    rank = lambda category: (*_effect_rank(effects, ["category"], (category,)), category)
    local = sorted(LOCAL_SOURCE_CATEGORIES, key=rank)
    web = sorted(set(success.SOURCE_GROUPS) - LOCAL_SOURCE_CATEGORIES, key=rank)
    return local + web


def _effect_direction(row: pd.Series | None) -> str:
    if row is None or pd.isna(row.get("effect")):
        return "missing"
    if low_support(row):
        return "sparse"
    low, high = row.get("loo_low"), row.get("loo_high")
    multiplicative = row.get("outcome") == "wis_ratio"
    reference = 1 if multiplicative else 0
    if pd.notna(low) and pd.notna(high) and low <= reference <= high:
        return "uncertain"
    if pd.isna(low) or pd.isna(high):
        return "unassessed"
    if low > reference:
        return "negative" if multiplicative else "positive"
    if high < reference:
        return "positive" if multiplicative else "negative"
    return "unassessed"


def _cross_outcome_statuses(
    effects: pd.DataFrame,
    keys: list[str] | list[tuple[str, str]],
    key_columns: list[str],
) -> list[str]:
    """Classify rows by agreement of the robust cases/deaths directions."""
    data = effects[
        effects["source"].eq("Claude") & effects["outcome"].isin(WIS_OUTCOMES)
    ]
    statuses = []
    for key in keys:
        values = key if isinstance(key, tuple) else (key,)
        cell = data.copy()
        for column, value in zip(key_columns, values):
            cell = cell[cell[column].eq(value)]
        directions = []
        for metric in ["cases", "deaths"]:
            row = cell[cell["metric"].eq(metric)]
            directions.append(_effect_direction(None if row.empty else row.iloc[0]))
        if directions[0] == directions[1] and directions[0] in {
            "positive", "negative", "uncertain"
        }:
            statuses.append(directions[0])
        elif set(directions) <= {"sparse", "missing"}:
            # No adequately supported estimate: low support or not estimable
            # (e.g. no switching setting) in both metrics.
            statuses.append("sparse")
        else:
            statuses.append("mixed")
    return statuses


def _group_spans(group_keys: list[str]) -> list[tuple[str, int, int]]:
    """Return contiguous ``(group, first row, row after last)`` spans."""
    spans = []
    start = 0
    while start < len(group_keys):
        group = group_keys[start]
        end = start + 1
        while end < len(group_keys) and group_keys[end] == group:
            end += 1
        spans.append((group, start, end))
        start = end
    return spans


def _label_clearance(ax: plt.Axes) -> float:
    """Axes-fraction x of the left edge of the widest y tick label."""
    renderer = ax.figure.canvas.get_renderer()
    left = min(
        label.get_window_extent(renderer).x0
        for label in ax.get_yticklabels() if label.get_text()
    )
    return ax.transAxes.inverted().transform((left, 0))[0]


def _draw_groups(
    axes: list[plt.Axes], group_keys: list[str], group_labels: dict[str, str]
) -> None:
    """Separate row blocks and put one vertical bracketed group name beside them.

    The bracket sits a fixed distance left of the widest (styled) row label, so
    call this after the row labels are final.
    """
    axes[0].figure.canvas.draw()
    point = axes[0].figure.dpi / 72 / axes[0].get_window_extent().width
    bracket_x = _label_clearance(axes[0]) - BRACKET_PAD * point
    text_x = bracket_x - GROUP_LABEL_PAD * point
    spans = _group_spans(group_keys)
    for index, (group, start, end) in enumerate(spans):
        if index % 2:
            for ax in axes:
                ax.axhspan(start - 0.5, end - 0.5, color="#F3F5F7", zorder=0)
        for boundary in [start - 0.5, end - 0.5]:
            for ax in axes:
                ax.axhline(boundary, color="#222222", lw=0.7, zorder=1)
        cap_x = bracket_x + BRACKET_CAP * point
        axes[0].plot(
            [bracket_x, bracket_x],
            [start - 0.35, end - 0.65],
            transform=axes[0].get_yaxis_transform(),
            color="#222222",
            lw=0.75,
            clip_on=False,
        )
        for y in [start - 0.35, end - 0.65]:
            axes[0].plot(
                [bracket_x, cap_x],
                [y, y],
                transform=axes[0].get_yaxis_transform(),
                color="#222222",
                lw=0.75,
                clip_on=False,
            )
        axes[0].text(
            text_x,
            (start + end - 1) / 2,
            group_labels[group],
            transform=axes[0].get_yaxis_transform(),
            rotation=90,
            ha="right",
            va="center",
            fontsize=TICK_FONT_SIZE,
            fontweight="bold",
            color=TEXT,
            clip_on=False,
        )


def _style_row_labels(ax: plt.Axes, statuses: list[str]) -> None:
    colors = {
        "positive": POSITIVE,
        "negative": NEGATIVE,
        "uncertain": TEXT,
        "sparse": LOW_SUPPORT_TEXT,
        "mixed": TEXT,
    }
    for label, status in zip(ax.get_yticklabels(), statuses):
        label.set_color(colors[status])
        label.set_fontweight("bold" if status in {"positive", "negative"} else "normal")


def _add_panel_letters(fig: plt.Figure, rows: list[list[plt.Axes]]) -> None:
    """Bold a), b), ... aligned to each axes' y-axis, column by column."""
    letters = "abcdefghijklmnopqrstuvwxyz"
    for row_index, axes in enumerate(rows):
        for index, ax in enumerate(axes):
            transform = offset_copy(
                ax.transAxes,
                fig=fig, y=PANEL_TITLE_PAD, units="points",
            )
            fig.text(
                0, 1, f"{letters[index * len(rows) + row_index]})", transform=transform, ha="left",
                va="baseline", fontsize=PANEL_LETTER_FONT_SIZE, fontweight="bold",
            )


def _format_row_axes(
    axes: list[plt.Axes], labels: list[str], count: int, show_left_labels: bool = True
) -> None:
    for index, ax in enumerate(axes):
        ax.set_ylim(count - 0.5, -0.5)
        ax.set_yticks(range(count))
        ax.set_yticklabels(labels if index == 0 and show_left_labels else [])
        ax.tick_params(axis="y", length=0)
        # The WIS figure's grid and spines: faint grid, left and bottom spines.
        ax.grid(axis="x", alpha=0.18)
        ax.set_axisbelow(True)


def _format_support_axis(ax: plt.Axes, count: int) -> None:
    """Align a text-only support panel with its neighbouring row panels."""
    ax.set_xlim(0, 1)
    ax.set_ylim(count - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _source_effect_support(
    effects: pd.DataFrame, categories: list[str]
) -> list[str]:
    """One support label per category; cases and deaths split only if they differ."""
    data = effects[
        effects["source"].eq("Claude") & effects["outcome"].isin(WIS_OUTCOMES)
    ].set_index(["metric", "category"])
    labels = []
    for category in categories:
        pieces = {
            metric: _support_piece(
                data.loc[(metric, category)] if (metric, category) in data.index else None
            )
            for metric in ["cases", "deaths"]
        }
        labels.append(
            pieces["cases"] if pieces["cases"] == pieces["deaths"]
            else f"C {pieces['cases']}   D {pieces['deaths']}"
        )
    return labels


def _draw_source_evidence(
    ax: plt.Axes,
    access: pd.DataFrame,
    categories: list[str],
    height: float = METHOD_BAR_HEIGHT,
) -> None:
    """Grouped bars; ``height`` is in row units, centres spaced as in methods."""
    y = np.arange(len(categories), dtype=float)
    step = height * METHOD_BAR_STEP / METHOD_BAR_HEIGHT
    offsets = step * (np.arange(len(SOURCE_COHORTS)) - (len(SOURCE_COHORTS) - 1) / 2)
    for cohort, offset in zip(SOURCE_COHORTS, offsets):
        data = access[access["cohort"].eq(cohort)].set_index("category").reindex(categories)
        applicable = data["applicable"].fillna(True).astype(bool).to_numpy()
        values = data["percent"].fillna(0).to_numpy(dtype=float)
        # A zero-length bar would still draw its outline at 0%.
        shown = applicable & (values > 0)
        ax.barh(
            y[shown] + offset,
            values[shown],
            height=height,
            color=SOURCE_COHORT_COLORS[cohort],
            edgecolor=BAR_EDGE,
            linewidth=BAR_EDGE_WIDTH,
            label=cohort,
        )
        for row_y in y[~applicable] + offset:
            ax.barh(
                row_y,
                2.2,
                height=height,
                facecolor="white",
                edgecolor=BAR_EDGE,
                hatch="////",
                linewidth=BAR_EDGE_WIDTH,
            )
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Runs citing source category (%)")
    ax.set_title(
        "Cited sources", fontweight="bold", pad=PANEL_TITLE_PAD
    )


def _draw_source_support(
    ax: plt.Axes, effects: pd.DataFrame, categories: list[str]
) -> None:
    y = np.arange(len(categories), dtype=float)
    for row_y, label in zip(y, _source_effect_support(effects, categories)):
        ax.text(
            0.98,
            row_y,
            label,
            ha="right",
            va="center",
            fontsize=SECONDARY_FONT_SIZE,
            color=SECONDARY_TEXT,
        )
    ax.text(
        0.5,
        1.002,
        "switching settings · cited/not cited",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=SECONDARY_FONT_SIZE,
        color=SECONDARY_TEXT,
    )
    ax.set_title(
        "Support", loc="center", fontweight="bold", pad=PANEL_TITLE_PAD
    )


def _draw_source_effects(
    ax: plt.Axes, effects: pd.DataFrame, metric: str, categories: list[str],
    multiplicative: bool = False,
) -> None:
    data = effects[
        effects["source"].eq("Claude")
        & effects["metric"].eq(metric)
        & effects["outcome"].isin(WIS_OUTCOMES)
    ].set_index("category")
    for y, category in enumerate(categories):
        if category not in data.index:
            continue
        row = data.loc[category]
        if pd.isna(row["effect"]):
            continue
        _draw_effect(ax, row, y, size=42)
    ax.axvline(
        1 if multiplicative else 0, color=REFERENCE, ls="--", lw=ZERO_REFERENCE_LINE_WIDTH, zorder=1
    )
    ax.set_xlabel(RATIO_EFFECT_LABEL if multiplicative else SOURCE_EFFECT_LABEL)
    ax.set_title(
        f"Citations · {metric.title()}",
        fontweight="bold",
        pad=PANEL_TITLE_PAD,
    )


def _method_effect_support(
    effects: pd.DataFrame, order: list[tuple[str, str]]
) -> tuple[list[str], str]:
    data = effects[
        effects["source"].eq("Claude") & effects["outcome"].isin(WIS_OUTCOMES)
    ].set_index(["metric", "dimension_key", "level"])
    labels = []
    for field, level in order:
        pieces = []
        for metric, short in [("cases", "C"), ("deaths", "D")]:
            key = (metric, field, level)
            pieces.append(f"{short} {_support_piece(data.loc[key] if key in data.index else None)}")
        labels.append("   ".join(pieces))
    header = "Support\nswitching settings · present/absent"
    return labels, header


def _draw_method_prevalence(
    ax: plt.Axes,
    prevalence: pd.DataFrame,
    order: list[tuple[str, str]],
) -> None:
    y = np.arange(len(order), dtype=float)
    for metric, offset in [("cases", -METHOD_BAR_STEP / 2), ("deaths", METHOD_BAR_STEP / 2)]:
        data = prevalence[prevalence["metric"].eq(metric)].set_index(
            ["dimension_key", "level"]
        )
        values = np.array(
            [float(data.loc[key, "percent"]) if key in data.index else 0 for key in order]
        )
        shown = values > 0
        ax.barh(
            y[shown] + offset,
            values[shown],
            height=METHOD_BAR_HEIGHT,
            color=METRIC_COLORS[metric],
            edgecolor=BAR_EDGE,
            linewidth=BAR_EDGE_WIDTH,
        )
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Forecasts with label (%)")
    ax.set_title(
        "Forecast-method labels", fontweight="bold", pad=PANEL_TITLE_PAD
    )


def _draw_method_support(
    ax: plt.Axes, effects: pd.DataFrame, order: list[tuple[str, str]]
) -> None:
    y = np.arange(len(order), dtype=float)
    support, _ = _method_effect_support(effects, order)
    for row_y, label in zip(y, support):
        ax.text(
            0.98,
            row_y,
            label,
            ha="right",
            va="center",
            fontsize=SECONDARY_FONT_SIZE,
            color=SECONDARY_TEXT,
        )
    ax.text(
        0.5,
        1.002,
        "switching settings · present/absent",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=SECONDARY_FONT_SIZE,
        color=SECONDARY_TEXT,
    )
    ax.set_title(
        "Support", loc="center", fontweight="bold", pad=PANEL_TITLE_PAD
    )


def _draw_method_effects(
    ax: plt.Axes, effects: pd.DataFrame, metric: str, order: list[tuple[str, str]],
    multiplicative: bool = False,
) -> None:
    data = effects[
        effects["source"].eq("Claude")
        & effects["metric"].eq(metric)
        & effects["outcome"].isin(WIS_OUTCOMES)
        & effects["effect"].notna()
    ].set_index(["dimension_key", "level"])
    for y, key in enumerate(order):
        if key not in data.index:
            continue
        _draw_effect(ax, data.loc[key], y, size=38)
    ax.axvline(
        1 if multiplicative else 0, color=REFERENCE, ls="--", lw=ZERO_REFERENCE_LINE_WIDTH, zorder=1
    )
    ax.set_xlabel(RATIO_EFFECT_LABEL if multiplicative else METHOD_EFFECT_LABEL)
    ax.set_title(
        f"Methods · {metric.title()}",
        fontweight="bold",
        pad=PANEL_TITLE_PAD,
    )


@plt.rc_context(PAPER_STYLE)
def build_figure(
    access: pd.DataFrame,
    citation_effects: pd.DataFrame,
    prevalence: pd.DataFrame,
    method_effects: pd.DataFrame,
    *,
    group: str,
    multiplicative: bool = False,
    source_categories: list[str] | None = None,
    method_order: list[tuple[str, str]] | None = None,
) -> plt.Figure:
    if source_categories is None:
        source_categories = _source_order(citation_effects)
    if method_order is None:
        method_order = _method_order(prevalence, method_effects)
    method_labels = [_pretty(level) for field, level in method_order]
    source_labels = [SOURCE_LABELS.get(category, category) for category in source_categories]
    source_group_keys = [
        "local" if category in LOCAL_SOURCE_CATEGORIES else "web"
        for category in source_categories
    ]
    method_group_keys = [field for field, _ in method_order]
    source_statuses = _cross_outcome_statuses(
        citation_effects, source_categories, ["category"]
    )
    method_statuses = _cross_outcome_statuses(
        method_effects, method_order, ["dimension_key", "level"]
    )

    if group not in {"sources", "methods"}:
        raise ValueError("group must be sources or methods")
    row_height = (len(source_categories) * SOURCE_ROW_PITCH if group == "sources"
                  else len(method_order) * METHOD_ROW_PITCH) / 72
    height = row_height + TOP_MARGIN_INCHES + BOTTOM_MARGIN_INCHES
    fig = plt.figure(figsize=(FIGURE_WIDTH, height), facecolor="white")
    grid = fig.add_gridspec(
        1, 4, width_ratios=[1.05, 0.55, 1, 1],
        left=0.21, right=0.985,
        top=1 - TOP_MARGIN_INCHES / height,
        bottom=BOTTOM_MARGIN_INCHES / height,
        wspace=0.065,
    )
    axes = [fig.add_subplot(grid[0, i]) for i in range(4)]
    if group == "sources":
        source_bar = min(METHOD_BAR_HEIGHT * METHOD_ROW_PITCH / SOURCE_ROW_PITCH, 0.3)
        _draw_source_evidence(axes[0], access, source_categories, height=source_bar)
        _draw_source_support(axes[1], citation_effects, source_categories)
        _draw_source_effects(axes[2], citation_effects, "cases", source_categories, multiplicative)
        _draw_source_effects(axes[3], citation_effects, "deaths", source_categories, multiplicative)
        _format_row_axes([axes[0], axes[2], axes[3]], source_labels, len(source_categories))
        _format_support_axis(axes[1], len(source_categories))
        _style_row_labels(axes[0], source_statuses)
        _draw_groups(axes, source_group_keys, {"local": "Local sources", "web": "Web sources"})
    else:
        _draw_method_prevalence(axes[0], prevalence, method_order)
        _draw_method_support(axes[1], method_effects, method_order)
        _draw_method_effects(axes[2], method_effects, "cases", method_order, multiplicative)
        _draw_method_effects(axes[3], method_effects, "deaths", method_order, multiplicative)
        _format_row_axes([axes[0], axes[2], axes[3]], method_labels, len(method_order))
        _format_support_axis(axes[1], len(method_order))
        _style_row_labels(axes[0], method_statuses)
        _draw_groups(axes, method_group_keys, METHOD_DIMENSION_LABELS)
    _add_panel_letters(fig, [axes])
    if multiplicative:
        # A common log axis makes reciprocal ratios equally distant from one
        # and allows direct comparisons across both outcomes and the separate source/method figures.
        effect_axes = axes[2:]
        values = np.concatenate([
            table[["effect", "loo_low", "loo_high"]].to_numpy().ravel()
            for table in [citation_effects, method_effects]
        ])
        values = values[np.isfinite(values) & (values > 0)]
        extent = max(np.max(np.abs(np.log(values))) if len(values) else 0, np.log(1.25)) * 1.08
        for ax in effect_axes:
            ax.set_xscale("log")
            ax.set_xlim(np.exp(-extent), np.exp(extent))
            ax.xaxis.set_major_locator(LogLocator(base=2, subs=(1, 1.5), numticks=7))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())

    cohort_handles = [
        Patch(facecolor=SOURCE_COHORT_COLORS[name], edgecolor=BAR_EDGE,
              linewidth=BAR_EDGE_WIDTH, label=SOURCE_COHORT_LEGEND_LABELS[name])
        for name in SOURCE_COHORTS
    ]
    lower_label = "Lower WIS when present"
    higher_label = "Higher WIS when present"
    effect_handles = [
        Line2D(
            [0], [0], color=color, lw=EFFECT_RANGE_LINE_WIDTH, marker="o",
            markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.6,
            label=label,
        )
        for color, label in [
            (POSITIVE, lower_label + (" (< 1)" if multiplicative else "")),
            (NEGATIVE, higher_label + (" (> 1)" if multiplicative else "")),
            (UNCERTAIN, "Leave-one-date-out range crosses 1" if multiplicative else UNCERTAIN_LEGEND_LABEL),
        ]
    ]
    low_support_handle = Line2D(
        [0], [0], color=LOW_SUPPORT, lw=EFFECT_RANGE_LINE_WIDTH, marker="o",
        markerfacecolor=LOW_SUPPORT, markeredgecolor="white", markeredgewidth=0.5,
        label="Low support or incomplete\nleave-one-date-out refits",
    )
    metric_handles = [
        Patch(facecolor=METRIC_COLORS[metric], edgecolor=BAR_EDGE,
              linewidth=BAR_EDGE_WIDTH, label=METRIC_LEGEND_LABELS[metric])
        for metric in ["cases", "deaths"]
    ]
    not_applicable = Patch(
        facecolor="white", edgecolor=BAR_EDGE, hatch="////", linewidth=BAR_EDGE_WIDTH,
        label="Not applicable",
    )
    # Each standalone figure includes its prevalence and effect legends.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_figure = fig.transFigure.inverted()

    def below(axes: list[plt.Axes]) -> float:
        lowest = min(ax.get_tightbbox(renderer).y0 for ax in axes)
        return to_figure.transform((0, lowest))[1] - LEGEND_GAP

    legend_style = dict(
        loc="upper left", frameon=False, fontsize=LEGEND_FONT_SIZE,
        columnspacing=1.25, handlelength=2.0, bbox_transform=fig.transFigure,
    )
    legend_y = below(axes)
    fig.legend(
        handles=[*cohort_handles, not_applicable] if group == "sources" else metric_handles,
        ncol=1 if group == "sources" else 2,
        bbox_to_anchor=(axes[0].get_position().x0, legend_y), **legend_style,
    )
    fig.legend(
        handles=[*effect_handles, low_support_handle],
        ncol=2, bbox_to_anchor=(axes[2].get_position().x0, legend_y), **legend_style,
    )
    return fig


def main() -> None:
    plt.rcParams.update(
        {
            "font.size": BASE_FONT_SIZE,
            "axes.titlesize": TITLE_FONT_SIZE,
            "axes.labelsize": AXIS_LABEL_FONT_SIZE,
            "xtick.labelsize": TICK_FONT_SIZE,
            "ytick.labelsize": TICK_FONT_SIZE,
            "legend.fontsize": LEGEND_FONT_SIZE,
            "svg.fonttype": "none",
        }
    )

    runs = pd.read_csv(SOURCE_AUDIT / "runs.csv", keep_default_na=False)
    run_sources = pd.read_csv(SOURCE_AUDIT / "run_sources.csv")
    sources = pd.read_csv(SOURCE_AUDIT / "sources.csv")
    summary_citations = pd.read_csv(SOURCE_AUDIT / "summary_citations.csv")
    summary_runs = pd.read_csv(SOURCE_AUDIT / "summary_citation_runs.csv")
    access = source_evidence_prevalence(
        runs, run_sources, sources, summary_citations, summary_runs,
        read_local_references(SOURCE_AUDIT),
    )
    adjusted = pd.read_csv(SUCCESS_DIR / "source_citation_adjusted_effects.csv")
    citation_features = pd.read_csv(SUCCESS_DIR / "source_citation_features.csv")
    citation_features = citation_features[citation_features["source"].eq("Claude")].copy()
    citation_features["cited"] = _as_bool(citation_features["cited"])
    citation_effects = attach_support(
        adjusted[adjusted["scope"].eq("all")],
        switching_support(citation_features, "cited", ["category"]),
        ["category"],
    )

    selected = pd.read_csv(METHOD_DIR / "selected_forecast_methods.csv", low_memory=False)
    selected["method_eligible"] = _as_bool(selected["method_eligible"])
    selected["forecast_date"] = pd.to_datetime(selected["forecast_date"])
    features = methods.expand_features(selected[selected["source"].eq("Claude")])
    prevalence = method_prevalence_by_metric(features)
    method_features = features[features.dimension_key.isin(methods.EFFECT_DIMENSIONS)]
    method_effects = attach_support(
        pd.read_csv(METHOD_DIR / "method_effects.csv"),
        switching_support(method_features, "present", ["dimension_key", "level"]),
        ["dimension_key", "level"],
    )
    for effects in (citation_effects, method_effects):
        effects["fit_status"] = np.where(effects.effect.notna(), "ok", "not_identifiable")
        effects["n_loo_unavailable"] = effects.n_dates - effects.n_loo_dates

    def save(figure: plt.Figure, name: str) -> None:
        path = config.FIGURES / f"{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, bbox_inches="tight", facecolor="white")
        plt.close(figure)
        print(f"Saved {path.relative_to(config.ROOT)}", flush=True)

    for group in ("sources", "methods"):
        save(build_figure(access, citation_effects, prevalence, method_effects, group=group),
             f"{group}_effects_additive")
    tables = []
    for sample, evidence, keys in [
        (citation_features, "cited", ["category"]),
        (method_features, "present", ["dimension_key", "dimension", "level", "feature"]),
    ]:
        effects, _ = multiplicative_effects.associations(sample, evidence, ["source", "metric", *keys])
        tables.append(attach_support(effects, switching_support(sample, evidence, keys), keys))
    for group in ("sources", "methods"):
        save(build_figure(
            access, tables[0], prevalence, tables[1], group=group, multiplicative=True,
            source_categories=_source_order(citation_effects),
            method_order=_method_order(prevalence, method_effects),
        ), f"Supplement/{group}_effects_multiplicative")


if __name__ == "__main__":
    main()
