"""Compare Claude and Codex annotations of the same forecast-method inputs.

Reads both label sets (method_codebook.LABELS) and uses the run/metric
intersection, irrespective of forecast scores or canonical forecast selection.
The figure shows forecasts produced by Claude; annotators and forecast
providers are distinct.
Run: python scripts/compare_method_annotations.py
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/method-annotation-comparison-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MultipleLocator, PercentFormatter
from matplotlib.transforms import offset_copy
import numpy as np
import pandas as pd

import config
import method_codebook as codebook

FIELDS = {
    "central_method": "Central method",
    "central_method_other": "Other central methods",
    "parameter_selection": "Parameter selection",
    "parameter_selection_other": "Parameter sources",
    "uncertainty_methods": "Uncertainty",
    "computation": "Computation",
    "flags": "Flags",
    "spatial_information": "Spatial information",
    "confidence": "Label confidence",
}
METHOD_FIELDS = [field for field in FIELDS if field != "confidence"]
# Codebook values per field; the export joins list-valued fields with ";".
VOCABULARY = {
    "central_method": codebook.CENTRAL,
    "central_method_other": codebook.CENTRAL_COMPONENTS,
    "parameter_selection": codebook.PARAMETER_SELECTION,
    "parameter_selection_other": codebook.PARAMETER_SOURCES,
    "uncertainty_methods": codebook.UNCERTAINTY,
    "computation": codebook.COMPUTATION,
    "flags": codebook.FLAGS,
    "spatial_information": codebook.SPATIAL,
    "confidence": codebook.CONFIDENCE,
}
LIST_FIELDS = {"central_method_other", "parameter_selection_other", "uncertainty_methods",
               "flags", "spatial_information"}
ALL_FIELDS = "all_method_fields"
IDENTITY = ["input_file", "source", "date", "setting", "mode", "task", "run_id"]
DEFAULT_FORECAST_PROVIDER = "Claude"

# Match the typography and colour vocabulary of the paper figures.  The blue
# endpoints are the cases/deaths colours in sources_and_forecast_methods; the
# disagreement colours are also used in the main forecast-score figures.
BASE_FONT_SIZE = 15
TITLE_FONT_SIZE = 16
AXIS_LABEL_FONT_SIZE = 17
TICK_FONT_SIZE = 14
LEGEND_FONT_SIZE = 14
PANEL_HEADING_PAD = 46
PANEL_SUBHEADING_PAD = 24
CASES = "#B3D5E8"
DEATHS = "#0072B2"
CLAUDE_ONLY = "#D55E00"
CODEX_ONLY = "#0072B2"
AGREEMENT_CMAP = LinearSegmentedColormap.from_list(
    "paper_agreement", ["#F5F9FC", CASES, DEATHS]
)
SHORT_NAMES = {
    "central_method": "Central",
    "central_method_other": "Other method",
    "parameter_selection": "Parameters",
    "parameter_selection_other": "Parameter sources",
    "uncertainty_methods": "Uncertainty",
    "computation": "Computation",
    "flags": "Flags",
    "spatial_information": "Spatial",
}
LABEL_NAMES = {
    "count_extrapolation": "count extrapolation",
    "external_model_reference": "external model",
    "hand_in_text": "manual in text",
}


def annotation_record(row: dict) -> dict:
    """Turn an exported method-label row into a record with list-valued fields."""
    return row | {field: row[field].split(";") if row[field] else [] for field in LIST_FIELDS}


def record_problems(record: dict, run_ids: set[str]) -> list[str]:
    """Check an exported record against the frozen index and the codebook values."""
    where = f"{record['audit_run_id']} [{record['metric']}]"
    problems = []
    if record["audit_run_id"] not in run_ids:
        problems.append(f"{where}: run is not in the frozen index")
    if record["codebook_version"] != codebook.CODEBOOK_VERSION:
        problems.append(f"{where}: codebook_version={record['codebook_version']!r}, "
                        f"expected {codebook.CODEBOOK_VERSION!r}")
    if record["metric"] not in codebook.METRICS:
        problems.append(f"{where}: unknown metric")
    if not record["labelled_by"].strip():
        problems.append(f"{where}: labelled_by is empty")
    for field, allowed in VOCABULARY.items():
        values = record[field] if field in LIST_FIELDS else [record[field]]
        if any(value not in allowed for value in values):
            problems.append(f"{where}: {field}={record[field]!r} not in {allowed}")
    return problems


def read_annotations(folder: Path) -> tuple[dict, pd.DataFrame]:
    """Read a label set's method_labels.csv, checked against its index.csv.
    Runs dated after config.LAST_FORECAST_DATE are left out."""
    index_path, table_path = folder / "index.csv", folder / "method_labels.csv"
    index = pd.read_csv(index_path, dtype=str, keep_default_na=False)
    if index["audit_run_id"].duplicated().any():
        raise ValueError(f"Duplicate run identities in {index_path}")
    index = index[config.up_to_last_date(index["date"])]
    table = pd.read_csv(table_path, dtype=str, keep_default_na=False)
    table = table[table["audit_run_id"].isin(index["audit_run_id"])]
    run_ids = set(index["audit_run_id"])
    records, problems = {}, []
    for row in table.to_dict("records"):
        record = annotation_record(row)
        key = (record["audit_run_id"], record["metric"])
        if key in records:
            raise ValueError(f"Duplicate annotation {key} in {table_path}")
        problems.extend(record_problems(record, run_ids))
        records[key] = record
    metrics = table.groupby("audit_run_id")["metric"].agg(lambda values: sorted(values))
    problems.extend(f"{run_id}: expected one cases and one deaths record, found {found}"
                    for run_id, found in metrics.items() if found != sorted(codebook.METRICS))
    if problems:
        raise ValueError(f"Invalid annotations in {table_path}; no comparison written:\n"
                         + "\n".join(problems))
    if not records:
        raise ValueError(f"No annotations in {table_path}")
    return records, index.set_index("audit_run_id")


def label_set(record: dict, field: str) -> frozenset[str]:
    value = record[field]
    return frozenset(value if isinstance(value, list) else [value])


def compare_records(claude: dict, codex: dict, index: pd.DataFrame) -> pd.DataFrame:
    """Pair by run and metric; missing annotations never count as agreement."""
    rows = []
    for run_id, metric in sorted(claude.keys() & codex.keys()):
        metadata = index.loc[run_id]
        for field in FIELDS:
            left = label_set(claude[run_id, metric], field)
            right = label_set(codex[run_id, metric], field)
            union = left | right
            rows.append({
                "audit_run_id": run_id, "metric": metric,
                "forecast_provider": metadata["source"], "date": metadata["date"],
                "setting": metadata["setting"], "mode": metadata["mode"],
                "task": metadata["task"], "input_file": metadata["input_file"],
                "field": field, "claude_labels": ";".join(sorted(left)),
                "codex_labels": ";".join(sorted(right)), "exact_match": left == right,
                "jaccard": len(left & right) / len(union) if union else 1.0,
            })
    if not rows:
        raise ValueError("The annotation folders have no shared runs in this selection")
    return pd.DataFrame(rows)


def agreement_table(pairs: pd.DataFrame) -> pd.DataFrame:
    keys = ["forecast_provider", "metric", "field"]
    summary = pairs.groupby(keys, as_index=False).agg(
        n_pairs=("exact_match", "size"), n_agree=("exact_match", "sum"),
        mean_jaccard=("jaccard", "mean"))
    complete = pairs[pairs["field"].isin(METHOD_FIELDS)].groupby(
        ["audit_run_id", "forecast_provider", "metric"], as_index=False
    )["exact_match"].all()
    together = complete.groupby(["forecast_provider", "metric"], as_index=False).agg(
        n_pairs=("exact_match", "size"), n_agree=("exact_match", "sum"))
    together["field"] = ALL_FIELDS
    summary = pd.concat([summary, together], ignore_index=True)
    summary["agreement_percent"] = 100 * summary["n_agree"] / summary["n_pairs"]
    summary["n_disagree"] = summary["n_pairs"] - summary["n_agree"]
    return summary


def parse_set(value: str) -> set[str]:
    return set(value.split(";")) if value else set()


def label_disagreements(pairs: pd.DataFrame) -> pd.DataFrame:
    """Count discordant presence, preserving the direction of the disagreement."""
    rows = []
    method = pairs[pairs["field"].isin(METHOD_FIELDS)]
    for provider, population in [("All", method), *method.groupby("forecast_provider")]:
        for metric, subset in [("All", population), *population.groupby("metric")]:
            for field, group in subset.groupby("field"):
                left = group["claude_labels"].map(parse_set)
                right = group["codex_labels"].map(parse_set)
                for label in sorted(set().union(*left, *right)):
                    a, b = left.map(lambda s: label in s), right.map(lambda s: label in s)
                    rows.append({
                        "forecast_provider": provider, "metric": metric,
                        "field": field, "label": label, "n_pairs": len(group),
                        "n_claude_only": int((a & ~b).sum()),
                        "n_codex_only": int((~a & b).sum()),
                        "n_both": int((a & b).sum()), "n_neither": int((~a & ~b).sum()),
                        "disagreement_percent": 100 * (a != b).mean(),
                    })
    return pd.DataFrame(rows)


def coverage_table(claude: dict, codex: dict, a_index: pd.DataFrame,
                   b_index: pd.DataFrame) -> pd.DataFrame:
    a_ids = {key[0] for key in claude}
    b_ids = {key[0] for key in codex}
    rows = []
    for run_id in sorted(a_ids | b_ids):
        metadata = (a_index if run_id in a_ids else b_index).loc[run_id]
        rows.append({"audit_run_id": run_id, "forecast_provider": metadata["source"],
                     "date": metadata["date"], "claude_annotation": run_id in a_ids,
                     "codex_annotation": run_id in b_ids,
                     "paired": run_id in a_ids & b_ids})
    return pd.DataFrame(rows)


def add_panel_heading(fig: plt.Figure, ax: plt.Axes, text: str,
                      subtitle: str | None = None) -> None:
    """Place a panel heading and optional second row at the y-axis."""
    transform = offset_copy(
        ax.transAxes, fig=fig, y=PANEL_HEADING_PAD, units="points"
    )
    fig.text(0, 1, text, transform=transform, ha="left", va="baseline",
             fontsize=TITLE_FONT_SIZE, fontweight="bold")
    if subtitle:
        subtitle_transform = offset_copy(
            ax.transAxes, fig=fig, y=PANEL_SUBHEADING_PAD, units="points"
        )
        fig.text(
            0, 1, subtitle, transform=subtitle_transform, ha="left", va="baseline",
            fontsize=TICK_FONT_SIZE,
        )


def figure_data(summary: pd.DataFrame, differences: pd.DataFrame,
                source: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Select the single forecast provider shown in the paper figure."""
    provider = source or DEFAULT_FORECAST_PROVIDER
    figure_summary = summary[summary["forecast_provider"].eq(provider)].copy()
    figure_differences = differences[
        differences["forecast_provider"].eq(provider)
    ].copy()
    if figure_summary.empty or figure_differences.empty:
        raise ValueError(f"No paired {provider} forecasts are available for the figure")
    return figure_summary, figure_differences, provider


def draw_figure(summary: pd.DataFrame, differences: pd.DataFrame,
                coverage: pd.DataFrame) -> plt.Figure:
    plt.rcParams.update({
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
    providers = sorted(summary["forecast_provider"].unique())
    if len(providers) != 1:
        raise ValueError(
            "The paper figure requires exactly one forecast provider; "
            f"found {providers}"
        )
    provider = providers[0]
    provider_coverage = coverage[coverage["forecast_provider"].eq(provider)]
    if provider_coverage.empty:
        raise ValueError(f"No {provider} annotation coverage is available for the figure")
    paired_runs = int(provider_coverage["paired"].sum())
    available_runs = len(provider_coverage)
    columns = [(p, metric) for p in providers for metric in codebook.METRICS]
    fields = [*FIELDS, ALL_FIELDS]
    lookup = summary.set_index(["forecast_provider", "metric", "field"])
    values = np.array([[lookup.loc[(*column, field), "agreement_percent"]
                        for column in columns] for field in fields])
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(19.93, 8.0),
        gridspec_kw={"width_ratios": [0.82, 1.25]},
        facecolor="white",
    )
    fig.subplots_adjust(left=0.15, right=0.985, top=0.82, bottom=0.20, wspace=0.90)
    add_panel_heading(
        fig, left, "a) Exact agreement",
        f"Comparable: {paired_runs} out of {available_runs} forecasts",
    )
    left.imshow(values, vmin=0, vmax=100, cmap=AGREEMENT_CMAP, aspect="auto")
    for row in range(len(fields)):
        for col in range(len(columns)):
            value = values[row, col]
            left.text(col, row, f"{value:.0f}%", ha="center", va="center",
                      color="white" if value >= 68 else "#172a3a",
                      fontsize=TICK_FONT_SIZE,
                      fontweight="bold" if fields[row] == ALL_FIELDS else "normal")
    labels = [SHORT_NAMES.get(field, FIELDS[field]) for field in FIELDS]
    labels.append("All method fields")
    left.set_yticks(range(len(fields)), labels)
    left.set_xticks(range(len(columns)), [metric.title() for _, metric in columns])
    left.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False, length=0)
    left.set_xticks(np.arange(-0.5, len(columns), 1), minor=True)
    left.set_yticks(np.arange(-0.5, len(fields), 1), minor=True)
    left.grid(which="minor", color="white", linewidth=2)
    left.tick_params(which="minor", length=0)
    left.axhline(7.5, color="white", lw=4)
    left.axhline(8.5, color="white", lw=4)
    for spine in left.spines.values():
        spine.set_visible(False)
    color_ax = left.inset_axes([0, -0.22, 1, 0.035])
    fig.colorbar(
        plt.cm.ScalarMappable(norm=Normalize(0, 100), cmap=AGREEMENT_CMAP),
        cax=color_ax,
        orientation="horizontal",
        ticks=[0, 50, 100],
        format=PercentFormatter(100),
    )
    color_ax.set_title("Exact agreement (%)", fontsize=LEGEND_FONT_SIZE, pad=7)
    color_ax.tick_params(labelsize=TICK_FONT_SIZE, length=2)

    top = differences[differences["forecast_provider"].eq(provider)
                      & differences["metric"].eq("All")].sort_values(
        ["disagreement_percent", "field", "label"], ascending=[False, True, True]).head(8)
    a = 100 * top["n_claude_only"] / top["n_pairs"]
    b = 100 * top["n_codex_only"] / top["n_pairs"]
    y = np.arange(len(top))
    right.barh(y, a, color=CLAUDE_ONLY, label="Claude annotator only", height=0.60)
    right.barh(y, b, left=a, color=CODEX_ONLY, label="Codex annotator only", height=0.60)
    for row, value in enumerate(a.to_numpy() + b.to_numpy()):
        right.text(value + 0.7, row, f"{value:.1f}%", va="center",
                   fontsize=TICK_FONT_SIZE)
    right.set_yticks(y, [
        f"{SHORT_NAMES[row.field]}: "
        f"{LABEL_NAMES.get(row.label, row.label.replace('_', ' '))}"
        for row in top.itertuples()
    ])
    right.invert_yaxis()
    right.set_xlim(0, max(10, float((a + b).max()) * 1.25))
    right.xaxis.set_major_locator(MultipleLocator(5))
    right.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    right.set_xlabel("Pairs with label disagreement (%)")
    add_panel_heading(fig, right, "b) Largest label disagreements")
    right.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False,
        borderaxespad=0, handlelength=1.4, columnspacing=1.3,
    )
    right.set_axisbelow(True)
    right.grid(axis="x", alpha=0.18)
    right.tick_params(axis="y", length=0)
    for name in ["top", "right", "left"]:
        right.spines[name].set_visible(False)
    return fig


def main() -> None:
    claude, a_index = read_annotations(codebook.LABELS["Claude"])
    codex, b_index = read_annotations(codebook.LABELS["Codex"])
    for run_id in {key[0] for key in claude.keys() & codex.keys()}:
        if not a_index.loc[run_id, IDENTITY].equals(b_index.loc[run_id, IDENTITY]):
            raise ValueError(f"Run/input identity differs between annotators: {run_id}")
    coverage = coverage_table(claude, codex, a_index, b_index)
    pairs = compare_records(claude, codex, a_index)
    summary, differences, provider = figure_data(agreement_table(pairs), label_disagreements(pairs))
    fig = draw_figure(summary, differences, coverage)
    path = config.FIGURES / "Supplement" / "label_assignment_comparison.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    shown = coverage[coverage["forecast_provider"].eq(provider)]
    print(f"{int(shown['paired'].sum())} of {len(shown)} {provider} forecast runs annotated by both; "
          f"saved {path.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
