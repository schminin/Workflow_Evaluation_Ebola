"""Describe forecast-method labels and their association with +1 performance.

Only the repository-wide canonical whole-output forecast cohort is used.  Method
labels are linked through the label collection's frozen index, because live
source-audit IDs may change when the audit is rebuilt.  Claude file revisions
whose author is not established are displayed but excluded from label summaries
and effects.

Run: python scripts/analyze_forecast_methods.py
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/forecast-methods-matplotlib")
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

import analyze_forecast_success as success
import config
import method_codebook as methods
import visualize_forecasts as vf
from forecast_reasoning import reasoning_files_for_run

METHOD_DIR = methods.LABELS["Claude"]   # the paper uses the Claude annotations
LABEL_INDEX = METHOD_DIR / "index.csv"
METHOD_LABELS = METHOD_DIR / "method_labels.csv"
AUDIT = config.RESULTS / "source_audit"
OUT = config.RESULTS / "forecast_methods"

TEAL, ORANGE, INK = "#087f8c", "#c66b22", "#25364a"
DIMENSIONS = [
    ("central_method", "Central method", methods.CENTRAL, False),
    ("parameter_selection", "Parameter selection", methods.PARAMETER_SELECTION, False),
    ("uncertainty_methods", "Uncertainty", methods.UNCERTAINTY, True),
    ("computation", "Computation", methods.COMPUTATION, False),
    ("flags", "Flags", methods.FLAGS, True),
    ("spatial_information", "Spatial information", methods.SPATIAL, True),
    ("confidence", "Label confidence", methods.CONFIDENCE, False),
]
EFFECT_DIMENSIONS = {name for name, _, _, _ in DIMENSIONS if name != "confidence"}
def _pretty(value: str) -> str:
    if value == "stated_without_derivation":
        return "Stated w/o derivation"
    return value.replace("_", " ").replace("none stated", "no method stated").title()


def load_selected_scores(audit_dir: Path) -> pd.DataFrame:
    audit = success.read_audit(audit_dir)
    candidates = success.load_candidates(audit)
    selected = success.select_runs(candidates)
    return success.classify_success(selected[selected["selected"]].copy())


def link_method_labels(selected: pd.DataFrame) -> pd.DataFrame:
    """Link selected metric rows to the index used by the label collection."""
    if not LABEL_INDEX.is_file() or not METHOD_LABELS.is_file():
        raise FileNotFoundError(
            f"Expected index.csv and method_labels.csv in {METHOD_DIR}")
    index = pd.read_csv(LABEL_INDEX, dtype=str, keep_default_na=False).rename(columns={
        "audit_run_id": "method_audit_run_id", "date": "label_date", "setting": "family"})
    index["forecast_date"] = pd.to_datetime(index["label_date"])

    codex_keys = ["source", "run_id", "family", "mode", "task", "forecast_date"]
    claude_keys = ["source", "family", "mode", "task", "forecast_date"]
    codex_index = index[index["source"].eq("Codex")]
    claude_index = index[index["source"].eq("Claude")]
    if codex_index.duplicated(codex_keys).any():
        raise ValueError("Label index has duplicate Codex run identities")
    if claude_index.duplicated(claude_keys).any():
        raise ValueError("Label index has duplicate Claude setting/date identities")

    codex = selected[selected["source"].eq("Codex")].merge(
        codex_index, on=codex_keys, how="left", validate="many_to_one", suffixes=("", "_label"))
    claude = selected[selected["source"].eq("Claude")].merge(
        claude_index, on=claude_keys, how="left", validate="many_to_one", suffixes=("", "_label"))
    linked = pd.concat([claude, codex], ignore_index=True)

    labels = pd.read_csv(METHOD_LABELS, dtype=str, keep_default_na=False).rename(
        columns={"audit_run_id": "method_audit_run_id"})
    if labels.duplicated(["method_audit_run_id", "metric"]).any():
        raise ValueError("Method-label export has duplicate run/metric records")
    linked = linked.merge(labels, on=["method_audit_run_id", "metric"], how="left",
                          validate="many_to_one", suffixes=("", "_method"))

    def discover_claude_reasoning(row: pd.Series) -> str:
        """Apply the audit's discovery rules, including legacy methods directories."""
        value = row.get("reasoning_files")
        listed = str(value) if pd.notna(value) else ""
        if row["source"] != "Claude":
            return listed
        forecast = Path(row["forecast_file"])
        run = dict(source="Claude", stage="forecast", setting_raw=forecast.parts[0],
                   setting=row["family"], task=row["task"],
                   date=str(pd.Timestamp(row["forecast_date"]).date()), reasoning_files=listed)
        return ";".join(str(path.relative_to(vf.DATA_ROOT))
                        for path in reasoning_files_for_run(run, vf.DATA_ROOT))

    linked["reasoning_files"] = linked.apply(discover_claude_reasoning, axis=1)

    def reasoning_state(value: str) -> str:
        if pd.isna(value) or not str(value).strip():
            return "reasoning_not_listed"
        paths = [vf.DATA_ROOT / part for part in str(value).split(";") if part]
        if not paths:
            return "reasoning_not_listed"
        return "available" if all(path.is_file() for path in paths) else "reasoning_file_missing"

    linked["reasoning_status"] = linked["reasoning_files"].map(reasoning_state)
    linked["method_status"] = "labelled"
    linked.loc[linked["central_method"].isna(), "method_status"] = "unlabelled"
    linked.loc[linked["revision_metadata_unverified"].fillna(False),
               "method_status"] = "unverified_revision"
    linked.loc[linked["reasoning_status"].ne("available"), "method_status"] = linked["reasoning_status"]
    linked["method_eligible"] = linked["method_status"].eq("labelled")
    return linked


def output_coverage_table(data: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "source", "setting", "family", "mode", "task", "forecast_date", "forecast_file",
        "run_id", "audit_run_id", "method_audit_run_id", "reasoning_files",
        "reasoning_status", "revision_metadata_unverified", "method_status", "method_eligible",
    ]
    return (data[columns].drop_duplicates("forecast_file")
            .sort_values(["source", "forecast_date", "setting"]).reset_index(drop=True))


def expand_features(data: pd.DataFrame) -> pd.DataFrame:
    eligible = data[data["method_eligible"]].copy()
    rows = []
    for row in eligible.to_dict("records"):
        for field, dimension, allowed, many in DIMENSIONS:
            observed = set(str(row.get(field, "")).split(";")) if many else {str(row.get(field, ""))}
            for level in allowed:
                rows.append({
                    "source": row["source"], "metric": row["metric"], "forecast_date": row["forecast_date"],
                    "model": row["model"], "setting": row["setting"], "family": row["family"],
                    "mode": row["mode"], "task": row["task"], "forecast_file": row["forecast_file"],
                    "dimension_key": field, "dimension": dimension, "level": level,
                    "feature": f"{dimension}: {_pretty(level)}", "present": level in observed,
                    "abs_error": row["abs_error"], "wis": row["wis"], "both_win": row["both_win"],
                    "cumulative_wis": row["cumulative_wis"],
                })
    return pd.DataFrame(rows)


def adjusted_method_effects(features: pd.DataFrame) -> pd.DataFrame:
    """One-feature-at-a-time additive fixed-effect associations.

    Date, model and exact setting are controls.  The coefficient is identified
    by within-setting label changes over dates, while each date receives equal
    total weight.  Positive values always accompany better performance.
    """
    rows = []
    specs = [("abs_error", "ae_improvement", -1), ("wis", "wis_improvement", -1),
             ("both_win", "win_change", 100)]
    effect_features = features[features["dimension_key"].isin(EFFECT_DIMENSIONS)]
    group = ["source", "metric", "dimension_key", "dimension", "level", "feature"]
    for key, population in effect_features.groupby(group):
        for value, outcome, multiplier in specs:
            available = population[population[value].notna()].copy()
            beta = success._fixed_effect_coefficient(available, value, "present")
            effect = multiplier * beta if pd.notna(beta) else np.nan
            loo = []
            for date in sorted(available["forecast_date"].unique()):
                coefficient = success._fixed_effect_coefficient(
                    available[available["forecast_date"].ne(date)], value, "present")
                if pd.notna(coefficient):
                    loo.append(multiplier * coefficient)
            switching = available.groupby("setting")["present"].nunique().eq(2).sum()
            rows.append(dict(zip(group, key), outcome=outcome, effect=effect, n=len(available),
                             n_dates=available["forecast_date"].nunique(),
                             n_settings=available["setting"].nunique(),
                             n_switching_settings=int(switching),
                             n_present=int(available["present"].sum()),
                             n_absent=int((~available["present"]).sum()),
                             n_loo_dates=len(loo),
                             loo_low=min(loo) if loo else np.nan,
                             loo_high=max(loo) if loo else np.nan,
                             all_loo_positive=bool(loo and all(v > 0 for v in loo)),
                             adjustment="date + model + exact setting fixed effects; dates equally weighted"))
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = link_method_labels(load_selected_scores(AUDIT))
    data.to_csv(OUT / "selected_forecast_methods.csv", index=False)
    adjusted_method_effects(expand_features(data)).to_csv(OUT / "method_effects.csv", index=False)
    coverage = output_coverage_table(data)
    print(f"Selected outputs: {len(coverage)}; metric rows: {len(data)}")
    print(coverage.groupby(["source", "method_status"]).size().to_string())


if __name__ == "__main__":
    main()
