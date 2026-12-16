"""Attach cited sources to the scored +1 forecasts and estimate their association with WIS.

Writes results/forecast_success/source_citation_features.csv (one row per
forecast, metric and source category: cited or not, WIS) and
source_citation_adjusted_effects.csv (additive date, model and exact-setting
fixed effects, one category at a time), read by the source figures.

Run: python scripts/analyze_forecast_success.py   (after collect_source_audit.py)
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/forecast-success-matplotlib")
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

import config
import visualize_forecasts as vf
from citation_categories import cited_category_evidence, read_local_references
from forecast_selection import select_forecast_outputs
from source_availability import SOURCE_GROUPS

AUDIT = config.RESULTS / "source_audit"
OUT = config.RESULTS / "forecast_success"
DIMENSIONS = ["family", "mode", "task"]
TEAL, ORANGE, INK = "#087f8c", "#c66b22", "#25364a"


def read_audit(directory: Path) -> pd.DataFrame:
    runs = pd.read_csv(directory / "runs.csv", keep_default_na=False)
    runs = runs[runs["stage"].eq("forecast") & runs["task"].isin(["numbers", "all"])].copy()
    runs = runs.rename(columns={"setting": "family", "date": "forecast_date"})
    runs["forecast_date"] = pd.to_datetime(runs["forecast_date"])
    runs["tool_logs_available"] = runs["tool_logs_available"].astype(str).str.lower().eq("true")
    return runs


def load_candidates(audit: pd.DataFrame) -> pd.DataFrame:
    """Keep every loader-selected +1 row; attach metadata before selecting reruns."""
    frames = []
    for source in ["Claude", "Codex"]:
        # Keep every candidate here.  The shared selector below chooses whole
        # output files, using the same rules as the forecast figures.
        raw = vf.load_source_forecasts(source, select=False)
        scores = vf.add_scores(vf.augment_with_truth_and_baseline(raw, vf.load_observations()))
        keys = ["setting", "forecast_date", "anchor_date", "metric", "forecast_file", "horizon_date", "horizon"]
        meta_cols = [c for c in ["run_id"] if c in raw]
        # Left join preserves even rows dropped by the scorer for missing grouping keys.
        score_cols = [c for c in scores if c not in raw or c in keys]
        d = raw[raw["horizon"].eq("+1")].merge(scores[score_cols], on=keys, how="left", validate="one_to_one")
        cumulative = []
        root = vf.DATA_ROOT if source == "Claude" else vf.CODEX_REPO
        for forecast_file in d["forecast_file"].unique():
            c = pd.read_csv(root / forecast_file)
            c["country"] = c["country"].replace(vf.COUNTRY_ALIASES)
            c = c[c["country"].eq(vf.COUNTRY) & c["metric"].isin(vf.METRICS)
                  & c["type"].eq("cumulative")].copy()
            c["horizon"] = c["horizon"].apply(
                lambda v: f"+{int(v)}" if pd.notna(v) and str(v).lstrip("+-").isdigit() else str(v))
            c = c[c["horizon"].eq("+1")]
            c["horizon_date"] = pd.to_datetime(c["horizon_date"], errors="coerce")
            for column in ["median", "lo50", "hi50", "lo90", "hi90"]:
                c[column] = pd.to_numeric(c[column], errors="coerce")
            c["forecast_file"] = forecast_file
            cumulative.append(c[["forecast_file", "metric", "horizon_date", "median", "lo50", "hi50", "lo90", "hi90"]])
        if cumulative:
            c = pd.concat(cumulative, ignore_index=True).rename(columns={
                column: f"cumulative_{column}" for column in ["median", "lo50", "hi50", "lo90", "hi90"]})
            if c.duplicated(["forecast_file", "metric", "horizon_date"]).any():
                raise ValueError(f"Duplicate cumulative +1 rows for {source}")
            d = d.merge(c, on=["forecast_file", "metric", "horizon_date"], how="left", validate="one_to_one")
        d["family"] = d["setting"].map(vf.setting_family)
        d["mode"] = d["setting"].map(lambda s: "online" if vf.setting_is_full(s) else "offline")
        d["task"] = d["setting"].map(lambda s: "numbers" if vf.setting_task(s) == vf.ISOLATED_TASK else "all")
        join = ["source", "family", "mode", "task", "forecast_date"] + meta_cols
        a = audit[audit["source"].eq(source)]
        if a.duplicated(join).any():
            raise ValueError(f"Ambiguous {source} audit identities: {join}")
        cols = join + ["model", "audit_run_id", "tool_logs_available", "reasoning_files",
                       "recorded_start", "issue_time"]
        d = d.merge(a[cols], on=join, how="left", validate="many_to_one")
        d["model"] = d["model"].fillna("").replace("", "unknown")
        d["tool_logs_available"] = d["tool_logs_available"].eq(True)
        if "run_id" not in d:
            d["run_id"] = ""
        # Revision suffix is authoritative within a logical file. Audit metadata
        # identifies original sessions, not necessarily the author of a revision.
        d["file_version"] = d["forecast_file"].map(
            lambda p: int(vf.VERSION_SUFFIX_RE.match(Path(p).name).group("version") or 1))
        # Codex's index explicitly associates each selected revision with a run.
        # Claude's date-level audit does not establish that association.
        d["revision_metadata_unverified"] = d["file_version"].gt(1) & d["source"].eq("Claude")
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def select_runs(d: pd.DataFrame, policy: str = "latest") -> pd.DataFrame:
    """Apply the repository-wide, score-blind whole-output selection."""
    return select_forecast_outputs(d, policy)


def classify_success(d: pd.DataFrame) -> pd.DataFrame:
    """Score interval-new distributions and cumulative point forecasts separately."""
    d = d.copy()
    d["interval_abs_error"] = d["abs_error"]
    # Use exactly the interval-new target and score formula of the main figures.
    d["interval_wis"] = [vf.wis_two_intervals(*values) for values in zip(
        d["actual_new"], d["median"], d["lo50"], d["hi50"], d["lo90"], d["hi90"])]
    if "cumulative_actual" not in d:
        observations = vf.load_observations()
        d["cumulative_actual"] = [vf.observed_exact(observations[metric], pd.Timestamp(date))
                                   for metric, date in zip(d["metric"], d["horizon_date"])]
    reasons = pd.Series("", index=d.index)
    checks = {
        "missing_truth": ~np.isfinite(d["cumulative_actual"]),
        "negative_truth": d["cumulative_actual"].lt(0),
        "missing_cumulative_forecast": ~np.isfinite(d["cumulative_median"]),
        "invalid_median": d["cumulative_median"].lt(0),
        "missing_baseline": ~np.isfinite(d[["constant_abs_error", "trend_abs_error"]]).all(axis=1),
        "invalid_dates": d[["forecast_date", "anchor_date", "horizon_date"]].isna().any(axis=1)
            | d["anchor_date"].gt(d["forecast_date"]) | d["forecast_date"].gt(d["horizon_date"])
            | d["days_from_anchor"].le(0),
    }
    for name, mask in checks.items():
        reasons = reasons + np.where(mask, name + ";", "")
    d["eligibility_reason"] = reasons.str.rstrip(";").replace("", "eligible")
    d["eligible"] = d["eligibility_reason"].eq("eligible")
    # Point comparison target: cumulative count on the shared +1 target date.
    # This includes an agent's anchor interpretation as part of its forecast.
    d["abs_error"] = (d["cumulative_median"] - d["cumulative_actual"]).abs().where(d["eligible"])
    best = d[["constant_abs_error", "trend_abs_error"]].min(axis=1)
    # Absolute tolerance only protects floating arithmetic at an exact tie.
    tie = np.isclose(d["abs_error"], best, rtol=0, atol=1e-9)
    win = d["abs_error"].lt(best) & ~tie
    d["both_win"] = np.where(d["eligible"], win.astype(float), np.nan)
    d["best_baseline_tie"] = np.where(d["eligible"], tie.astype(float), np.nan)
    d["win_status"] = np.where(~d["eligible"], "not_evaluable", np.where(tie, "tie", np.where(win, "win", "loss")))
    for b in ["constant", "trend"]:
        d[f"improvement_{b}"] = (d[f"{b}_abs_error"] - d["abs_error"]).where(d["eligible"])
    d["best_baseline_regret"] = (d["abs_error"] - best).where(d["eligible"])
    ccols = [f"cumulative_{column}" for column in ["lo90", "lo50", "median", "hi50", "hi90"]]
    valid = np.isfinite(d[ccols]).all(axis=1)
    valid &= d["cumulative_lo90"].ge(0) & d["cumulative_lo90"].le(d["cumulative_lo50"])
    valid &= d["cumulative_lo50"].le(d["cumulative_median"])
    valid &= d["cumulative_median"].le(d["cumulative_hi50"])
    valid &= d["cumulative_hi50"].le(d["cumulative_hi90"]) & d["eligible"]
    # Retain the former cumulative score and eligibility for sensitivity analyses.
    d["cumulative_probabilistic_eligible"] = valid
    d["cumulative_wis"] = [vf.wis_two_intervals(*values) for values in zip(
        d["cumulative_actual"], d["cumulative_median"], d["cumulative_lo50"],
        d["cumulative_hi50"], d["cumulative_lo90"], d["cumulative_hi90"])]
    d["cumulative_wis"] = d["cumulative_wis"].where(valid)
    # Baselines and cumulative submissions are not needed to score new counts.
    # The shared WIS helper requires a median and complete, non-reversed intervals.
    valid = np.isfinite(d["interval_wis"]) & ~checks["invalid_dates"]
    d["probabilistic_eligible"] = valid
    d["wis"] = d["interval_wis"].where(valid)
    d["covered_50"] = ((d["lo50"] <= d["actual_new"])
                       & (d["actual_new"] <= d["hi50"])).where(valid)
    d["covered_90"] = ((d["lo90"] <= d["actual_new"])
                       & (d["actual_new"] <= d["hi90"])).where(valid)
    d["width_90"] = (d["hi90"] - d["lo90"]).where(valid)
    return d


def source_diagnostics(d: pd.DataFrame, directory: Path,
                       evidence: str = "accessed") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach documented source evidence to the evaluable forecast cohort.

    Access requires tool logs. Citation uses saved explanations plus web URLs in
    generated Python; the cohort requires a saved explanation. Neither proves
    access or influence. Revision rows without established audit authorship are excluded
    from both evidence types.
    """
    if evidence not in {"accessed", "cited"}:
        raise ValueError(f"Unsupported source evidence: {evidence}")
    rs = pd.read_csv(directory / "run_sources.csv")
    sources = pd.read_csv(directory / "sources.csv")
    if evidence == "cited":
        rs = cited_category_evidence(rs, sources, read_local_references(directory))
    else:
        rs = rs[rs[evidence].astype(str).str.lower().eq("true")].merge(
            sources[["source_id", "source_category"]], on="source_id", validate="many_to_one")
    # Revision authorship/access is not established by the original run's logs.
    evidence_available = (d["tool_logs_available"] if evidence == "accessed"
                          else d["reasoning_files"].fillna("").ne(""))
    e = d[d["selected"] & (d["eligible"] | d["probabilistic_eligible"]) & evidence_available
          & ~d["revision_metadata_unverified"] & d["audit_run_id"].notna()].copy()
    features, rows = [], []
    for label, categories in SOURCE_GROUPS.items():
        ids = set(rs.loc[rs["source_category"].isin(categories), "audit_run_id"])
        e[evidence] = e["audit_run_id"].isin(ids)
        for _, r in e.iterrows():
            features.append(dict(audit_run_id=r["audit_run_id"], forecast_file=r["forecast_file"],
                                 source=r["source"], forecast_date=r["forecast_date"], model=r["model"],
                                 setting=r["setting"], family=r["family"], mode=r["mode"], task=r["task"],
                                 metric=r["metric"], category=label, **{evidence: r[evidence]},
                                 abs_error=r["abs_error"], wis=r["wis"],
                                 cumulative_wis=r["cumulative_wis"], both_win=r["both_win"]))
        # The unadjusted win-rate display still uses the point-evaluable cohort.
        for (source, metric), g in e[e["eligible"]].groupby(["source", "metric"]):
            for observed in [True, False]:
                sub = g[g[evidence].eq(observed)]
                rows.append(dict(source=source, metric=metric, category=label, **{evidence: observed},
                                 n=len(sub), n_rounds=sub["forecast_date"].nunique(),
                                 wins=int(sub["both_win"].sum()), win_rate=sub["both_win"].mean(),
                                 mae=sub["abs_error"].mean(),
                                 improvement_constant=sub["improvement_constant"].mean(),
                                 improvement_trend=sub["improvement_trend"].mean()))
    return pd.DataFrame(rows), pd.DataFrame(features)


def _fixed_effect_coefficient(frame: pd.DataFrame, value: str, evidence: str) -> float:
    """Weighted coefficient after date, model and exact-setting fixed effects."""
    available = frame[frame[value].notna()].copy()
    if available.empty or available[evidence].nunique() < 2:
        return np.nan
    controls = pd.get_dummies(
        available[["forecast_date", "model", "setting"]].astype(str),
        columns=["forecast_date", "model", "setting"], dtype=float).to_numpy()
    observed = available[evidence].astype(float).to_numpy()
    outcome = available[value].astype(float).to_numpy()
    # Give every date equal total weight, matching the round-weighted summaries.
    weights = 1 / available.groupby("forecast_date")["forecast_date"].transform("size").to_numpy()
    root_weight = np.sqrt(weights)
    controls = controls * root_weight[:, None]
    observed = observed * root_weight
    outcome = outcome * root_weight
    residual = observed - controls @ np.linalg.lstsq(controls, observed, rcond=None)[0]
    support = float(residual @ residual)
    if support <= 1e-10 * max(1, len(available)):
        return np.nan
    return float((residual @ outcome) / support)


def source_fixed_effect_associations(features: pd.DataFrame,
                                     evidence: str = "cited") -> pd.DataFrame:
    """Citation/access associations controlling exact setting, date and model.

    The coefficient is identified by evidence changes within settings across
    dates under an additive fixed-effects model. Results are exported for the
    full cohort and online-only cohort. Leave-one-date-out ranges are sensitivity
    summaries, not confidence intervals.
    """
    yes_count, no_count = f"n_{evidence}", f"n_not_{evidence}"
    specs = [("abs_error", "ae_improvement"), ("wis", "wis_improvement"),
             ("both_win", "win_change")]
    columns = ["scope", "source", "metric", "category", "outcome", "effect",
               "n", "n_dates", "n_settings", "n_switching_settings", yes_count, no_count,
               "n_loo_dates", "loo_low", "loo_high", "all_loo_positive",
               "adjustment"]
    rows = []
    for scope, scoped in [("all", features),
                          ("online", features[features["mode"].eq("online")])]:
        for (source, metric, category), population in scoped.groupby(
                ["source", "metric", "category"]):
            for value, outcome_name in specs:
                available = population[population[value].notna()].copy()
                beta = _fixed_effect_coefficient(available, value, evidence)
                multiplier = 100 if outcome_name == "win_change" else -1
                effect = multiplier * beta if pd.notna(beta) else np.nan
                loo = []
                for date in sorted(available["forecast_date"].unique()):
                    coefficient = _fixed_effect_coefficient(
                        available[available["forecast_date"].ne(date)], value, evidence)
                    if pd.notna(coefficient):
                        loo.append(multiplier * coefficient)
                switching = available.groupby("setting")[evidence].nunique().eq(2).sum()
                rows.append(dict(
                    scope=scope, source=source, metric=metric, category=category,
                    outcome=outcome_name, effect=effect, n=len(available),
                    n_dates=available["forecast_date"].nunique(),
                    n_settings=available["setting"].nunique(),
                    n_switching_settings=int(switching),
                    **{yes_count: int(available[evidence].sum()),
                       no_count: int((~available[evidence]).sum())},
                    n_loo_dates=len(loo),
                    loo_low=min(loo) if loo else np.nan,
                    loo_high=max(loo) if loo else np.nan,
                    all_loo_positive=bool(loo and all(value > 0 for value in loo)),
                    adjustment="date + model + exact setting fixed effects; dates equally weighted"))
    return pd.DataFrame(rows, columns=columns)


def main() -> None:
    """The citation features and adjusted citation effects the source figures read."""
    OUT.mkdir(parents=True, exist_ok=True)
    candidates = classify_success(select_runs(load_candidates(read_audit(AUDIT))))
    _, features = source_diagnostics(candidates, AUDIT, "cited")
    features.to_csv(OUT / "source_citation_features.csv", index=False)
    source_fixed_effect_associations(features, "cited").to_csv(
        OUT / "source_citation_adjusted_effects.csv", index=False)
    print(f"Wrote {OUT / 'source_citation_features.csv'} ({len(features)} rows)")


if __name__ == "__main__":
    main()
