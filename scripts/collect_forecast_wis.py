"""WIS of every interval-new number forecast, one CSV row per forecast target.

Covers every candidate output the other scripts load, not only the canonical
cohort: Claude's settings (``Ebola-Forecast-Claude-*``), the baseline-comparison
prompt clones (``Numbers-Base{,-Full}``, from BASE_START_DATE on; skipped
with a warning when not cloned) and Codex
(``Ebola_data_Codex``, with the default exclusions of visualize_forecasts).
Superseded revisions and reruns are kept; ``selected`` marks the score-blind
selection of forecast_selection. The Base clones form their own ``experiment``,
so the cohort behind the other score figures is
``selected & (experiment == "main")``. ``forecast_file`` is relative to the
folder holding the clones, so it starts with the clone's name.

One row is one forecast file x metric x horizon. Truth, baselines and WIS are
those of visualize_forecasts: the observed count is the increase of the
cumulative series over the forecast's own interval (``anchor -> +1``, then
``+k-1 -> +k``), and

    WIS = (0.5 |y - median| + 0.25 IS50 + 0.05 IS90) / 2.5

with ``IS_alpha = (hi - lo) + 2/alpha * (lo - y)_+ + 2/alpha * (y - hi)_+``.
WIS is split into the additive components of Bracher et al. (2021):
``wis_dispersion`` (interval widths), ``wis_overprediction`` (median and
intervals above y) and ``wis_underprediction`` (below y). The point baselines'
WIS is their absolute error: a point forecast read as a distribution with all
its mass on the point. Every score column, the baselines' included, is NaN
wherever the forecast's WIS is, so all of them average over the same rows;
coverage is 1.0 or 0.0.

``wis_status`` says why a row has no WIS: ``missing_quantiles``,
``invalid_interval`` (``lo > hi``), ``pending`` (target after the last
observation) or ``no_observation`` (a reported value missing at either end of
the interval).

Run: python scripts/collect_forecast_wis.py
Output: results/forecast_wis/forecast_wis.csv
"""
from __future__ import annotations


import numpy as np
import pandas as pd

import config
import visualize_forecasts as vf
from forecast_selection import select_forecast_outputs

OUT_DIR = config.RESULTS / "forecast_wis"
SOURCES = ["Claude", "Codex"]
# The horizons evaluated against the probabilistic baselines: their collectors
# build baselines for these targets only, and the WIS figures show only these.
# This table still scores every horizon.
EVALUATED_HORIZONS = ["+1"]
QUANTILES = ["median", "lo50", "hi50", "lo90", "hi90"]
SCORE_COLUMNS = ["wis", "wis_dispersion", "wis_overprediction", "wis_underprediction",
                 "abs_error", "covered_50", "covered_90", "constant_wis", "trend_wis"]
# The baseline-in-prompt experiment: the baseline-comparison clones (Counts,
# isolated task) from their fork date on, in the shared setting vocabulary as
# their own data family next to "counts".
BASE_START_DATE = pd.Timestamp("2026-10-15")
BASE_SETTINGS = {
    "Ebola-Forecast-Claude-Numbers-Base": "counts-base-isolated-task",
    "Ebola-Forecast-Claude-Numbers-Base-Full": "counts-base-isolated-task-Free",
}
# File-level provenance carried over from the loaders to every row.
FILE_COLUMNS = ["source", "setting", "forecast_date", "forecast_file", "run_id",
                "file_version", "selection_time", "selected", "selection_reason"]
COLUMNS = [
    "source", "experiment", "setting", "family", "prompt_task", "online",
    "forecast_date", "anchor_date", "metric", "horizon", "interval_start",
    "horizon_date", "interval_days", "days_from_anchor", "forecast_file", "run_id",
    "file_version", "selection_time", "selected", "selection_reason",
    *QUANTILES, "observed_new", "constant_new", "trend_new", "wis_status",
    *SCORE_COLUMNS,
]


def warn(message: str) -> None:
    print(f"WARNING: {message}")


def load_base_forecasts() -> pd.DataFrame:
    """The Base prompt clones' isolated number forecasts from their fork date
    on. A clone that is missing is skipped with a warning."""
    frames = []
    for repo, setting in BASE_SETTINGS.items():
        number_dir = vf.DATA_ROOT / repo / "forecasts" / "numbers"
        files = sorted(number_dir.glob("*.csv"))
        if not files:
            warn(f"no forecasts in {repo}/forecasts/numbers, {setting} left out")
        for path in files:
            frame = pd.read_csv(path)
            frame["setting"] = setting
            frame["source"] = "Claude"
            frame["forecast_file"] = str(path.relative_to(vf.DATA_ROOT))
            frames.append(frame)
    if not frames:
        return pd.DataFrame()
    base = vf.clean_forecasts(pd.concat(frames, ignore_index=True))
    return base[base["forecast_date"].ge(BASE_START_DATE)].assign(
        experiment="baseline_in_prompt")


def load_claude_candidates() -> pd.DataFrame:
    """Every Claude output: the regular settings and the Base prompt clones."""
    frames = [vf.load_claude_forecasts().assign(experiment="main"), load_base_forecasts()]
    return select_forecast_outputs(
        pd.concat([f for f in frames if not f.empty], ignore_index=True))


def load_codex_candidates() -> pd.DataFrame:
    codex = vf.load_source_forecasts("Codex", select=False).assign(experiment="main")
    # The loader keeps paths relative to the Codex clone; make them relative to
    # the parent folder like Claude's.
    codex["forecast_file"] = vf.CODEX_REPO.name + "/" + codex["forecast_file"]
    return codex


LOADERS = {"Claude": load_claude_candidates, "Codex": load_codex_candidates}


def wis_components(d: pd.DataFrame) -> pd.DataFrame:
    """Additive WIS components; NaN wherever ``vf.wis_two_intervals`` is."""
    y, m = d["observed_new"], d["median"]
    lo50, hi50, lo90, hi90 = d["lo50"], d["hi50"], d["lo90"], d["hi90"]
    valid = (d[["observed_new", *QUANTILES]].notna().all(axis=1)
             & (lo50 <= hi50) & (lo90 <= hi90))
    # Interval weight alpha/2 times its penalty 2/alpha leaves weight 1.
    parts = pd.DataFrame({
        "wis_dispersion": 0.25 * (hi50 - lo50) + 0.05 * (hi90 - lo90),
        "wis_overprediction": (0.5 * (m - y).clip(lower=0)
                               + (lo50 - y).clip(lower=0) + (lo90 - y).clip(lower=0)),
        "wis_underprediction": (0.5 * (y - m).clip(lower=0)
                                + (y - hi50).clip(lower=0) + (y - hi90).clip(lower=0)),
    }, index=d.index) / 2.5
    return parts.where(valid)


def wis_status(d: pd.DataFrame, last_observed: dict[str, pd.Timestamp]) -> pd.Series:
    quantiles_missing = d[QUANTILES].isna().any(axis=1)
    invalid = ~quantiles_missing & ((d["lo50"] > d["hi50"]) | (d["lo90"] > d["hi90"]))
    pending = d["horizon_date"] > d["metric"].map(last_observed)
    return pd.Series(np.select(
        [quantiles_missing, invalid, pending, d["observed_new"].isna()],
        ["missing_quantiles", "invalid_interval", "pending", "no_observation"],
        default="scored"), index=d.index)


def add_wis(data: pd.DataFrame, obs: dict[str, pd.Series]) -> pd.DataFrame:
    """WIS, its components, absolute error, coverage and ``wis_status`` of rows
    holding QUANTILES, ``observed_new``, ``metric`` and ``horizon_date``. The
    scores are NaN wherever the WIS is."""
    d = data.copy()
    y = d["observed_new"]
    d["wis"] = [vf.wis_two_intervals(*row) for row in zip(y, *(d[q] for q in QUANTILES))]
    d = d.join(wis_components(d))
    total = d[["wis_dispersion", "wis_overprediction", "wis_underprediction"]].sum(
        axis=1, min_count=3)
    if not np.allclose(total, d["wis"], equal_nan=True):
        raise AssertionError("WIS components do not add up to visualize_forecasts' WIS")

    d["abs_error"] = (d["median"] - y).abs()
    d["covered_50"] = ((d["lo50"] <= y) & (y <= d["hi50"])).astype(float)
    d["covered_90"] = ((d["lo90"] <= y) & (y <= d["hi90"])).astype(float)
    interval_scores = ["abs_error", "covered_50", "covered_90"]
    d[interval_scores] = d[interval_scores].where(d["wis"].notna())
    d["wis_status"] = wis_status(
        d, {metric: series.index.max() for metric, series in obs.items()})
    return d


def score(candidates: pd.DataFrame, obs: dict[str, pd.Series]) -> pd.DataFrame:
    data = vf.augment_with_truth_and_baseline(candidates, obs)
    data = data.rename(columns={"actual_new": "observed_new"})
    files = candidates[[c for c in [*FILE_COLUMNS, "experiment"] if c in candidates]]
    data = data.merge(files.drop_duplicates(), how="left", validate="many_to_one",
                      on=["setting", "forecast_date", "forecast_file"])

    # augment chains each file/metric path in days_from_anchor order.
    path = ["source", "forecast_file", "setting", "forecast_date", "anchor_date", "metric"]
    data["interval_start"] = (data.groupby(path, sort=False)["horizon_date"].shift()
                              .fillna(data["anchor_date"]))
    data["interval_days"] = (data["horizon_date"] - data["interval_start"]).dt.days

    data = add_wis(data, obs)
    y = data["observed_new"]
    for key in ("constant", "trend"):
        data[f"{key}_wis"] = (data[f"{key}_new"] - y).abs().where(data["wis"].notna())

    data["family"] = data["setting"].map(vf.setting_family)
    data["prompt_task"] = data["setting"].map(vf.setting_task)
    data["online"] = data["setting"].map(vf.setting_is_full)
    return data.reindex(columns=COLUMNS)


def main() -> None:
    obs = vf.load_observations()
    table = pd.concat([score(LOADERS[source](), obs) for source in SOURCES], ignore_index=True)
    table = table.sort_values(["source", "experiment", "setting", "forecast_date",
                               "forecast_file", "metric", "days_from_anchor"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / "forecast_wis.csv", index=False)
    print(f"Saved {(OUT_DIR / 'forecast_wis.csv').relative_to(config.ROOT)} ({len(table):,} rows)")


if __name__ == "__main__":
    main()
