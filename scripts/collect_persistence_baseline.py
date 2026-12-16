"""Probabilistic persistence baseline for every forecast target, with its WIS.

The baseline follows the persistence baseline of BVDOutbreakSize
(``scripts/score_releases.jl``, ``baseline_draws`` and
``_window_total_steps`` at commit ce75445; methods page, "Forecast scoring
against a persistence baseline"), itself after the COVID-19 Forecast Hub
baseline: a zero-drift random walk on the quantity being forecast, iterated
day by day to the target, with its steps drawn from the series' own history.

The targets are every (forecast date, anchor, metric, horizon) the forecasts
collected by collect_forecast_wis cover at its EVALUATED_HORIZONS (+1), Claude
(Base prompt clones included) and Codex, superseded outputs included. Each is
the count in the interval ``anchor -> horizon_date``, h days long. The history
window and the walk both have that length, however far ahead the target lies:
``window = walk = h = horizon_date - anchor_date`` (``days_from_anchor``), as
BVDOutbreakSize's horizon. With ``C(t)`` the cumulative count at the last
report on or before ``t`` (0 before the first report) and
``T_w(t) = max(C(t) - C(t - w), 0)`` the count over the w days ending at t:

* centre: ``T_window(anchor)``, the count over the window-long stretch ending
  at the anchor;
* steps: for each pair of consecutive reports ``t_{i-1} < t_i <= anchor``
  whose window lies inside the series, ``(T_window(t_i) - T_window(t_{i-1}))
  / sqrt(t_i - t_{i-1})``, a one-day step of the window total. The steps are
  entered with both signs;
* draws: centre plus the sum of ``walk`` steps sampled with replacement,
  floored at zero. With fewer than three steps, Poisson draws around the
  centre instead.

The anchor is the data cutoff the forecaster declared, and the baseline reads
only reports on or before it: centre, steps and coverage alike. Settings of
one round that declared different anchors therefore get different baselines,
each from its own cutoff. ``last_report`` is the last report the baseline
used (the anchor itself, unless that day was not reported).

The draws are therefore a forecast of the count from the anchor to the target
date, which is the target only for intervals that start at the anchor (+1);
``build`` refuses any other. No baseline is drawn (``no_baseline``, with a
warning) when the window ending at the anchor starts before the first report,
or when a malformed forecast's target does not end after its anchor.

Differences from BVDOutbreakSize: the history is the current DRC series up to
the anchor, as for visualize_forecasts' baselines, rather than the data
vintage of the forecast date; there are no harmonisation-break corrections;
the quantiles are taken from the draws and scored with the WIS of
collect_forecast_wis against the same observed counts as the forecasts.
Draws are seeded from the metric, anchor and interval, so reruns and targets
shared by several forecasts get identical values.

Run: python scripts/collect_persistence_baseline.py
Output: results/baselines/persistence_baseline.csv
"""
from __future__ import annotations


import numpy as np
import pandas as pd

import collect_forecast_wis as cfw
import config
import visualize_forecasts as vf

OUT_PATH = config.RESULTS / "baselines" / "persistence_baseline.csv"
N_DRAWS = 10_000
MIN_STEPS = 3                  # fewer past steps: Poisson around the centre
# The quantile columns of the forecast files: loNN/hiNN bound the central NN%.
QUANTILE_LEVELS = {
    **{f"lo{p}": (100 - p) / 200 for p in range(90, 0, -10)},
    "median": 0.5,
    **{f"hi{p}": (100 + p) / 200 for p in range(10, 100, 10)},
}
TARGET_KEYS = ["forecast_date", "anchor_date", "metric", "horizon", "interval_start",
               "horizon_date"]
BASELINE_KEYS = ["metric", "anchor_date", "interval_start", "horizon_date"]
COLUMNS = [
    *TARGET_KEYS, "last_report", "window_days", "walk_days", "method", "centre", "n_steps",
    *QUANTILE_LEVELS, "observed_new", "wis_status", "wis", "wis_dispersion",
    "wis_overprediction", "wis_underprediction", "abs_error", "covered_50",
    "covered_90",
]


def cum_at(series: pd.Series, dates) -> np.ndarray:
    """Cumulative count at the last report on or before each date, held between
    reports; 0 before the first report."""
    index = series.index.searchsorted(pd.DatetimeIndex(dates), side="right")
    return np.r_[0.0, series.to_numpy(float)][index]


def window_total(series: pd.Series, dates, days: int) -> np.ndarray:
    """Count over the ``days`` days ending at each date, floored at zero."""
    dates = pd.DatetimeIndex(dates)
    return np.maximum(cum_at(series, dates) - cum_at(series, dates - pd.Timedelta(days=days)),
                      0.0)


def window_steps(series: pd.Series, anchor: pd.Timestamp, days: int) -> np.ndarray:
    """One-day steps of the ``days``-day window total between consecutive
    reports up to ``anchor``. Reports whose window opens before the first
    report are skipped: their total would be the whole cumulative count. A
    date reported twice counts once, with its last value (as ``cum_at``)."""
    dates = series.index[series.index <= anchor].unique()
    dates = dates[dates - pd.Timedelta(days=days) >= series.index[0]]
    totals = window_total(series, dates, days)
    gaps = np.diff(dates.to_numpy()) / np.timedelta64(1, "D")
    return np.diff(totals) / np.sqrt(gaps)


def baseline_draws(series: pd.Series, anchor: pd.Timestamp, window_days: int,
                   walk_days: int, rng: np.random.Generator,
                   n: int = N_DRAWS) -> tuple[np.ndarray, str, float, int]:
    """``(draws, method, centre, n_steps)`` of the target ``window_days`` long
    and ending ``walk_days`` after ``anchor``, from reports up to the anchor
    only. No draws (method "none") when the centre's window is not covered, or
    when the target does not end after the anchor (a malformed forecast)."""
    # Nothing after the forecaster's data cutoff is read below this line.
    history = series[series.index <= anchor]
    if (window_days < 1 or walk_days < 1 or history.empty
            or anchor - pd.Timedelta(days=window_days) < history.index[0]):
        return np.array([]), "none", np.nan, 0
    centre = float(window_total(history, [anchor], window_days)[0])
    steps = window_steps(history, anchor, window_days)
    if len(steps) < MIN_STEPS:
        return rng.poisson(centre, n).astype(float), "poisson", centre, len(steps)
    pool = np.concatenate([steps, -steps])
    walk = rng.choice(pool, size=(n, walk_days)).sum(axis=1)
    return np.maximum(centre + walk, 0.0), "random_walk", centre, len(steps)


def target_seed(target) -> list[int]:
    """A stable seed per metric, anchor and interval (``hash`` of a str is not
    stable across interpreter runs)."""
    return [vf.METRICS.index(target.metric), target.anchor_date.toordinal(),
            target.interval_start.toordinal(), target.horizon_date.toordinal()]


def baselines(targets: pd.DataFrame, obs: dict[str, pd.Series]) -> pd.DataFrame:
    """One baseline row per distinct metric, anchor and interval."""
    rows = []
    for t in targets.drop_duplicates(BASELINE_KEYS).itertuples(index=False):
        # The history window is as long as the walk to the target, at any horizon.
        window_days = walk_days = (t.horizon_date - t.anchor_date).days
        draws, method, centre, n_steps = baseline_draws(
            obs[t.metric], t.anchor_date, window_days, walk_days,
            np.random.default_rng(target_seed(t)))
        quantiles = (np.quantile(draws, list(QUANTILE_LEVELS.values())) if len(draws)
                     else np.full(len(QUANTILE_LEVELS), np.nan))
        reports = obs[t.metric].index
        rows.append({**{k: getattr(t, k) for k in BASELINE_KEYS},
                     "last_report": reports[reports <= t.anchor_date].max(),
                     "window_days": window_days, "walk_days": walk_days, "method": method,
                     "centre": centre, "n_steps": n_steps,
                     **dict(zip(QUANTILE_LEVELS, quantiles))})
    return pd.DataFrame(rows)


def forecast_targets(obs: dict[str, pd.Series]) -> pd.DataFrame:
    """Every target of the forecasts collect_forecast_wis loads at its
    EVALUATED_HORIZONS, with its observed count."""
    scored = pd.concat([cfw.score(cfw.LOADERS[source](), obs) for source in cfw.SOURCES],
                       ignore_index=True)
    scored = scored[scored["horizon"].isin(cfw.EVALUATED_HORIZONS)]
    return scored[TARGET_KEYS + ["observed_new"]].drop_duplicates()


def build(targets: pd.DataFrame, obs: dict[str, pd.Series]) -> pd.DataFrame:
    """The baseline of every target (TARGET_KEYS and ``observed_new``), scored."""
    if targets.duplicated(TARGET_KEYS).any():
        raise ValueError("A forecast target has two different observed counts")
    if targets["interval_start"].ne(targets["anchor_date"]).any():
        raise ValueError("The baseline forecasts the count from the anchor to the target "
                         "date; a target interval that starts later (+2..+4) is not that")
    table = targets.merge(baselines(targets, obs), on=BASELINE_KEYS, how="left",
                          validate="many_to_one")
    table = cfw.add_wis(table, obs)
    table.loc[table["method"].eq("none"), "wis_status"] = "no_baseline"
    return (table.reindex(columns=COLUMNS)
                 .sort_values(["metric", "forecast_date", "anchor_date", "horizon_date"]))


def main() -> None:
    obs = vf.load_observations()
    table = build(forecast_targets(obs), obs)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_PATH, index=False)
    print(f"Saved {OUT_PATH.relative_to(config.ROOT)} ({len(table)} forecast targets)")


if __name__ == "__main__":
    main()
