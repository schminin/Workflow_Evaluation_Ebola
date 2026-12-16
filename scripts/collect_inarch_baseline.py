"""INARCH baselines for every forecast target, with their WIS.

The baselines follow the INARCH model of ForecastBaselines.jl
(``src/INARCH.jl``, ``INARCHModel``) without its seasonality term (s = 0), in
its two variants: Poisson (the package default, ``nb = false``) and negative
binomial (``nb = true``), with an autoregressive order p calibrated per variant
and metric (below). For the daily new counts ``Y_t``

    lambda_t = beta0 + sum_i alpha_i Y_{t-i}
    Y_t ~ Poisson(lambda_t)  or  NegativeBinomial(phi, phi / (phi + lambda_t)),

the negative binomial having mean lambda_t and variance lambda_t (1 +
lambda_t / phi). Both are fitted by maximum likelihood from the package's
starting values ``[mean(Y)/2, 0.5/p, (3 for phi)]`` (beta0 > 0, alpha_i in
[0, 1], sum alpha <= 1 and phi > 0, as ``inarchTF``) with Nelder-Mead in the
adaptive form Optim.jl uses by default, stopping once the function values of
its simplex agree (FATOL). Unlike Optim's default 1,000 iterations it may run
up to MAXITER, so the higher orders reach their optimum; the plain form stalls
there well short of it. Prediction intervals come, as in ``interval_forecast`` with
``ModelTrajectoryInterval``, from simulated trajectories: each day's count is
drawn from its intensity, which then feeds the next day's.

The model is fitted per metric and forecast anchor to the daily counts from the
first report up to the forecaster's data cutoff (the anchor; reports after it
are never read). Daily counts are the differences of the cumulative series,
linearly interpolated over unreported days and rounded to whole counts. One set
of N_TRAJECTORIES trajectories per anchor is simulated from the last report up
to the furthest target, and each target's count is the sum of a trajectory's
days in its interval ``interval_start -> horizon_date``; the 19 quantile
columns of the forecast files are taken over the trajectories.

The targets, the observed counts, WIS and output columns are those of
collect_persistence_baseline (method "inarch" or "inarch_nb"), plus the fitted
parameters: beta0, each lag weight alpha_1..alpha_p and their sum alpha_sum,
phi (infinite for Poisson) and whether the fit converged. A fit that did not
converge gets no forecast: its targets are left unscored with wis_status
"not_converged". Trajectories are seeded per metric and anchor, so reruns are
identical.

The targets are those of collect_persistence_baseline: the forecasts' targets
at collect_forecast_wis' EVALUATED_HORIZONS (+1).

Calibration of p: for each variant and metric, every order in P_CANDIDATES is
fitted (by the same maximum likelihood) at daily cutoffs from
CALIBRATION_FIRST_ORIGIN on, and forecasts the next CALIBRATION_WINDOWS 7-day
window, like the +1 target, if it ends by CALIBRATION_END (2026-07-25, the
earliest forecast anchor, so no calibration window overlaps a scored target). The
windows of consecutive cutoffs overlap by six days, so they are not independent
tests, but no single week decides the order. Only
reports up to that date are read: fits use the reports up to their cutoff, the
observed window counts (as for the forecasts: the cumulative count at the
window's end minus that at its start, on exact report dates) those up to the
window's end. The order with the lowest mean WIS over the windows that every
order forecast (all its fits converged, the count observed) is used for that
variant and metric; ties go to the lower order. An order that scored no window
at all is left out of the comparison; if no window is left to
compare, the calibration stops with an error. The scores of every order are
saved with the calibration.

Run: python scripts/collect_inarch_baseline.py   (about 30 minutes)
Output: results/baselines/inarch_baseline.csv (Poisson)
        results/baselines/inarch_nb_baseline.csv (negative binomial)
        results/baselines/inarch_p_calibration.csv (mean WIS of each order)
"""
from __future__ import annotations


import numpy as np
import pandas as pd
from scipy import optimize, stats

import collect_forecast_wis as cfw
import collect_persistence_baseline as pb
import config
import visualize_forecasts as vf

OUT_PATH = config.RESULTS / "baselines" / "inarch_baseline.csv"
NB_OUT_PATH = OUT_PATH.with_name("inarch_nb_baseline.csv")
# Variant -> (negative binomial?, method label, table).
VARIANTS = {
    "poisson": (False, "inarch", OUT_PATH),
    "nb": (True, "inarch_nb", NB_OUT_PATH),
}
INARCH_P = 3                   # order when none is calibrated (package default: 1)
CALIBRATION_PATH = OUT_PATH.with_name("inarch_p_calibration.csv")
CALIBRATION_END = pd.Timestamp("2026-07-25")      # earliest forecast anchor; no later report is read
CALIBRATION_FIRST_ORIGIN = pd.Timestamp("2026-06-14")   # a Sunday, a month of data in
CALIBRATION_WINDOWS = 1        # 7-day windows forecast from each cutoff (+1 only)
WINDOW_DAYS = 7
CALIBRATION_STEP_DAYS = 1      # days between calibration cutoffs
P_CANDIDATES = tuple(range(1, 16))
MAXITER = 50_000               # Nelder-Mead iterations (Optim.jl's default: 1,000)
FATOL = 1e-8                   # spread of the simplex's function values at the stop
INARCH_NB = False              # default distribution of the functions below: Poisson
N_TRAJECTORIES = 10_000
MIN_DAYS = 14                  # fewer daily counts before the anchor: no baseline
SCORE_COLUMNS = ["observed_new", "wis_status", "wis", "wis_dispersion",
                 "wis_overprediction", "wis_underprediction", "abs_error", "covered_50",
                 "covered_90"]


def parameter_columns(p: int = INARCH_P) -> list[str]:
    """The fitted parameters: the order p, intercept, each lag weight
    alpha_1..alpha_p (up to the largest order used), their sum (alpha_sum; 1 is
    the stationarity bound), phi (infinite for Poisson), whether the fit
    converged and the number of daily counts fitted."""
    return ["p", "beta0", *(f"alpha_{i}" for i in range(1, p + 1)), "alpha_sum", "phi",
            "converged", "n_days"]


def columns(p: int = INARCH_P) -> list[str]:
    return [*pb.TARGET_KEYS, "last_report", "window_days", "walk_days", "method",
            *parameter_columns(p), *pb.QUANTILE_LEVELS, *SCORE_COLUMNS]


def daily_counts(series: pd.Series, cutoff: pd.Timestamp) -> pd.Series:
    """Whole daily new counts from the first report to the last report on or
    before ``cutoff``: the cumulative series is interpolated linearly over
    unreported days and rounded before differencing, so the counts add up to
    the reported totals. A date reported twice keeps its last value."""
    history = series[series.index <= cutoff]
    history = history[~history.index.duplicated(keep="last")].sort_index()
    if len(history) < 2:
        return pd.Series(dtype=float)
    days = pd.date_range(history.index[0], history.index[-1])
    cumulative = history.reindex(days).interpolate("time").round()
    return cumulative.diff().iloc[1:].clip(lower=0)


def unpack(theta: np.ndarray, p: int, nb: bool) -> tuple[float, np.ndarray, float]:
    return float(theta[0]), np.asarray(theta[1:1 + p], float), (float(theta[1 + p]) if nb
                                                                else np.inf)


def negative_log_likelihood(theta: np.ndarray, x: np.ndarray, p: int = INARCH_P,
                            nb: bool = INARCH_NB) -> float:
    """``inarchTF`` without seasonality: the negative log-likelihood of
    ``x[p:]`` given the previous ``p`` counts, infinite outside the
    constraints."""
    beta0, alpha, phi = unpack(theta, p, nb)
    if beta0 <= 0 or (alpha < 0).any() or (alpha > 1).any() or alpha.sum() > 1 or phi <= 0:
        return np.inf
    lam = np.full(len(x) - p, beta0)
    for i in range(1, p + 1):
        lam += alpha[i - 1] * x[p - i:len(x) - i]
    y = x[p:]
    if nb:
        prob = phi / (phi + lam)
        if not ((0 < prob) & (prob < 1)).all():
            return np.inf
        return float(-stats.nbinom.logpmf(y, phi, prob).sum())
    return float(-stats.poisson.logpmf(y, lam).sum())


def fit_inarch(x: np.ndarray, p: int = INARCH_P,
               nb: bool = INARCH_NB) -> tuple[float, np.ndarray, float, bool]:
    """``fit_baseline`` for an INARCHModel(p, s=0): adaptive Nelder-Mead (as
    Optim.jl's default) from the package's starting values, stopping on the
    function values only. Returns (beta0, alpha, phi, converged)."""
    inits = [x.mean() / 2, *([0.5 / p] * p), *([3.0] if nb else [])]
    result = optimize.minimize(negative_log_likelihood, inits, args=(x, p, nb),
                               method="Nelder-Mead",
                               options=dict(maxiter=MAXITER, xatol=np.inf, fatol=FATOL,
                                            adaptive=True))
    beta0, alpha, phi = unpack(result.x, p, nb)
    return beta0, alpha, phi, bool(result.success)


def simulate(beta0: float, alpha: np.ndarray, phi: float, history: np.ndarray, days: int,
             rng: np.random.Generator, n: int = N_TRAJECTORIES) -> np.ndarray:
    """``interval_forecast`` trajectories: ``n`` x ``days`` simulated daily
    counts after ``history``, each day drawn from its intensity, which uses the
    simulated counts of the previous days."""
    p = len(alpha)
    paths = np.zeros((n, p + days))
    paths[:, :p] = history[-p:]
    for t in range(p, p + days):
        lam = beta0 + sum(alpha[i] * paths[:, t - 1 - i] for i in range(p))
        lam = np.minimum(lam, 1e16)
        if np.isfinite(phi):
            paths[:, t] = rng.negative_binomial(phi, phi / (phi + lam))
        else:
            paths[:, t] = rng.poisson(lam)
    return paths[:, p:]


def anchor_seed(metric: str, anchor: pd.Timestamp) -> list[int]:
    return [vf.METRICS.index(metric), anchor.toordinal()]


def calibration_targets(series: pd.Series) -> pd.DataFrame:
    """The calibration windows of one metric: from each daily cutoff, the next
    CALIBRATION_WINDOWS 7-day windows ending by CALIBRATION_END, with the count
    observed in each (NaN when a window end is not reported)."""
    series = series[series.index <= CALIBRATION_END]
    origins = pd.date_range(CALIBRATION_FIRST_ORIGIN,
                            CALIBRATION_END - pd.Timedelta(days=WINDOW_DAYS),
                            freq=f"{CALIBRATION_STEP_DAYS}D")
    rows = []
    for origin in origins:
        for k in range(1, CALIBRATION_WINDOWS + 1):
            start = origin + pd.Timedelta(days=WINDOW_DAYS * (k - 1))
            end = origin + pd.Timedelta(days=WINDOW_DAYS * k)
            if end > CALIBRATION_END:
                break
            observed = vf.observed_exact(series, end) - vf.observed_exact(series, start)
            rows.append(dict(origin=origin, window=k, start=start, end=end,
                             observed=observed))
    return pd.DataFrame(rows)


def calibration_scores(obs: dict[str, pd.Series], nb: bool = INARCH_NB,
                       orders=P_CANDIDATES) -> pd.DataFrame:
    """WIS of every order at every calibration window, one row each, with
    whether the fit converged. Fits read reports up to their cutoff only."""
    levels = [0.05, 0.25, 0.5, 0.75, 0.95]          # lo90, lo50, median, hi50, hi90
    rows = []
    for metric in vf.METRICS:
        series = obs[metric][obs[metric].index <= CALIBRATION_END]
        windows = calibration_targets(series)
        for origin, group in windows.groupby("origin"):
            x = daily_counts(series, origin)
            if len(x) < MIN_DAYS:
                continue
            horizon = int((group["end"].max() - x.index[-1]).days)
            for order in orders:
                beta0, alpha, phi, converged = fit_inarch(x.to_numpy(), p=order, nb=nb)
                paths = (simulate(beta0, alpha, phi, x.to_numpy(), horizon,
                                  np.random.default_rng(anchor_seed(metric, origin)))
                         if converged else None)
                for w in group.itertuples(index=False):
                    wis = np.nan
                    if paths is not None and np.isfinite(w.observed):
                        first = (w.start - x.index[-1]).days
                        last = (w.end - x.index[-1]).days
                        lo90, lo50, median, hi50, hi90 = np.quantile(
                            paths[:, max(first, 0):last].sum(axis=1), levels)
                        wis = vf.wis_two_intervals(w.observed, median, lo50, hi50, lo90, hi90)
                    rows.append(dict(metric=metric, p=order, origin=origin, window=w.window,
                                     end=w.end, observed=w.observed, converged=converged,
                                     wis=wis))
    return pd.DataFrame(rows)


def select_orders(scores: pd.DataFrame) -> tuple[pd.DataFrame, dict[tuple[str, str], int]]:
    """Per variant and metric, the mean WIS of each order over the windows that
    every order scored, and the order with the lowest (ties: the lower order).
    Returns the summary (one row per variant, metric and order) and the chosen
    orders."""
    summaries, orders = [], {}
    for (variant, metric), group in scores.groupby(["variant", "metric"]):
        scored = group[group["wis"].notna()]
        # An order without a single scored window would leave nothing to compare.
        silent = sorted(set(group["p"]) - set(scored["p"]))
        if silent:
            print(f"WARNING: {variant} {metric}: order(s) {silent} scored no calibration "
                  "window and are left out")
        n_orders = scored["p"].nunique()
        common = scored.groupby(["origin", "window"])["p"].transform("nunique").eq(n_orders)
        if not common.any():
            raise ValueError(f"{variant} {metric}: no calibration window was scored by "
                             "every order, so the orders cannot be compared")
        summary = (group.groupby("p")
                        .agg(n_windows=("wis", "size"),
                             unconverged=("converged", lambda c: int((~c.astype(bool)).sum())))
                        .join(scored[common].groupby("p")["wis"]
                                            .agg(mean_wis="mean", n_compared="size"))
                        .reset_index())
        best = summary.sort_values(["mean_wis", "p"]).iloc[0]["p"]
        orders[(variant, metric)] = int(best)
        summaries.append(summary.assign(variant=variant, metric=metric,
                                        chosen=summary["p"].eq(best)))
    summary = pd.concat(summaries, ignore_index=True)
    return summary[["variant", "metric", "p", "mean_wis", "n_compared", "n_windows",
                    "unconverged", "chosen"]], orders


def order_of(p: int | dict[str, int], metric: str) -> int:
    return p[metric] if isinstance(p, dict) else p


def baselines(targets: pd.DataFrame, obs: dict[str, pd.Series],
              nb: bool = INARCH_NB, p: int | dict[str, int] = INARCH_P) -> pd.DataFrame:
    """One INARCH fit and one trajectory set per metric and anchor; one row per
    distinct metric, anchor and interval. ``nb`` selects the negative-binomial
    variant; ``p`` is the order, or one per metric."""
    method = "inarch_nb" if nb else "inarch"
    rows = []
    distinct = targets.drop_duplicates(pb.BASELINE_KEYS)
    for (metric, anchor), group in distinct.groupby(["metric", "anchor_date"]):
        order = order_of(p, metric)
        x = daily_counts(obs[metric], anchor)
        reports = obs[metric].index
        last_report = reports[reports <= anchor].max()
        fit, paths = None, None
        if len(x) >= MIN_DAYS:
            beta0, alpha, phi, converged = fit_inarch(x.to_numpy(), p=order, nb=nb)
            horizon = int((group["horizon_date"].max() - x.index[-1]).days)
            # A fit stopped short of the optimum gets no forecast (status
            # not_converged), so it never enters a score or figure.
            if converged and horizon > 0:
                paths = simulate(beta0, alpha, phi, x.to_numpy(), horizon,
                                 np.random.default_rng(anchor_seed(metric, anchor)))
            fit = dict(p=order, beta0=beta0,
                       **{f"alpha_{i}": float(a) for i, a in enumerate(alpha, start=1)},
                       alpha_sum=float(alpha.sum()), phi=phi, converged=converged,
                       n_days=len(x))
        for t in group.itertuples(index=False):
            window_days = (t.horizon_date - t.interval_start).days
            walk_days = (t.horizon_date - t.anchor_date).days
            row = {**{k: getattr(t, k) for k in pb.BASELINE_KEYS},
                   "last_report": last_report, "window_days": window_days,
                   "walk_days": walk_days}
            if fit is None or window_days < 1 or walk_days < 1:
                rows.append({**row, "method": "none",
                             **dict.fromkeys(pb.QUANTILE_LEVELS, np.nan)})
                continue
            if paths is None:                     # not converged (or nothing to forecast)
                rows.append({**row, "method": method, **fit,
                             **dict.fromkeys(pb.QUANTILE_LEVELS, np.nan)})
                continue
            # Simulated day k (1-based) is x.index[-1] + k days.
            first = (t.interval_start - x.index[-1]).days      # days not in the interval
            last = (t.horizon_date - x.index[-1]).days
            totals = paths[:, max(first, 0):last].sum(axis=1)
            quantiles = np.quantile(totals, list(pb.QUANTILE_LEVELS.values()))
            rows.append({**row, "method": method, **fit,
                         **dict(zip(pb.QUANTILE_LEVELS, quantiles))})
    return pd.DataFrame(rows)


def build(targets: pd.DataFrame, obs: dict[str, pd.Series],
          nb: bool = INARCH_NB, p: int | dict[str, int] = INARCH_P) -> pd.DataFrame:
    """The INARCH baseline of every target (TARGET_KEYS and ``observed_new``), scored."""
    if targets.duplicated(pb.TARGET_KEYS).any():
        raise ValueError("A forecast target has two different observed counts")
    table = targets.merge(baselines(targets, obs, nb, p), on=pb.BASELINE_KEYS, how="left",
                          validate="many_to_one")
    table = cfw.add_wis(table, obs)
    table.loc[table["method"].eq("none"), "wis_status"] = "no_baseline"
    table.loc[table["converged"].eq(False), "wis_status"] = "not_converged"
    largest = max(p.values()) if isinstance(p, dict) else p
    return (table.reindex(columns=columns(largest))
                 .sort_values(["metric", "forecast_date", "anchor_date", "horizon_date"]))


def main() -> None:
    obs = vf.load_observations()
    targets = pb.forecast_targets(obs)
    scores = pd.concat([calibration_scores(obs, nb).assign(variant=variant)
                        for variant, (nb, _, _) in VARIANTS.items()], ignore_index=True)
    summary, orders = select_orders(scores)
    CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(CALIBRATION_PATH, index=False)
    print("Chosen order p:", {f"{v} {m}": p for (v, m), p in orders.items()})
    for variant, (nb, _, out) in VARIANTS.items():
        table = build(targets, obs, nb, {m: orders[(variant, m)] for m in vf.METRICS})
        table.to_csv(out, index=False)
        print(f"Saved {out.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
