"""Gamma/log-link companions to the additive source and method associations.

The response is original-scale +1 interval-new WIS. Each binary label is fitted
separately with date, recorded model and exact-setting fixed effects. Dates get
equal total weight. Exponentiated coefficients compare expected arithmetic mean
WIS with the label present versus absent, conditional on those controls.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


ADJUSTMENT = (
    "Gamma GLM with log link; date + model + exact setting fixed effects; "
    "dates equally weighted; one label at a time"
)


def fit_gamma_log(frame: pd.DataFrame, evidence: str) -> dict:
    """Fit one weighted Gamma GLM, explicitly reporting unidentified/failed fits.

    Missing WIS is omitted just as in the additive model. Nonpositive or
    infinite scores raise an error: silently excluding them or adding an offset
    would change the estimand/cohort. Redundant dummy columns are removed by
    SVD, preserving their column space and the coefficient of the indicator.
    Dispersion is fixed at one during estimation; it does not affect the mean
    coefficients. No model-based confidence intervals are calculated.
    """
    import statsmodels.api as sm

    available = frame.loc[frame["wis"].notna()]
    result = dict(status="not_identifiable", log_ratio=np.nan, ratio=np.nan,
                  n=len(available), design_rank=0, iterations=0,
                  weighted_deviance=np.nan, max_score_gradient=np.nan)
    y = available["wis"].to_numpy(dtype=float)
    if not np.all(np.isfinite(y) & (y > 0)):
        raise ValueError("Gamma/log WIS requires finite, strictly positive scores; no offset or exclusions applied")
    if available.empty or available[evidence].nunique() < 2:
        return result
    if not available[evidence].isin([False, True, 0, 1]).all():
        raise ValueError("The source/method indicator must be binary")
    z = available[evidence].to_numpy(dtype=float)
    controls = pd.get_dummies(
        available[["forecast_date", "model", "setting"]].astype(str),
        dtype=float,
    ).to_numpy()
    weights = 1 / available.groupby("forecast_date")["forecast_date"].transform("size").to_numpy()
    root = np.sqrt(weights)
    u, singular, _ = np.linalg.svd(controls * root[:, None], full_matrices=False)
    tolerance = max(controls.shape) * np.finfo(float).eps * singular[0]
    basis = u[:, singular > tolerance]
    residual = z * root - basis @ (basis.T @ (z * root))
    if residual @ residual <= 1e-10 * max(1, len(available)):
        return result
    design = np.column_stack((basis / root[:, None], z))
    result["design_rank"] = design.shape[1]
    model = sm.GLM(y, design, family=sm.families.Gamma(sm.families.links.Log()),
                   var_weights=weights)
    try:
        with warnings.catch_warnings():
            # Synthetic exact fits can raise this warning; identifiability is
            # checked above and no covariance estimate is used here.
            warnings.simplefilter("ignore", sm.tools.sm_exceptions.PerfectSeparationWarning)
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                fitted = model.fit(maxiter=200, tol=1e-10, tol_criterion="params", scale=1.0)
                beta = float(fitted.params[-1])
                ratio = float(np.exp(beta))
                gradient = float(np.max(np.abs(model.score(fitted.params, scale=1.0))))
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        return result | dict(status="fit_failed", failure_reason=str(error))
    result.update(iterations=int(fitted.fit_history["iteration"]),
                  weighted_deviance=float(fitted.deviance), max_score_gradient=gradient)
    if not fitted.converged or not np.isfinite(ratio) or ratio <= 0 or gradient > 1e-6:
        return result | dict(status="not_converged")
    return result | dict(status="ok", log_ratio=beta, ratio=ratio)


def associations(features: pd.DataFrame, evidence: str,
                 keys: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summary ratios and an audit of the full and every leave-one-date-out fit.

    Ranges omit unidentified/failed refits, whose statuses and omitted dates are
    retained in the audit. They are sensitivity ranges, not confidence intervals.
    The ``effect`` column is the present/absent mean ratio (null value one).
    """
    summaries, audit = [], []
    for key, population in features.groupby(keys):
        values = key if isinstance(key, tuple) else (key,)
        identity = dict(zip(keys, values))
        available = population.loc[population["wis"].notna()].copy()
        full = fit_gamma_log(available, evidence)
        audit.append(identity | dict(fit="full", omitted_date="") | full)
        dates = sorted(available["forecast_date"].unique())
        loo = []
        for date in dates:
            fitted = fit_gamma_log(available.loc[available["forecast_date"].ne(date)], evidence)
            audit.append(identity | dict(fit="leave_one_date_out", omitted_date=str(date)) | fitted)
            if fitted["status"] == "ok":
                loo.append(fitted["ratio"])
        summaries.append(identity | dict(
            outcome="wis_ratio", effect=full["ratio"], log_ratio=full["log_ratio"],
            percent_reduction=100 * (1 - full["ratio"]), fit_status=full["status"],
            n=len(available), n_dates=len(dates), n_settings=available["setting"].nunique(),
            n_switching_settings=int(available.groupby("setting")[evidence].nunique().eq(2).sum()),
            n_with=int(available[evidence].sum()), n_without=int((~available[evidence]).sum()),
            n_loo_dates=len(loo), n_loo_unavailable=len(dates) - len(loo),
            loo_low=min(loo) if loo else np.nan, loo_high=max(loo) if loo else np.nan,
            all_loo_lower=bool(loo and all(value < 1 for value in loo)),
            adjustment=ADJUSTMENT,
        ))
    return pd.DataFrame(summaries), pd.DataFrame(audit)
