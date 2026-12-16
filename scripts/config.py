"""Paths and the last forecast date, shared by every script.

The forecast and data repositories are expected next to this folder (see README).
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]   # this folder
DATA_ROOT = ROOT.parent                      # the forecast and data repositories
INPUTS = ROOT / "data"                       # inputs that are not in those repositories
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"                # the paper figures, named as in the paper

# The figures are frozen at these dates: forecasts and agent runs dated after
# LAST_FORECAST_DATE and observations after LAST_OBSERVATION_DATE are ignored
# (targets after it stay unscored).
LAST_FORECAST_DATE = pd.Timestamp("2026-12-02")
LAST_OBSERVATION_DATE = pd.Timestamp("2026-12-13")
# The observations are read from this commit of Ebola-Data-Claude, so later
# corrections of past values do not change the figures either (None: read the
# checked-out file).
OBSERVATIONS_COMMIT = "59c09bfebc89eee033dbb9b0e26d26014423b452"


def up_to_last_date(dates) -> pd.Series:
    """Mask of dates on or before LAST_FORECAST_DATE."""
    return pd.to_datetime(pd.Series(dates), errors="coerce").le(LAST_FORECAST_DATE).to_numpy()
