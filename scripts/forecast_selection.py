"""Score-blind selection of one coherent forecast output per setting and date.

Selection is deliberately independent of forecast values and scores.  A forecast
output is a complete CSV (all metrics and horizons), so cases and deaths cannot
be selected from different reruns.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd


VERSION_SUFFIX_RE = re.compile(r"^(?P<base>.+?)(?:_v(?P<version>\d+))?\.csv$")
OUTPUT_KEYS = ["source", "setting", "forecast_date", "forecast_file"]
COHORT_KEYS = ["source", "setting", "forecast_date"]


def file_identity(path: str) -> tuple[str, int]:
    """Return the logical path and numeric revision (unversioned means v1)."""
    value = Path(path)
    match = VERSION_SUFFIX_RE.match(value.name)
    if match is None:
        return str(value), 1
    name = match.group("base") + ".csv"
    return str(value.with_name(name)), int(match.group("version") or 1)


def _selection_times(frame: pd.DataFrame) -> pd.Series:
    values = pd.Series(pd.NA, index=frame.index, dtype="object")
    for column in ("selection_time", "issue_time", "recorded_start"):
        if column in frame:
            candidate = frame[column].replace("", pd.NA)
            values = values.fillna(candidate)
    return pd.to_datetime(values, format="ISO8601", utc=True, errors="coerce")


def select_forecast_outputs(forecasts: pd.DataFrame, policy: str = "latest") -> pd.DataFrame:
    """Annotate all rows and select one whole output per source/setting/date.

    First retain the highest ``_vN`` revision of each logical CSV.  Among the
    remaining distinct outputs in the same cohort cell, select the earliest or
    latest issue time.  Scores and forecast values are never inspected.
    """
    if policy not in {"latest", "earliest"}:
        raise ValueError(f"Unknown rerun policy: {policy}")
    missing = set(OUTPUT_KEYS) - set(forecasts)
    if missing:
        raise ValueError(f"Forecast selection needs columns: {sorted(missing)}")

    d = forecasts.copy()
    # Re-selection is used for sensitivity analyses, so discard stale results.
    d = d.drop(columns=["selected", "selection_reason", "logical_file",
                        "file_version", "selection_time"], errors="ignore")
    identities = d["forecast_file"].astype(str).map(file_identity)
    d["logical_file"] = identities.map(lambda value: value[0])
    d["file_version"] = identities.map(lambda value: value[1]).astype(int)
    d["selection_time"] = _selection_times(forecasts)

    # A file is the indivisible output.  All of its metric/horizon rows must
    # agree on the cohort identity and provenance used for selection.
    provenance = [c for c in [*OUTPUT_KEYS, "run_id", "logical_file", "file_version",
                              "selection_time"] if c in d]
    outputs = d[provenance].drop_duplicates()
    if outputs.duplicated(OUTPUT_KEYS, keep=False).any():
        ambiguous = outputs.loc[outputs.duplicated(OUTPUT_KEYS, keep=False), OUTPUT_KEYS]
        raise ValueError("One forecast file has conflicting provenance:\n" + ambiguous.to_string(index=False))

    revision_keys = ["source", "logical_file"]
    outputs["max_version"] = outputs.groupby(revision_keys)["file_version"].transform("max")
    outputs["selected"] = outputs["file_version"].eq(outputs["max_version"])
    outputs["selection_reason"] = np.where(
        outputs["selected"], "selected", "superseded_file_version")

    eligible = outputs[outputs["selected"]].copy()
    group_sizes = eligible.groupby(COHORT_KEYS)["forecast_file"].transform("size")
    repeated = group_sizes.gt(1)
    if eligible.loc[repeated, "selection_time"].isna().any():
        bad = eligible.loc[repeated & eligible["selection_time"].isna(), COHORT_KEYS]
        raise ValueError("Cannot order reruns with missing timestamps:\n" +
                         bad.drop_duplicates().to_string(index=False))
    if eligible.loc[repeated].duplicated(COHORT_KEYS + ["selection_time"], keep=False).any():
        bad = eligible.loc[repeated & eligible.duplicated(
            COHORT_KEYS + ["selection_time"], keep=False), COHORT_KEYS + ["selection_time"]]
        raise ValueError("Reruns have indistinguishable issue times:\n" +
                         bad.drop_duplicates().to_string(index=False))

    ordered = eligible.sort_values("selection_time", na_position="first", kind="stable")
    chosen = ordered.drop_duplicates(COHORT_KEYS, keep="last" if policy == "latest" else "first")
    chosen_files = set(map(tuple, chosen[OUTPUT_KEYS].itertuples(index=False, name=None)))
    output_ids = list(map(tuple, outputs[OUTPUT_KEYS].itertuples(index=False, name=None)))
    removed = outputs["selected"] & ~pd.Series(
        [key in chosen_files for key in output_ids], index=outputs.index)
    outputs.loc[removed, "selected"] = False
    outputs.loc[removed, "selection_reason"] = f"superseded_by_{policy}_run"

    annotations = outputs[OUTPUT_KEYS + ["logical_file", "file_version", "selection_time",
                                          "selected", "selection_reason"]]
    return d.drop(columns=["logical_file", "file_version", "selection_time"]).merge(
        annotations, on=OUTPUT_KEYS, how="left", validate="many_to_one")


