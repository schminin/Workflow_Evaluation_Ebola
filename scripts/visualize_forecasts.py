"""Load and score the interval-new forecasts (DRC only); the score figures.

Claude forecasts are stored as one ``Ebola-Forecast-Claude-*`` folder per
setting, each with the isolated task (``forecasts/numbers``) and the joint
"forecast-all" task (``forecasts/all/numbers``), loaded as separate settings
tagged ``-isolated-task`` and ``-all-tasks``. Codex forecasts are stored in one
repository with an ``index.jsonl`` that points to the forecast files of each
run, setting, mode and task. Forecasts dated after config.LAST_FORECAST_DATE
are dropped on loading.

Every forecast is scored over its own interval (anchor -> +1, then +k-1 -> +k).
Two point baselines are scored alongside; both use observations up to the
anchor only: constant progression of the trailing daily incidence, and a
damped robust (Theil-Sen) recent trend.

Run: python scripts/visualize_forecasts.py
Writes the Claude figures score_wis_by_data_setting, score_wis_log1p_by_data_setting
and Supplement/score_calibration_{50,90}_by_data_setting to results/figures/.
"""
from __future__ import annotations

import io
import json
import math
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

import config
from forecast_selection import VERSION_SUFFIX_RE, select_forecast_outputs

DATA_ROOT = config.DATA_ROOT               # the cloned forecast and data repos
CLAUDE_FORECASTS_ROOT = DATA_ROOT          # one Ebola-Forecast-Claude-* clone per setting
CLAUDE_STANDALONE_EXPERIMENT_DIRS = {
    "Ebola-Forecast-Claude-Numbers-Base",
    "Ebola-Forecast-Claude-Numbers-Base-Full",
}
CODEX_REPO = DATA_ROOT / "Ebola_data_Codex"
CODEX_INDEX_PATH = CODEX_REPO / "forecasts" / "index.jsonl"
OBS_PATH = DATA_ROOT / "Ebola-Data-Claude" / "data" / "processed" / "DRC_numerical_data_daily.csv"

COUNTRY = "DRC"
METRICS = ["cases", "deaths"]
FORECAST_TYPE = "new"          # interval-new counts (the forecast target)
# Days of observed history each baseline uses (never anything after the
# anchor). Keep them multiples of 7 so day-of-week reporting effects cancel
# within each window.
#   constant-progression -- mean daily incidence of the last week, held flat.
#   recent-trend         -- a Theil-Sen line through the last two weeks' daily
#                           incidence, whose slope is damped after the anchor.
#                           It needs the longer window for a stable slope.
CONSTANT_LOOKBACK_DAYS = 7
TREND_LOOKBACK_DAYS = 14
# Damped trend (Gardner & McKenzie): each day after the anchor the slope is
# multiplied by this factor, so its effect halves roughly every 3 days and the
# level settles at level_at_anchor + slope * phi / (1 - phi). An undamped line
# (phi = 1) compounds the noise of a 14-day slope over four weeks. 0.8 is a round
# value, not a tuned optimum.
TREND_DAMPING_PER_DAY = 0.8

# (key, value column, score column, legend label, colour, linestyle, marker)
BASELINES = [
    ("constant", "constant_new", "constant_abs_error",
     "Constant-progression baseline", "0.45", ":", "x"),
    ("trend", "trend_new", "trend_abs_error",
     "Recent-trend baseline", "0.15", "-.", "+"),
]

HORIZON_ORDER = ["+1", "+2", "+3", "+4"]
HORIZON_RANK = {h: i for i, h in enumerate(HORIZON_ORDER)}

# Upper y-axis limit of the score figures, per score column and metric, shared by
# the Claude and Codex figures. A few runaway settings would otherwise set the
# scale and flatten the reasonable ones into one band; values above the cap are
# drawn clipped, leaving the panel. A panel whose data stay lower keeps its tighter
# automatic limit.
SCORE_YMAX = {
    "mean_abs_error": {"cases": 350, "deaths": 200},
    "mape": {"cases": 1.0, "deaths": 1.0},
    "relative_mae": {"cases": 5, "deaths": 5},       # log-scaled axis
    "mean_wis": {"cases": 300, "deaths": 150},
}

# Optional Codex filters. Add entries here for forecasts that should not be part
# of the default figure set, or pass the matching CLI flags.
CODEX_EXCLUDE_FORECAST_FILES: set[str] = set()
CODEX_EXCLUDE_RUN_IDS: set[str] = {"manual-forecast-20260727T212242Z",
                                   "20260804T001201Z-2026-08-04",
                                   "20260811T001201Z-2026-08-11"}
CODEX_EXCLUDE_FORECAST_DATES: set[str] = set()
# Excluding the raw setting name drops both its offline and online (-Free) variants.
CODEX_EXCLUDE_SETTINGS: set[str] = {"counts-npi-pharma"}
CODEX_EXCLUDE_MODES: set[str] = set()
CODEX_EXCLUDE_TASKS: set[str] = set()
CODEX_EXCLUDE_INDEX_ROWS: list[dict[str, str]] = []

# Three Codex rounds ran over two calendar dates: a manual run the day before or
# after the scheduled one, forecasting the same four Sundays. For two of them
# CODEX_EXCLUDE_RUN_IDS leaves one surviving date, which is what those entries
# are for. The third pair cannot be resolved that way, because its duplicate sits
# on the next calendar date rather than on the same one, and neither date covers
# every setting on its own: only 2026-08-11 ran counts-report-summaries, only
# 2026-08-12 ran the counts and all-data joint tasks. Relabelling the catch-up
# run onto the round's date puts both in one cohort cell, so the shared
# score-blind selection keeps the later output per setting and the round
# contributes one point instead of two. Anchors stay as recorded.
CODEX_ROUND_DATE: dict[str, str] = {"manual-20260812T120835Z": "2026-08-11"}

OBS_COLUMNS = {
    "cases": "national_cumulative_confirmed_cases",
    "deaths": "national_cumulative_confirmed_deaths",
}

# Some settings (e.g. no-limits) spell the country out in full.
COUNTRY_ALIASES = {"Democratic Republic of the Congo": "DRC"}

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 220,
    "figure.max_open_warning": 0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "font.size": 15,
    "axes.titlesize": 16,
    "axes.labelsize": 17,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "figure.titlesize": 18,
    "lines.linewidth": 2.2,
    "lines.markersize": 7,
})
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# --------------------------------------------------------------------------- #
# Load forecasts
# --------------------------------------------------------------------------- #
# A data flavour and its online ("-Free") variant share a colour family; the
# "-Free" one is dashed. Within a family the isolated-task run and the joint
# all-tasks ("forecast-all") run are told apart by shade. "no-limits" is renamed
# "do-it-all"; it only ever ran the joint forecast, online.
SETTING_RENAME = {"no-limits": "do-it-all"}

# Claude and Codex spell the same experimental settings differently. Normalise both
# onto one shared vocabulary so a setting has a single description (and colour):
# "counts" == "numbers" and "report-summaries" == "interventions".
SETTING_CANON = {
    "Numbers": "counts",
    "Numbers-Interventions": "counts-report-summaries",
    "counts-only": "counts",
}

FREE_SUFFIX = "-Free"          # online-variant tag (formerly "-Full")

# Every data flavour was forecast twice: once with a prompt dedicated to a single
# category ("isolated-task") and once with the joint prompt that produces all five
# categories at once ("all-tasks", the "forecast-all" scenario).
ISOLATED_TASK = "isolated-task"
ALL_TASKS = "all-tasks"
TASK_ORDER = [ISOLATED_TASK, ALL_TASKS]
TASK_SUFFIX = {task: f"-{task}" for task in TASK_ORDER}


def _canonical_setting(name: str, *, is_full: bool, all_tasks: bool) -> str:
    """Map a raw setting name onto the shared vocabulary, tagging the forecast task
    and tagging online variants with '-Free'. 'do-it-all' is itself the joint
    online run, so it takes neither tag."""
    family = SETTING_RENAME.get(name, name)
    family = SETTING_CANON.get(family, family)
    if family == "do-it-all":
        return family
    base = f"{family}{TASK_SUFFIX[ALL_TASKS if all_tasks else ISOLATED_TASK]}"
    return f"{base}{FREE_SUFFIX}" if is_full else base


def setting_label(folder_name: str, *, all_tasks: bool) -> str:
    name = folder_name.replace("Ebola-Forecast-Claude-", "")
    is_full = name.endswith("-Full")
    if is_full:
        name = name[:-len("-Full")]
    return _canonical_setting(name, is_full=is_full, all_tasks=all_tasks)


def codex_setting_label(setting: str, mode: str, task: str) -> str:
    return _canonical_setting(setting, is_full=(mode == "online"),
                              all_tasks=(task == "all"))


def setting_base(setting: str) -> str:
    """Free-pairing key: strip the trailing '-Free' so a setting and its online
    variant share one base."""
    return setting[:-len(FREE_SUFFIX)] if setting.endswith(FREE_SUFFIX) else setting


def setting_family(setting: str) -> str:
    """Colour family: the data flavour, with the '-Free' and task tags removed."""
    base = setting_base(setting)
    for suffix in TASK_SUFFIX.values():
        if base.endswith(suffix):
            return base[:-len(suffix)]
    return base


def setting_task(setting: str) -> str | None:
    """Which forecast prompt produced the setting, or None for 'do-it-all'."""
    base = setting_base(setting)
    for task, suffix in TASK_SUFFIX.items():
        if base.endswith(suffix):
            return task
    return None


def setting_is_full(setting: str) -> bool:
    return setting.endswith(FREE_SUFFIX) or setting == "do-it-all"


def setting_linestyle(setting: str) -> str:
    return "--" if setting_is_full(setting) else "-"


# Preferred left-to-right / legend order of the data flavours; anything not listed
# falls back to alphabetical after the known ones. Palette entries are handed out
# in this order here AND in visualize_turning_points.py, so a given setting keeps
# the same colour across every figure set.
SETTING_ORDER = ["counts", "counts-report-summaries", "all-data", "do-it-all"]

# The names figures give the settings: data family, prompt task and mode
# (online = tool enabled, offline = restricted), combined by setting_display.
SETTING_FAMILY_LABELS = {
    "counts": "Counts",
    "counts-report-summaries": "Counts + Report Summaries",
    "all-data": "All-data",
    "do-it-all": "Do-it-all",
}
TASK_LABELS = {ISOLATED_TASK: "Isolated Tasks", ALL_TASKS: "All Tasks"}
MODE_LABELS = {False: "Restricted", True: "Tool Enabled"}


def task_mode_label(task: str, online: bool) -> str:
    """'Isolated Tasks, Restricted' and the like."""
    return f"{TASK_LABELS[task]}, {MODE_LABELS[online]}"


def setting_display(setting: str, with_mode: bool = True) -> str:
    """A setting's name in figures: 'Counts · Isolated Tasks, Tool Enabled', or
    'Do-it-all' alone. ``with_mode=False`` names a setting base (online and
    offline variants together): 'Counts · Isolated Tasks'."""
    family = SETTING_FAMILY_LABELS.get(setting_family(setting), setting_family(setting))
    task = setting_task(setting)
    if task is None:
        return family
    if not with_mode:
        return f"{family} · {TASK_LABELS[task]}"
    return f"{family} · {task_mode_label(task, setting_is_full(setting))}"

# The faceted WIS figure already separates data families into columns, so its
# colours identify the individual task/mode lines instead of repeating the
# repository-wide family palette. These are from a colour-vision-safe palette.
WIS_OVERVIEW_COLORS = {
    (ISOLATED_TASK, False): "#0072B2",
    (ISOLATED_TASK, True): "#D55E00",
    (ALL_TASKS, False): "#009E73",
    (ALL_TASKS, True): "#CC79A7",
    (None, True): "#E69F00",  # do-it-all
}


def family_order_key(family: str) -> tuple[int, str]:
    rank = SETTING_ORDER.index(family) if family in SETTING_ORDER else len(SETTING_ORDER)
    return rank, family


def setting_order_key(setting: str):
    task = setting_task(setting)
    return family_order_key(setting_family(setting)) + (
        TASK_ORDER.index(task) if task in TASK_ORDER else -1,)


def setting_sort_key(setting: str):
    return setting_order_key(setting) + (setting_is_full(setting),)


SETTING_PALETTE = ["#DD5757", "#43B088", "#7953CA", "#EAB137", "#2CCED4",]

def numbers_dirs(setting_dir: Path) -> list[tuple[Path, bool]]:
    """Number-forecast CSV directories for a setting, as ``(dir, all_tasks)`` pairs.

    A setting can hold both the isolated ``numbers`` task and the joint ``all``
    task, which forecasts all five categories in one go. Both are loaded and kept
    apart as separate settings; ``no-limits`` only has the joint one."""
    found = []
    isolated = setting_dir / "forecasts" / "numbers"
    if isolated.is_dir() and any(isolated.glob("*.csv")):
        found.append((isolated, False))
    joint = setting_dir / "forecasts" / "all" / "numbers"
    if joint.is_dir() and any(joint.glob("*.csv")):
        found.append((joint, True))
    return found


def load_claude_forecasts() -> pd.DataFrame:
    frames = []
    for setting_dir in sorted(CLAUDE_FORECASTS_ROOT.glob("Ebola-Forecast-Claude-*")):
        # Prompt experiments have their own matched analyses. Including them here
        # merely because their clones sit beside the regular settings would
        # silently change every main Claude figure.
        if setting_dir.name in CLAUDE_STANDALONE_EXPERIMENT_DIRS:
            continue
        for ndir, all_tasks in numbers_dirs(setting_dir):
            for csv in sorted(ndir.glob("*.csv")):
                df = pd.read_csv(csv)
                df["setting"] = setting_label(setting_dir.name, all_tasks=all_tasks)
                df["source"] = "Claude"
                df["forecast_file"] = str(csv.relative_to(DATA_ROOT))
                frames.append(df)
    if not frames:
        raise RuntimeError(f"No forecast CSVs found under {CLAUDE_FORECASTS_ROOT}")

    return clean_forecasts(pd.concat(frames, ignore_index=True))


def index_row_excluded(row: dict, excluded_rows: list[dict[str, str]]) -> bool:
    for excluded in excluded_rows:
        if all(str(row.get(key)) == str(value) for key, value in excluded.items()):
            return True
    return False


def load_codex_forecasts(
    exclude_files: set[str] | None = None,
    exclude_run_ids: set[str] | None = None,
    exclude_dates: set[str] | None = None,
    exclude_settings: set[str] | None = None,
    exclude_modes: set[str] | None = None,
    exclude_tasks: set[str] | None = None,
    exclude_index_rows: list[dict[str, str]] | None = None,
) -> pd.DataFrame:
    exclude_files = exclude_files or set()
    exclude_run_ids = exclude_run_ids or set()
    exclude_dates = exclude_dates or set()
    exclude_settings = exclude_settings or set()
    exclude_modes = exclude_modes or set()
    exclude_tasks = exclude_tasks or set()
    exclude_index_rows = exclude_index_rows or []

    frames = []
    with CODEX_INDEX_PATH.open() as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            entry = json.loads(line)
            task = entry.get("task")
            setting = entry.get("setting")
            mode = entry.get("mode")

            # Mirror the Claude loader: take both the dedicated numbers task and
            # the joint all-task, which also emits the numbers. The two are kept
            # apart as separate settings (no-limits only has the joint one).
            if task not in ("numbers", "all"):
                continue
            if (
                entry.get("run_id") in exclude_run_ids
                or entry.get("forecast_date") in exclude_dates
                or setting in exclude_settings
                or mode in exclude_modes
                or task in exclude_tasks
                or index_row_excluded(entry, exclude_index_rows)
            ):
                continue

            number_files = [
                rel_file for rel_file in entry.get("forecast_files", [])
                if "/numbers/" in rel_file and rel_file not in exclude_files
            ]
            # Load every recorded candidate.  Revision and rerun selection is a
            # shared, score-blind operation applied after both providers load.
            for rel_file in sorted(number_files):
                csv = CODEX_REPO / rel_file
                if not csv.is_file():
                    raise FileNotFoundError(
                        f"{CODEX_INDEX_PATH.relative_to(DATA_ROOT)} line {line_number} "
                        f"references missing file {rel_file}"
                    )
                df = pd.read_csv(csv)
                round_date = CODEX_ROUND_DATE.get(entry.get("run_id"))
                if round_date is not None:
                    df["forecast_date"] = round_date
                df["setting"] = codex_setting_label(setting, mode, task)
                df["source"] = "Codex"
                df["run_id"] = entry.get("run_id")
                df["mode"] = mode
                df["task"] = task
                df["selection_time"] = entry.get("forecast_issue_time_utc")
                df["audit_dir"] = entry.get("audit_dir")
                df["forecast_file"] = rel_file
                frames.append(df)
    if not frames:
        raise RuntimeError(f"No Codex forecast CSVs found via {CODEX_INDEX_PATH}")

    return clean_forecasts(pd.concat(frames, ignore_index=True))


def clean_forecasts(forecasts: pd.DataFrame) -> pd.DataFrame:
    forecasts["country"] = forecasts["country"].replace(COUNTRY_ALIASES)
    # pandas parses the "+1".."+4" horizon labels as integers; restore the "+N" form.
    forecasts["horizon"] = forecasts["horizon"].apply(
        lambda v: f"+{int(v)}" if pd.notna(v) and str(v).lstrip('+-').isdigit() else str(v))
    for col in ["forecast_date", "anchor_date", "horizon_date"]:
        forecasts[col] = pd.to_datetime(forecasts[col], errors="coerce")
    for col in ["median", "lo50", "hi50", "lo90", "hi90"]:
        forecasts[col] = pd.to_numeric(forecasts[col], errors="coerce")

    forecasts = forecasts[
        forecasts["country"].eq(COUNTRY)
        & forecasts["metric"].isin(METRICS)
        & forecasts["type"].eq(FORECAST_TYPE)
        & forecasts["forecast_date"].le(config.LAST_FORECAST_DATE)
    ].copy()

    # X-axis: difference between anchor date and the forecasted day.
    forecasts["days_from_anchor"] = (
        forecasts["horizon_date"] - forecasts["anchor_date"]
    ).dt.days
    if "forecast_file" not in forecasts:
        forecasts["forecast_file"] = ""
    return forecasts.sort_values(["setting", "anchor_date", "metric", "days_from_anchor"])


# --------------------------------------------------------------------------- #
# Observations
# --------------------------------------------------------------------------- #
def load_observations() -> dict[str, pd.Series]:
    """Cumulative counts up to config.LAST_OBSERVATION_DATE, as of config.OBSERVATIONS_COMMIT."""
    if config.OBSERVATIONS_COMMIT:
        repo = DATA_ROOT / "Ebola-Data-Claude"
        text = subprocess.run(
            ["git", "-C", str(repo), "show", f"{config.OBSERVATIONS_COMMIT}:{OBS_PATH.relative_to(repo)}"],
            capture_output=True, text=True, check=True).stdout
        obs = pd.read_csv(io.StringIO(text))
    else:
        obs = pd.read_csv(OBS_PATH)
    obs = obs[obs["nom"].eq(COUNTRY)].copy()
    obs["date"] = pd.to_datetime(obs["date"], errors="coerce")
    obs = obs[obs["date"].le(config.LAST_OBSERVATION_DATE)]
    series = {}
    for metric, col in OBS_COLUMNS.items():
        s = pd.Series(pd.to_numeric(obs[col], errors="coerce").to_numpy(), index=obs["date"])
        series[metric] = s.dropna().sort_index()
    return series


def observed_exact(series: pd.Series, date: pd.Timestamp) -> float:
    """Cumulative value on the exact date, or NaN when that date is not reported."""
    if series.empty or pd.isna(date) or date not in series.index:
        return np.nan
    value = series.loc[date]
    return float(value.iloc[-1] if isinstance(value, pd.Series) else value)


def latest_on_or_before(series: pd.Series, date: pd.Timestamp) -> tuple[float, pd.Timestamp]:
    if series.empty or pd.isna(date):
        return np.nan, pd.NaT
    subset = series[series.index <= date]
    if subset.empty:
        return np.nan, pd.NaT
    return float(subset.iloc[-1]), subset.index[-1]


def constant_daily_rate(series: pd.Series, anchor_date: pd.Timestamp,
                        lookback_days: int = CONSTANT_LOOKBACK_DAYS) -> float:
    """Mean daily incidence over the trailing window, from ONLY observations up to
    and including the anchor date. The constant-progression baseline holds this
    flat, so it extrapolates the recent LEVEL, not any change in it."""
    anchor_val, anchor_obs_date = latest_on_or_before(series, anchor_date)
    if pd.isna(anchor_val):
        return np.nan
    prev_val, prev_date = latest_on_or_before(series, anchor_obs_date - pd.Timedelta(days=lookback_days))
    if pd.isna(prev_val) or prev_date >= anchor_obs_date:
        return np.nan
    span_days = (anchor_obs_date - prev_date).days
    return max(0.0, (anchor_val - prev_val) / span_days)


def daily_incidence(series: pd.Series, anchor_date: pd.Timestamp,
                    lookback_days: int = TREND_LOOKBACK_DAYS
                    ) -> tuple[np.ndarray, np.ndarray] | None:
    """``(t, incidence)`` for each of the ``lookback_days`` days up to the latest
    observation on or before the anchor -- never anything after it.

    ``t`` is each day's midpoint in days relative to the anchor (the day ending on
    the anchor sits at ``-0.5``). Unreported days are filled by linear
    interpolation of the cumulative series, which spreads a gap's new counts
    evenly over it. Returns None when the window reaches before the first
    observation."""
    anchor_val, end = latest_on_or_before(series, anchor_date)
    if pd.isna(anchor_val):
        return None
    start = end - pd.Timedelta(days=lookback_days)
    series = series[~series.index.duplicated(keep="last")].sort_index()
    if start < series.index.min():
        return None
    days = pd.date_range(start, end)
    cumulative = (series.reindex(series.index.union(days))
                        .interpolate("time").reindex(days).to_numpy())
    t = np.array([(d - anchor_date).days - 0.5 for d in days[1:]])
    return t, np.diff(cumulative)


def trend_line_params(series: pd.Series, anchor_date: pd.Timestamp,
                      lookback_days: int = TREND_LOOKBACK_DAYS
                      ) -> tuple[float, float, float]:
    """``(level, slope, t_ref)`` for the recent-trend baseline.

    The slope is the Theil-Sen estimate: the median of the slopes between every
    pair of days in the window. A single day's reporting spike (e.g. a released
    backlog) moves it very little, unlike a difference between two windows. The
    line passes through the window's mean daily incidence ``level`` at its mean
    day ``t_ref``, so with zero slope it holds the two-week mean flat."""
    daily = daily_incidence(series, anchor_date, lookback_days)
    if daily is None:
        return np.nan, np.nan, np.nan
    t, x = daily
    i, j = np.triu_indices(len(x), 1)
    slope = float(np.median((x[j] - x[i]) / (t[j] - t[i])))
    return float(x.mean()), slope, float(t.mean())


def trend_interval_count(level: float, slope: float, t_ref: float,
                         start_day: float, end_day: float,
                         damping: float = TREND_DAMPING_PER_DAY) -> float:
    """New counts between ``start_day`` and ``end_day`` (days after the anchor, both
    >= 0) under the damped linear trend

        lambda(t) = max(0, a0 + slope * phi * (1 - phi**t) / (1 - phi)),

    where ``a0 = level + slope * (0 - t_ref)`` is the fitted line's value at the
    anchor and ``phi = damping``. The first days continue the fitted slope (each
    day adding ``slope * phi**k``), after which incidence levels off. Incidence is
    floored at zero, so a steep decline flattens out at zero instead of
    predicting negative counts."""
    if pd.isna(level) or pd.isna(slope):
        return np.nan
    phi = damping
    a0 = level + slope * (0.0 - t_ref)
    if slope == 0:
        return max(0.0, a0) * (end_day - start_day)
    b = slope * phi / (1 - phi)              # total rise still to come after t = 0
    limit = a0 + b                           # level the trend settles at
    # lambda is monotone in t, so it is positive on at most one side of a single
    # crossing t_zero, where phi**t_zero = 1 + a0 / b.
    if a0 <= 0 and limit <= 0:
        return 0.0
    if a0 < 0 or limit < 0:
        t_zero = math.log(1 + a0 / b) / math.log(phi)
        if a0 < 0:                           # rising out of zero
            start_day = max(start_day, t_zero)
        else:                                # falling into zero
            end_day = min(end_day, t_zero)
    if end_day <= start_day:
        return 0.0

    def antiderivative(t: float) -> float:
        return limit * t - b * phi ** t / math.log(phi)

    return antiderivative(end_day) - antiderivative(start_day)


# --------------------------------------------------------------------------- #
# Attach observed interval-new truth and the baseline to each forecast row
# --------------------------------------------------------------------------- #
def augment_with_truth_and_baseline(forecasts: pd.DataFrame,
                                    obs_series: dict[str, pd.Series]) -> pd.DataFrame:
    out = []
    keys = ["setting", "forecast_date", "anchor_date", "metric", "forecast_file"]
    for (setting, fdate, anchor, metric, forecast_file), g in forecasts.groupby(keys, sort=False):
        g = g.sort_values("days_from_anchor")
        series = obs_series[metric]
        anchor_val = observed_exact(series, anchor)
        # Both baselines use no information after the anchor.
        rate = constant_daily_rate(series, anchor)
        level, slope, t_ref = trend_line_params(series, anchor)

        prev_date, prev_val = anchor, anchor_val
        for r in g.itertuples():
            end_val = observed_exact(series, r.horizon_date)
            actual_new = (end_val - prev_val
                          if pd.notna(end_val) and pd.notna(prev_val) else np.nan)
            interval_days = (r.horizon_date - prev_date).days
            constant_new = rate * interval_days if pd.notna(rate) else np.nan
            trend_new = trend_interval_count(level, slope, t_ref,
                                             (prev_date - anchor).days,
                                             (r.horizon_date - anchor).days)
            out.append({
                "setting": setting, "forecast_date": fdate, "anchor_date": anchor,
                "metric": metric, "horizon": r.horizon, "horizon_date": r.horizon_date,
                "forecast_file": forecast_file,
                "days_from_anchor": r.days_from_anchor,
                "median": r.median, "lo50": r.lo50, "hi50": r.hi50,
                "lo90": r.lo90, "hi90": r.hi90,
                "actual_new": actual_new,
                "constant_new": constant_new, "trend_new": trend_new,
            })
            prev_date, prev_val = r.horizon_date, end_val
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
# Scoring (recreated from the notebook) + target-day summaries
# --------------------------------------------------------------------------- #
def interval_score(y: float, lo: float, hi: float, alpha: float) -> float:
    if any(pd.isna(v) for v in (y, lo, hi)) or lo > hi:
        return np.nan
    score = hi - lo
    if y < lo:
        score += (2.0 / alpha) * (lo - y)
    elif y > hi:
        score += (2.0 / alpha) * (y - hi)
    return float(score)


def wis_two_intervals(y, median, lo50, hi50, lo90, hi90) -> float:
    if any(pd.isna(v) for v in (y, median, lo50, hi50, lo90, hi90)):
        return np.nan
    is50 = interval_score(y, lo50, hi50, alpha=0.50)
    is90 = interval_score(y, lo90, hi90, alpha=0.10)
    if pd.isna(is50) or pd.isna(is90):
        return np.nan
    # Standard WIS weights: w0=1/2 for the median; wk=alpha_k/2 for each interval.
    return (0.5 * abs(y - median) + 0.25 * is50 + 0.05 * is90) / 2.5


def wis_log1p_outcomes(data: pd.DataFrame) -> pd.Series:
    """WIS after ln(1 + x) transforms each interval count and forecast quantile.

    The offset is one case/death per forecast interval, not one per day. Missing,
    negative or non-finite inputs are ineligible, never clipped or imputed.
    Interval validity and weights are identical to the original-count WIS.
    """
    columns = ["actual_new", "median", "lo50", "hi50", "lo90", "hi90"]
    counts = data[columns]
    valid = np.isfinite(counts).all(axis=1) & counts.ge(0).all(axis=1)
    result = pd.Series(np.nan, index=data.index, name="wis_log1p")
    transformed = np.log1p(counts.loc[valid])
    result.loc[valid] = [wis_two_intervals(*row)
                         for row in transformed.itertuples(index=False, name=None)]
    return result


def add_scores(data: pd.DataFrame) -> pd.DataFrame:
    d = data.copy()
    y = d["actual_new"]
    evaluable = y.notna()
    d["abs_error"] = np.where(evaluable, (d["median"] - y).abs(), np.nan)
    for key, value_col, score_col, *_ in BASELINES:
        d[score_col] = np.where(evaluable & d[value_col].notna(),
                                (d[value_col] - y).abs(), np.nan)
    # Absolute percentage error, relative to the observed count. Undefined when
    # nothing was observed, so y == 0 rows drop out of MAPE only.
    positive = evaluable & (y > 0)
    d["ape"] = np.where(positive, d["abs_error"] / y.where(positive), np.nan)
    for key, _, score_col, *_ in BASELINES:
        d[f"{key}_ape"] = np.where(positive, d[score_col] / y.where(positive), np.nan)
    d["covered_50"] = np.where(evaluable, (d["lo50"] <= y) & (y <= d["hi50"]), np.nan)
    d["covered_90"] = np.where(evaluable, (d["lo90"] <= y) & (y <= d["hi90"]), np.nan)
    d["wis"] = [wis_two_intervals(*t) for t in
                zip(y, d["median"], d["lo50"], d["hi50"], d["lo90"], d["hi90"])]
    return d


def summarize_overview_score(
    scored: pd.DataFrame, values: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Horizon means and days-from-anchor counts for an overview score.

    ``values`` must be aligned to ``scored`` and should be missing wherever the
    requested score is not valid. This keeps the plotted mean and observation
    denominator on exactly the same cohort.
    """
    valid = scored.assign(_overview_score=values)
    valid = valid[valid["_overview_score"].notna()]
    by_horizon = (valid.groupby(
        ["setting", "metric", "horizon"], as_index=False,
    ).agg(mean_score=("_overview_score", "mean"),
          n_obs=("_overview_score", "size")))
    by_horizon["family"] = by_horizon["setting"].map(setting_family)
    by_horizon["horizon_rank"] = by_horizon["horizon"].map(HORIZON_RANK)
    by_horizon = by_horizon.sort_values(
        ["family", "setting", "metric", "horizon_rank"]
    )

    by_day = (valid.groupby(
        ["setting", "metric", "days_from_anchor"], as_index=False,
    ).agg(n_obs=("_overview_score", "size")))
    by_day["family"] = by_day["setting"].map(setting_family)
    by_day = by_day.sort_values(
        ["family", "setting", "metric", "days_from_anchor"]
    )
    return by_horizon, by_day


def valid_interval_mask(scored: pd.DataFrame, interval: int) -> pd.Series:
    """Rows with observed truth and a well-formed submitted interval."""
    lo = scored[f"lo{interval}"]
    hi = scored[f"hi{interval}"]
    return scored["actual_new"].notna() & lo.notna() & hi.notna() & lo.le(hi)


def select_overview_winners(
    summary: pd.DataFrame, *, lower_is_better: bool,
    nominal: float | None = None,
) -> pd.DataFrame:
    """Return every tied winner per metric/horizon, with visible star positions."""
    if lower_is_better:
        performance = summary["mean_score"]
    else:
        if nominal is None:
            raise ValueError("nominal is required when closeness determines winners")
        performance = (summary["mean_score"] - nominal).abs()

    group_keys = [summary["metric"], summary["horizon_rank"]]
    best = performance.groupby(group_keys).transform("min")
    winners = summary.loc[
        np.isclose(performance, best, rtol=1e-10, atol=1e-12)
    ].copy()

    # Equal scores in the same facet would otherwise place coloured stars
    # directly on top of one another. A small symmetric horizontal dodge keeps
    # every tied setting visible without changing its associated horizon.
    collision_keys = ["family", "metric", "horizon_rank", "mean_score"]
    collision_groups = winners.groupby(collision_keys, sort=False)["setting"]
    collision_index = collision_groups.cumcount()
    collision_size = collision_groups.transform("size")
    winners["star_x"] = (
        winners["horizon_rank"]
        + (collision_index - (collision_size - 1) / 2.0) * 0.10
    )
    return winners


class MinMaxLegendHandle:
    """Placeholder object for a capped vertical error-bar legend entry."""

    def __init__(self, color: str = "0.25",
                 label: str = "min-max across settings"):
        self.color = color
        self._label = label

    def get_label(self) -> str:
        return self._label


class HandlerMinMaxErrorbar(HandlerBase):
    def create_artists(self, legend, orig_handle, xdescent, ydescent,
                       width, height, fontsize, trans):
        x = xdescent + width / 2.0
        y0 = ydescent + height * 0.22
        y1 = ydescent + height * 0.78
        cap = width * 0.25
        style = {"color": orig_handle.color, "linewidth": 1.1, "transform": trans}
        return [
            Line2D([x, x], [y0, y1], **style),
            Line2D([x - cap, x + cap], [y0, y0], **style),
            Line2D([x - cap, x + cap], [y1, y1], **style),
        ]


def _count_stats_by_target_day(sub: pd.DataFrame) -> pd.DataFrame:
    """Mean/min/max row counts across *all* settings for each target day.

    A setting with no forecast at an otherwise represented duration contributes
    zero. Without completing this grid, pandas silently drops those settings and
    understates the range (and overstates the mean) for sparsely occupied bins.
    """
    if sub.empty or "n" not in sub:
        return pd.DataFrame()
    per_setting = (sub.groupby(["days_from_anchor", "setting"], as_index=False)["n"]
                     .sum())
    days = sorted(per_setting["days_from_anchor"].unique())
    settings = sorted(per_setting["setting"].unique(), key=setting_sort_key)
    complete_index = pd.MultiIndex.from_product(
        [days, settings], names=["days_from_anchor", "setting"],
    )
    per_setting = (
        per_setting.set_index(["days_from_anchor", "setting"])
        .reindex(complete_index, fill_value=0)
        .reset_index()
    )
    return (per_setting.groupby("days_from_anchor", as_index=False)["n"]
            .agg(mean_count="mean", min_count="min", max_count="max")
            .sort_values("days_from_anchor"))


def _add_countplot(count_ax, sub: pd.DataFrame, show_legend: bool = True) -> None:
    stats = _count_stats_by_target_day(sub)
    if stats.empty:
        count_ax.set_visible(False)
        return

    x = stats["days_from_anchor"]
    y = stats["mean_count"]
    has_unequal_counts = (stats["max_count"] > stats["min_count"]).any()
    yerr = None
    if has_unequal_counts:
        yerr = np.vstack([
            y - stats["min_count"],
            stats["max_count"] - y,
        ])

    count_ax.bar(
        x, y, width=0.75, color="0.82", edgecolor="0.35", linewidth=0.8,
        yerr=yerr, capsize=3 if has_unequal_counts else 0,
        error_kw={"elinewidth": 1.0, "ecolor": "0.25"},
    )
    legend_handles = [
        Patch(facecolor="0.82", edgecolor="0.35", linewidth=0.8,
              label="mean n per setting"),
    ]
    if has_unequal_counts:
        legend_handles.append(MinMaxLegendHandle())
    count_ax.set_ylabel("n", rotation=0, ha="right", va="center")
    count_ax.set_xlabel("Days from anchor to target")
    count_ax.grid(axis="y", alpha=0.18)
    count_ax.locator_params(axis="y", integer=True, nbins=3)
    count_ax.set_ylim(0, max(1.0, float(stats["max_count"].max()) * 1.25))
    if show_legend:
        count_ax.legend(handles=legend_handles, bbox_to_anchor=(1.02, 1),
                        loc="upper left", frameon=False, fontsize=11,
                        handler_map={MinMaxLegendHandle: HandlerMinMaxErrorbar()})


def _wis_overview_legend(
    all_settings, include_clipped: bool,
    clipped_label: str = "above displayed range",
) -> tuple[list, list]:
    """Compact encoding legend for the faceted WIS overview."""
    representative = {}
    for setting in sorted(all_settings, key=setting_sort_key):
        task = setting_task(setting)
        if task is None:
            continue
        key = (task, setting_is_full(setting))
        representative.setdefault(key, setting)

    handles = []
    labels = []
    for task in TASK_ORDER:
        for online in (False, True):
            setting = representative.get((task, online))
            if setting is None:
                continue
            handles.append(Line2D(
                [], [], marker="o", lw=2.2,
                color=WIS_OVERVIEW_COLORS[(task, online)],
                ls=setting_linestyle(setting),
            ))
            labels.append(task_mode_label(task, online))
    if "do-it-all" in all_settings:
        handles.append(Line2D(
            [], [], marker="o", lw=2.2,
            color=WIS_OVERVIEW_COLORS[(None, True)],
            ls=setting_linestyle("do-it-all"),
        ))
        labels.append(SETTING_FAMILY_LABELS["do-it-all"])
    if include_clipped:
        handles.append(Line2D([], [], marker="^", ls="none", color="0.2"))
        labels.append(clipped_label)
    return handles, labels


def _plot_score_by_data_setting(
    scored: pd.DataFrame, score_kind: str, nominal: float | None = None,
) -> Path:
    """Faceted results figure shared by WIS and interval calibration."""
    if score_kind == "wis":
        values = scored["wis"]
        score_label = "WIS"
        filename = "score_wis_by_data_setting.png"
        caps = SCORE_YMAX["mean_wis"]
        lower_is_better = True
    elif score_kind == "wis_log1p":
        values = wis_log1p_outcomes(scored)
        score_label = "WIS (log1p)"
        filename = "score_wis_log1p_by_data_setting.png"
        caps = None
        lower_is_better = True
    elif score_kind == "calibration" and nominal in (0.50, 0.90):
        interval = int(round(nominal * 100))
        coverage_col = f"covered_{interval}"
        values = scored[coverage_col].where(valid_interval_mask(scored, interval))
        score_label = f"{interval}% coverage"
        filename = f"Supplement/score_calibration_{interval}_by_data_setting.png"
        caps = None
        lower_is_better = False
    else:
        raise ValueError(f"Unsupported score overview: {score_kind!r}, nominal={nominal!r}")

    summary, observations = summarize_overview_score(scored, values)
    families = [family for family in SETTING_ORDER
                if family in set(summary["family"])]
    if not families:
        raise ValueError(f"No valid {score_label} values are available for the overview figure")

    all_settings = sorted(summary["setting"].unique(), key=setting_sort_key)
    fig, axes = plt.subplots(
        3, len(families),
        figsize=(5.0 * len(families), 10.5),
        sharex=False, sharey="row", squeeze=False,
        gridspec_kw={"height_ratios": [3.0, 3.0, 1.35]},
    )

    # Use a common scale across each metric row. Error scores retain their
    # existing caps, except log1p-outcome WIS, which is shown in full.
    # Calibration data remain bounded to [0, 1], but the 90%
    # figure gets a little headroom so curves and stars at 1.00 are not clipped.
    row_bottoms = {}
    row_references = {}
    row_tops = {}
    clipped = False
    for metric in METRICS:
        metric_values = summary.loc[summary["metric"].eq(metric), "mean_score"]
        if lower_is_better:
            row_references[metric] = float(metric_values.min())
            min_top = 1e-6 if score_kind == "wis_log1p" else 1.0
            natural_top = max(min_top, float(metric_values.max()) * 1.12)
            row_tops[metric] = (min(natural_top, caps[metric])
                                if caps is not None else natural_top)
            visible_span = row_tops[metric] - float(metric_values.min())
            min_padding = natural_top * 0.01 if score_kind == "wis_log1p" else 1.0
            proposed_bottom = (
                float(metric_values.min()) - max(min_padding, visible_span * 0.10)
            )
            row_bottoms[metric] = max(0.0, proposed_bottom)
            clipped |= bool((metric_values > row_tops[metric]).any())
        else:
            row_references[metric] = float(nominal)
            low = min(float(metric_values.min()), float(nominal))
            high = max(float(metric_values.max()), float(nominal))
            span = max(0.05, high - low)
            row_bottoms[metric] = 0.0
            calibration_ceiling = 1.04 if nominal == 0.90 else 1.0
            row_tops[metric] = min(
                calibration_ceiling, high + 0.10 * span
            )
            if nominal == 0.90 and high >= 1.0:
                row_tops[metric] = calibration_ceiling

    # There are eight metric/horizon contests. Preserve every exact or
    # numerically equivalent tie instead of arbitrarily selecting one row.
    winners = select_overview_winners(
        summary, lower_is_better=lower_is_better, nominal=nominal,
    )
    winner_counts = (
        winners.drop_duplicates(["family", "metric", "horizon_rank"])
        ["family"].value_counts()
    )

    for col, family in enumerate(families):
        family_summary = summary[summary["family"].eq(family)]
        family_observations = observations[observations["family"].eq(family)]
        axes[0, col].set_title(
            f"{SETTING_FAMILY_LABELS.get(family, family)} "
            f"({int(winner_counts.get(family, 0))}/8)"
        )
        axes[1, col].sharex(axes[0, col])

        for row, metric in enumerate(METRICS):
            ax = axes[row, col]
            metric_summary = family_summary[family_summary["metric"].eq(metric)]
            top = row_tops[metric]
            for setting in sorted(metric_summary["setting"].unique(),
                                  key=setting_sort_key):
                g = metric_summary[metric_summary["setting"].eq(setting)]
                raw_y = g["mean_score"].to_numpy(dtype=float)
                shown_y = (np.minimum(raw_y, top * 0.985)
                           if lower_is_better else raw_y)
                style = {
                    "marker": "o",
                    "color": WIS_OVERVIEW_COLORS[
                        (setting_task(setting), setting_is_full(setting))
                    ],
                    "ls": setting_linestyle(setting),
                }
                ax.plot(g["horizon_rank"], shown_y, **style)
                above = (raw_y > top) if lower_is_better else np.zeros_like(
                    raw_y, dtype=bool
                )
                if above.any():
                    ax.scatter(
                        g.loc[above, "horizon_rank"],
                        np.full(int(above.sum()), top * 0.985),
                        marker="^", s=65, color=style["color"], zorder=5,
                    )
            ax.set_ylim(row_bottoms[metric], top)
            ax.axhline(row_references[metric], color="0.45", ls="--", lw=1.6, zorder=0)
            ax.grid(axis="y", alpha=0.18)
            ax.set_xticks(range(len(HORIZON_ORDER)))
            ax.set_xticklabels(HORIZON_ORDER)
            if row == 0:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("Ordinal horizon")

        count_ax = axes[2, col]
        case_observations = (
            family_observations[family_observations["metric"].eq("cases")]
            .rename(columns={"n_obs": "n"})
        )
        _add_countplot(count_ax, case_observations, show_legend=False)
        count_ax.set_ylabel("")

    # Every tied winner is drawn in that exact setting's task/mode colour, in
    # the column where the winning setting belongs.
    family_columns = {family: col for col, family in enumerate(families)}
    for winner in winners.itertuples():
        row = METRICS.index(winner.metric)
        col = family_columns[winner.family]
        color = WIS_OVERVIEW_COLORS[
            (setting_task(winner.setting), setting_is_full(winner.setting))
        ]
        axes[row, col].scatter(
            winner.star_x, winner.mean_score,
            marker="*", s=360, color=color, edgecolor="white", linewidth=1.1,
            zorder=7,
        )

    axes[2, 0].set_ylim(
        0,
        max(
            1.0,
            float(observations.loc[
                observations["metric"].eq("cases"), "n_obs"
            ].max()) * 1.25,
        ),
    )
    axes[0, 0].set_ylabel(f"Cases {score_label}")
    axes[1, 0].set_ylabel(f"Deaths {score_label}")
    axes[2, 0].set_ylabel(
        "Observations", rotation=90, labelpad=28, ha="center", va="center"
    )
    for col in range(1, len(families)):
        axes[0, col].tick_params(labelleft=False)
        axes[1, col].tick_params(labelleft=False)
        axes[2, col].tick_params(labelleft=False)

    handles, labels = _wis_overview_legend(
        all_settings, clipped, f"above displayed {score_label} range"
    )
    handles.append(Line2D([], [], color="0.45", ls="--", lw=1.6))
    labels.append(
        f"best {score_label} across horizons" if lower_is_better
        else f"nominal {score_label}"
    )
    winner_handle = Line2D(
        [], [], marker="*", markersize=17, ls="none", color="0.2",
        markeredgecolor="white", markeredgewidth=1.0,
    )
    winner_label = (
        "best setting at horizon" if lower_is_better
        else "closest to nominal at horizon"
    )
    observation_handles = [
        Patch(
            facecolor="0.82", edgecolor="0.35", linewidth=0.8,
            label="mean observations per setting",
        ),
        MinMaxLegendHandle(label="min-max across settings"),
    ]
    observation_labels = [
        "mean observations per setting", "min-max across settings",
    ]
    # Put the winner before the observation pair. The invisible placeholder
    # reserves the cell beneath it in Matplotlib's column-major legend.
    handles.append(winner_handle)
    labels.append(winner_label)
    handles.append(Line2D([], [], ls="none", alpha=0.0))
    labels.append("")
    handles.extend(observation_handles)
    labels.extend(observation_labels)
    fig.legend(
        handles, labels, loc="lower left", ncol=min(5, len(labels)),
        bbox_to_anchor=(0.085, 0.015), frameon=False,
        handler_map={MinMaxLegendHandle: HandlerMinMaxErrorbar()},
    )
    fig.subplots_adjust(
        left=0.085, right=0.99, top=0.96, bottom=0.17,
        wspace=0.14, hspace=0.34,
    )

    path = config.FIGURES / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Loading and main
# --------------------------------------------------------------------------- #
def load_source_forecasts(source: str, *, select: bool = True,
                          rerun_policy: str = "latest") -> pd.DataFrame:
    """A source's forecasts; by default only the canonical output per setting and date."""
    if source == "Claude":
        forecasts = load_claude_forecasts()
    else:
        forecasts = load_codex_forecasts(
            exclude_files=CODEX_EXCLUDE_FORECAST_FILES,
            exclude_run_ids=CODEX_EXCLUDE_RUN_IDS,
            exclude_dates=CODEX_EXCLUDE_FORECAST_DATES,
            exclude_settings=CODEX_EXCLUDE_SETTINGS,
            exclude_modes=CODEX_EXCLUDE_MODES,
            exclude_tasks=CODEX_EXCLUDE_TASKS,
            exclude_index_rows=CODEX_EXCLUDE_INDEX_ROWS,
        )
    annotated = select_forecast_outputs(forecasts, rerun_policy)
    return annotated.loc[annotated["selected"]].copy() if select else annotated


def main() -> None:
    """The paper's Claude score figures: WIS, WIS on log1p outcomes, 50%/90% coverage."""
    scored = add_scores(augment_with_truth_and_baseline(
        load_source_forecasts("Claude"), load_observations()))
    for kind, nominal in [("wis", None), ("wis_log1p", None),
                          ("calibration", 0.50), ("calibration", 0.90)]:
        path = _plot_score_by_data_setting(scored, kind, nominal)
        print(f"Saved {path.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
