"""Report forecasts whose dates or intervals deviate from the protocol.

Checks the forecasts that enter the evaluation (canonical selection, forecast
dates up to config.LAST_FORECAST_DATE). Nothing is excluded or changed: each
deviation is printed and listed in results/forecast_checks.csv.

  non_sunday_target  the target is not a Sunday, the weekly reporting day
  distant_anchor     the anchor is more than MAX_ANCHOR_GAP days from the anchor most
                     forecasts of the round declared (a stale or unusual data cutoff)
  anchor_not_before  the anchor is not before the forecast date
  horizon_spacing    consecutive targets are not seven days apart
  quantile_order     lo90 <= lo50 <= median <= hi50 <= hi90 does not hold

Run: python scripts/check_forecasts.py
"""
import pandas as pd

import config
import visualize_forecasts as vf

MAX_ANCHOR_GAP = 2   # days; anchors within this of the round majority are not reported


def deviations(forecasts: pd.DataFrame) -> pd.DataFrame:
    f = forecasts.sort_values(["forecast_file", "metric", "horizon_date"])
    majority = f.groupby("forecast_date")["anchor_date"].agg(lambda a: a.mode().max())
    usual = f["forecast_date"].map(majority)
    spacing = f.groupby(["forecast_file", "metric"])["horizon_date"].diff().dt.days
    bounds = f[["lo90", "lo50", "median", "hi50", "hi90"]]
    checks = {
        "non_sunday_target": (f["horizon_date"].dt.dayofweek.ne(6),
                              "target on " + f["horizon_date"].dt.day_name()),
        "distant_anchor": ((f["anchor_date"] - usual).dt.days.abs().gt(MAX_ANCHOR_GAP),
                            "anchor " + f["anchor_date"].dt.date.astype(str)
                            + ", round majority " + usual.dt.date.astype(str)),
        "anchor_not_before": (f["anchor_date"].ge(f["forecast_date"]),
                              "anchor " + f["anchor_date"].dt.date.astype(str)),
        "horizon_spacing": (spacing.notna() & spacing.ne(7),
                            spacing.astype("Int64").astype(str) + " days after previous target"),
        "quantile_order": (bounds.diff(axis=1).iloc[:, 1:].lt(0).any(axis=1),
                           pd.Series("bounds out of order", index=f.index)),
    }
    found = [f.loc[mask, ["setting", "forecast_date", "metric", "horizon"]].assign(
                 check=name, detail=detail[mask]) for name, (mask, detail) in checks.items()]
    return pd.concat(found, ignore_index=True)


def main() -> None:
    tables = []
    for source in ("Claude", "Codex"):
        table = deviations(vf.load_source_forecasts(source)).assign(source=source)
        tables.append(table)
        if table.empty:
            print(f"{source}: no deviations")
            continue
        summary = (table.groupby(["check", "setting", "forecast_date", "detail"])
                   .size().rename("rows").reset_index())
        summary["forecast_date"] = summary["forecast_date"].dt.date
        print(f"{source}: {len(table)} deviating rows (up to {config.LAST_FORECAST_DATE.date()})")
        print(summary.to_string(index=False), "\n")
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    pd.concat(tables, ignore_index=True).to_csv(config.RESULTS / "forecast_checks.csv", index=False)


if __name__ == "__main__":
    main()
