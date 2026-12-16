"""Run every step in order; the paper figures end up in results/figures/.

Run: python scripts/run_all.py [--skip-inarch]
  --skip-inarch reuses results/baselines/inarch_*.csv (the INARCH fit takes ~30 min).
"""
import subprocess
import sys
from pathlib import Path

STEPS = [
    "check_forecasts",                        # deviations from the forecast protocol
    "visualize_forecasts",                    # WIS and coverage by configuration
    "visualize_predictions_vs_observations",
    "analyze_codex_biorisk",
    "collect_forecast_wis",                   # tables for the WIS overview figures
    "collect_persistence_baseline",
    "collect_inarch_baseline",
    "visualize_wis_overview",
    "visualize_wis_baseline_prompt",
    "visualize_stochastic_repetitions",
    "visualize_newer_models",
    "collect_source_audit",                   # tables for the source and method figures
    "collect_summary_citations",
    "analyze_forecast_success",
    "visualize_source_count_vs_wis",
    "analyze_forecast_methods",
    "visualize_claude_sources_methods",
    "compare_method_annotations",
]

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    for step in STEPS:
        if step == "collect_inarch_baseline" and "--skip-inarch" in sys.argv:
            continue
        print(f"\n== {step}", flush=True)
        subprocess.run([sys.executable, str(here / f"{step}.py")], cwd=here.parent, check=True)
