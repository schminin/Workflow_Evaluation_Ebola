# Ebola forecast paper figures

Recreates the result figures of the paper from the forecast and data repositories.

![Experimental design](overview.png)

## Repositories

Clone them next to this folder, all in the same parent directory, with their full history. `scripts/clone_repos.sh` clones each at the commit the figures were made from (listed in `data/repositories.csv`).

| Repository | Content |
|---|---|
| [Ebola-Data-Claude](https://github.com/kilianvolmer/Ebola-Data-Claude) | observed DRC counts, Claude summary agents |
| [Ebola_data_Codex](https://github.com/schminin/Ebola_data_Codex) | all Codex runs: summaries and forecasts of every configuration |
| [Ebola-Forecast-Claude-Numbers](https://github.com/kilianvolmer/Ebola-Forecast-Claude-Numbers), [-Full](https://github.com/kilianvolmer/Ebola-Forecast-Claude-Numbers-Full) | *Counts*, Restricted / Tool Enabled |
| [Ebola-Forecast-Claude-Numbers-Interventions](https://github.com/kilianvolmer/Ebola-Forecast-Claude-Numbers-Interventions), [-Full](https://github.com/kilianvolmer/Ebola-Forecast-Claude-Numbers-Interventions-Full) | *Counts + Report Summaries*, Restricted / Tool Enabled |
| [Ebola-Forecast-Claude-all-data](https://github.com/kilianvolmer/Ebola-Forecast-Claude-all-data), [-Full](https://github.com/kilianvolmer/Ebola-Forecast-Claude-all-data-Full) | *All-data*, Restricted / Tool Enabled |
| [Ebola-Forecast-Claude-no-limits](https://github.com/kilianvolmer/Ebola-Forecast-Claude-no-limits) | *Do-it-all*, Claude Opus 5 |
| [Ebola-Forecast-Claude-Numbers-Base](https://github.com/kilianvolmer/Ebola-Forecast-Claude-Numbers-Base), [-Full](https://github.com/kilianvolmer/Ebola-Forecast-Claude-Numbers-Base-Full) | baseline-aware prompt, *Counts*, Restricted / Tool Enabled |
| [Ebola_Forecast_Opus](https://github.com/kilianvolmer/Ebola_Forecast_Opus), [Ebola_Forecast_Fable](https://github.com/kilianvolmer/Ebola_Forecast_Fable) | *Do-it-all*, Claude Opus 5.5 / Fable 5.1 |

Each Claude forecast repository holds both task setups (`forecasts/numbers`: Isolated Task, `forecasts/all/numbers`: Combined Task). `data/` holds what is not in these repositories: the forecast-method labels by Claude and Codex, the source-classification rules with cached publication metadata, and the repeated 2026-09-08 forecasts. [labelling/README.md](labelling/README.md) describes how these labels were made and how to make new ones.

## Run

The figures are frozen by [scripts/config.py](scripts/config.py): forecasts and agent runs after `LAST_FORECAST_DATE` (2026-12-02) and observations after `LAST_OBSERVATION_DATE` (2026-11-29) are ignored, and the observations are read from the commit `OBSERVATIONS_COMMIT` of Ebola-Data-Claude, so later corrections do not change them either. Needs Python 3.12 and git.

```bash
pip install -r requirements.txt
python scripts/run_all.py            # or run the steps below one by one, in this order
```

1. `check_forecasts.py`: prints forecasts with non-Sunday targets, distant anchors, irregular target spacing or unordered quantiles
2. `visualize_forecasts.py`, `visualize_predictions_vs_observations.py`, `analyze_codex_biorisk.py`
3. `collect_forecast_wis.py`, `collect_persistence_baseline.py`, `collect_inarch_baseline.py` (about 30 min), then `visualize_wis_overview.py`, `visualize_wis_baseline_prompt.py`
4. `visualize_stochastic_repetitions.py`, `visualize_newer_models.py`
5. `collect_source_audit.py`, `collect_summary_citations.py`, `analyze_forecast_success.py`, then `visualize_source_count_vs_wis.py`, `analyze_forecast_methods.py`, `visualize_claude_sources_methods.py`
6. `compare_method_annotations.py`

The figures are written to `results/figures/` (and `results/figures/Supplement/`) under the names the paper uses; intermediate tables go to `results/`.
