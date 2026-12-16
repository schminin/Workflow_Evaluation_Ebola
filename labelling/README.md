# Labels

Two kinds of labels enter the figures. The figures only read the finished labels; nothing here needs to run to reproduce them. [original_documentation.md](original_documentation.md) keeps the full description of the source audit and of the labelling inputs from the original repository.

## Forecast-method labels (`data/method_labels/`)

For every run that forecast the DRC case and death numbers (alone or within the combined task) and saved an explanation (505 runs, 2026-07-27 to 2026-12-01) and each metric (cases, deaths), an LLM agent assigned the central method, parameter selection, uncertainty, computation, flags, spatial information, confidence and the cited literature. The codebook (`numbers-v2`) and the instructions given to the agents are in [forecast_method_classification_prompt.md](forecast_method_classification_prompt.md).

Two agents labelled all 505 runs independently: Claude (`claude-opus-5-5`) and Codex (GPT-6, GPT-6.2). The paper uses the Claude labels; `label_assignment_comparison` compares the two. Per annotator, `data/method_labels/<annotator>/` holds `method_labels.csv` (one row per run and metric), `literature_labels.csv` (one row per run, metric and cited publication) and `index.csv` (the run index used for labelling, which links the labels to the runs). `Codex/labels/` keeps the original label files, with their evidence excerpts, of the 132 runs from 2026-10-27 on; for the other runs only the exported tables were kept.

To produce new labels, e.g. for later forecast dates (set `LAST_FORECAST_DATE` in `scripts/config.py` first):

1. Run `scripts/collect_source_audit.py`; it writes `results/source_audit/runs.csv`.
2. `python labelling/collect_method_inputs.py` writes one trimmed Markdown input per run (metadata, saved explanation, code the run executed or saved) and their `index.csv` to `labelling/work/inputs/`.
3. Start an agent session (Claude Code or Codex) in the root of this folder and type `Follow labelling/forecast_method_classification_prompt.md for forecast dates FROM to TO.` The agent writes one JSON file per run to `labelling/work/labels/` (format: section *Output* of the prompt). Use one forecast week per session; `--sample validation` (all runs of 2026-10-06) serves as a pilot to check by hand.
4. `python labelling/collect_method_inputs.py --status --from FROM --to TO` checks the label files against the codebook and lists the runs still unlabelled.
5. `python labelling/collect_method_inputs.py --export` writes `method_labels.csv` and `literature_labels.csv` to `labelling/work/`. Add their rows, and the new rows of `labelling/work/inputs/index.csv`, to `data/method_labels/<annotator>/`. The export contains only runs with a label file in `labelling/work/labels/`, so it does not replace the existing tables.

## Source labels (`data/source_rules/`)

The category of every source a run accessed or cited is assigned by rules, not by an agent: `scripts/collect_source_audit.py` classifies URLs by domain (`source_publishers.csv`), publications by DOI, journal and publication type (`source_publication_rules.csv`, `source_publication_journals.csv`, and the cached metadata `publication_metadata.json`) and local files by name (`source_local_filename_rules.csv`). New runs are classified when the pipeline runs again. Two things may need updating by hand:

- Publications missing from the metadata cache: after `scripts/collect_source_audit.py`, run `python labelling/refresh_publication_metadata.py` (queries Europe PMC, Crossref and the DOI handle API), then `scripts/collect_source_audit.py` again.
- Domains without a rule end up as `web_unknown` in `results/source_audit/sources.csv`; add them to `source_publishers.csv`.
