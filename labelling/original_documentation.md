# Original documentation (reference)

Copied verbatim on 2026-12-16 from `evaluate_Ebola_forecasts/scripts/` (`README.md`, sections *Source consultation audit* and *Forecast methods*, and `source_audit_manual_review.md`), which will not be kept. It describes the source audit and the method-labelling inputs in full. Script paths, options and output tables it names belong to that repository; here the scripts are `scripts/collect_source_audit.py` and `labelling/collect_method_inputs.py` (see `labelling/README.md`), and some options and tables were dropped.

## Source consultation audit

`collect_source_audit.py` inventories the sources documented in the eight
summary-agent workflows and the downstream forecast-agent workflows. It reuses
`collect_token_usage.py` to map task outputs to sessions, settings and dates,
then parses the original tool calls and results itself. `source_audit.py`
contains the extraction and classification rules. Neither script executes
recorded commands or visits the source websites.
[`source_audit_manual_review.md`](source_audit_manual_review.md) records a hand
check of extracted evidence against the original logs.

The evidence for each run comes from up to three kinds of input file:

| input | Claude | Codex | evidence flags |
| --- | --- | --- | --- |
| tool logs | session transcripts (`*.jsonl`) in `Ebola-Forecast-Claude-<setting>/transcripts/` or `Ebola-Data-Claude/transcripts/`, plus the transcripts of helper agents the session launched | `events.jsonl` (shell commands) and `session/**/*.jsonl` (rollouts, including web-tool calls) in the run's folder | `search_result`, `accessed`, `access_attempted`, `access_failed`, `indirect_reference` |
| saved explanation (forecasts only) | `Ebola-Forecast-Claude-<setting>/reasoning/<date>_<task>-forecast*.md`; for the all task also `forecasts/all/reasoning/<date>_all-forecast*.md`; for do-it-all also `forecasts/all/methods/<date>*.md` | the `reasoning_files` of the run's entry in `forecasts/index.jsonl` | `cited` |
| input manifest (Codex only) | — | `input-manifest.json` in the run's folder | `available` |

A Codex run's folder, under `Ebola_data_Codex/`, is the
`audit_dir` of its `forecasts/index.jsonl` entry for forecasts and
`data/agent-runs/<run_id>/<phase>/<task>/` for summaries.

From the tool logs, only tool calls and the results returned to the model are
parsed; the model's own prose and thinking are ignored. The *saved explanation*
(also called the reasoning file, as in `reasoning_files`) is the Markdown file
a forecast agent writes alongside its forecast, not the model's internal
reasoning. Summary agents save no explanation, so they never get `cited`, and
Claude runs have no manifest, so they never get `available`. The sources Claude's
web-facing summary agents cite in their output are collected separately by
`collect_summary_citations.py` (see the combined Claude source/method figure). For every event,
`source_events.jsonl` records the file and line it came from.

`forecast_reasoning.py` supplies the shared explanation-discovery rules for the
source audit, method-labeling inputs, and method-analysis coverage. For Claude,
all Markdown explanations under `reasoning/` (including subdirectories) and
`forecasts/<task>/reasoning/` or `forecasts/<task>/methods/` are eligible; the
singular `forecast/` layout is also supported. The legacy `methods/` location
applies to every setting, not only do-it-all. Filenames need not contain
`-forecast`: the forecast date is taken from the filename or nearest dated
parent, and the task from a task directory or an unambiguous filename token.
Bare dates suffice for the single-task do-it-all setting. Undated shared files
are not assigned to historical runs. The latest `_vN` version is kept for each
document within its directory, preserving additional explanations in other
directories. Codex uses the explicit paths in its run index. Saved Python scripts
also contribute through the code handling described below; JSON results are not
treated as explanations or scripts.

```bash
# Complete available corpus and exportable PNG/SVG figures.
.venv/bin/python scripts/collect_source_audit.py
.venv/bin/python scripts/visualize_source_audit.py

# Quick sample for testing; --source, --date and --task can be repeated.
.venv/bin/python scripts/collect_source_audit.py --source Claude --date 2026-09-08 --task numbers --output-dir /tmp/source-audit-sample
.venv/bin/python scripts/visualize_source_audit.py --audit-dir /tmp/source-audit-sample

# Provenance/denominator regression checks, using synthetic non-biological inputs.
.venv/bin/python -m unittest discover -s scripts -p 'test_source_audit.py'
```

Outputs are under `results/source_audit/` (or `--output-dir`). Regeneration
replaces that output directory's named tables and figures, not the input records.

| file | meaning |
| --- | --- |
| `runs.csv` | one row per selected/final task attempt, including missing-log rows; model, phase, date, task, setting, mode and coverage, plus the paths of its tool logs (`log_files`) and saved explanations (`reasoning_files`) |
| `sources.csv` | normalized URL/local-path catalogue of the sources with run evidence, with a mutually exclusive source category plus publisher, material and topic-hint classifications |
| `source_events.jsonl` | evidence ledger: run/source IDs, evidence type, original locator, the tool log, explanation or manifest it came from (`evidence_file`) and its 1-based line, timestamp, tool-call ID, indirect parent, available input hash |
| `run_sources.csv` | one row per run and source with independent evidence flags; repeated reads do not inflate source counts |
| `run_cited_categories.csv` | distinct run/category citations, including recognised filenames whose exact path remains unknown; no invented source IDs |
| `category_summary.csv` | run percentages by evidence type, model, stage, setting, mode and prompt scope, for each `dimension`: the headline `source_category`, publisher type, material and topic hints |
| `accessed_source_examples.json` | up to three distinct, frequently accessed source IDs per source category for Claude and Codex; it contains direct `accessed` evidence only |
| `summary_agent_category_summary.csv` | direct access percentages for every source category, model and each of the eight summary agents |
| `accessed_sources.csv` | every directly accessed source, one row per logged run and source, with the run (model, stage, agent, setting, mode, task, date) and the source's classification; filter by `stage`, `setting` (e.g. `do-it-all`) or `source_category`. Log and reasoning file paths are in `runs.csv` |
| `publisher_summary.csv` | accessed publishers/hosts, run frequencies and distinct source IDs |
| `source_count_summary.csv` | median and interquartile range of accessed source IDs per logged run, separately for local and web inputs |
| `source_overlap.csv` | external URL/DOI overlap for corresponding forecast dates, settings, modes and tasks |
| `screening_inventory.csv` | recorded screening claims in the current summary-agent snapshots, with their source category; kept out of the run evidence and `sources.csv` |
| `extraction_issues.csv` | missing results, ambiguous commands, malformed records, unresolved references and data paths outside the workspace to inspect |
| `unclassified_cited_domains.csv` | domains of web sources cited in forecast explanations/generated Python that no classification rule claims (`web_unknown`), with the number of citing runs, distinct sources and an example URL; review them and add them to `source_publishers.csv` |
| `generated_python_files.csv` | generated Python scanned for each forecast run: code filename, saved-file or historical-write origin, evidence file/line, content SHA-256, and distinct cited web-source count |
| `audit_metadata.json` | output schema version, filters and extraction scope |
| `local_references.csv` | every detected local reference with its original text and location, separate path-resolution and category-classification status/rules, sorted candidate paths, source ID if identified, and artifact date/version where applicable |
| `unresolved_local_references.csv` | only references whose category cannot be assigned (`classification_status=unresolved`, empty `source_category`); known current/future outputs are excluded; no manual annotations |
| `local_reference_metadata.json` | resolver version and SHA-256 fingerprints of the saved inputs and resolver code |
| `figures/` | source-category access comparisons, a separate eight-summary-agent heatmap, and the forecast citation figures (by task, by setting, and provenance of cited web sources), in PNG and SVG; publisher/material diagnostics remain in the CSV tables |

Evidence flags overlap: one source can carry several flags in the same run. The
input each flag comes from is given in brackets.

* `available` (input manifest): listed in the Codex run's input manifest; this
  does not establish that the file contained useful data or was read. The
  manifest's size/hash remain recorded.
* `search_result` (tool logs): appeared in a result list returned by a search
  tool: the links of a Claude `WebSearch`, Codex web results that were not
  opened, and the file lists returned by Claude's `Grep` (file-name and count
  modes); shell `rg -l` listings do not count. A snippet from a web search does
  not count as opening the source. URLs the model writes itself, in its prose or
  its explanation, are never search results.
* `accessed` (tool logs): a supported tool returned content or completed an
  identifiable read: Claude `Read`, `WebFetch`, `Grep` passages and `Bash`
  reads; Codex shell commands and web results it opened (`open`, `click`,
  `find`). Partial reads, extracted webpage summaries and reads of literal file
  paths in inline Python scripts (`python -c` or a heredoc) are included;
  matching passages returned by Claude's `Grep` or a shell `rg`/`grep` count as
  partial access, file names and match counts do not. Full-text reading is not
  implied. Success is judged by the tool's error status or exit code, plus error
  lines naming the file; error wording inside returned file content (e.g. a
  summary noting "HTTP 402") is not a failure. WebFetch results count as failed
  when their opening text reports an error.
* `access_attempted` / `access_failed` (tool logs): one of the same tool calls
  lacked enough returned evidence to establish access (e.g. empty output, a
  download written to a file, a truncated multi-file read, no recorded result),
  or explicitly failed/returned unusable content.
* `indirect_reference` (tool logs): a URL or report file name appeared inside
  local content a tool returned, such as a prepared summary or previous
  explanation. This does not establish access to the original document.
* `cited` (saved explanation/generated Python): an explicit URL, local path, recognised filename or resolvable web
  citation anywhere in the run's saved forecast explanation, including code blocks. Codex
  citation markers such as `turn0search3` are resolved to URLs through the same
  run's web results in its tool logs. This establishes stated reference, not
  influence. Literal HTTP(S) URLs in the run's generated Python files also count,
  including comments and strings. Python is never executed, dynamically assembled
  URLs are not evaluated, and local paths inside separate Python files do not add
  local-source citations. Repeated URLs across reasoning and code count once per
  run/source. Code citation does not establish web access or script execution.

`forecast_code.py` associates Python with its generating forecast. Codex uses
the forecast index's `reasoning_code_files`. Claude scans `reasoning/`,
`forecasts/`, and `scripts/` within the setting repository, requiring the exact
forecast date (filename first, otherwise nearest dated parent) and a task folder
or unambiguous task token. The single-task do-it-all setting needs only the date.
Latest `_vN` variants are selected per filename family. Data-input directories
are excluded. Successful Claude full-file Write or cat/heredoc records, with
subsequent recorded edits, supply snapshots of undated or unpreserved generated
scripts. Shared undated files are never backfilled from a later checkout;
arbitrary transcript text, reads and inline Python execution are not citations.
The generated-Python inventory retains content hashes and provenance; `runs.csv`
lists `generated_python_files` and `n_generated_python_files`. The citation
analysis cohort continues to require a saved explanation, so adding code evidence
does not change local-source denominators.

Local citation resolution is implemented in `local_citations.py`. It detects
Markdown links, quoted filenames and path-like tokens throughout the explanation,
including code blocks. Web URLs and their Markdown labels are removed before
local candidate extraction. Bare names and abbreviated paths are matched against
paths recorded **for the same run** in tool evidence or an input manifest, plus
explicit workspace paths in that run's explanation files. Citation and indirect
reference events cannot expand this recorded-file inventory. No current data
directory is searched, and no basename is matched across unrelated runs or
repositories. An explicit workspace path is a stated citation; it does not
establish file existence or access.

One exact path or unique suffix match resolves a reference's path. Multiple
matches, unmatched names, directories and glob/brace/dynamic expressions are
not guessed or expanded. `reason_code` is a fixed code selected by the program,
and `candidate_paths` is a sorted JSON list computed from the run inventory.

Category assignment is separate. `source_local_filename_rules.csv` contains
the exact, case-sensitive filename allowlist for eight prepared summaries,
the mobility README and named mobility tables, the DRC/Uganda numerical tables,
and named metadata/inventory files. These rules take precedence over broader
path heuristics, so `README_bdbv2026_mobility_data.md` is `mobility_data`.
For example, bare `context_summary.json` can be classified as `prepared_summary`
even when `resolution_status=unresolved` and `resolved_path` is empty. An
arbitrary `*_summary.json` or generic `README.md` requires additional path
evidence. Recognised filenames do not imply file existence, access or a unique
source identity.

`classification_status` is `classified`, `unresolved`, or `excluded`;
`classification_rule` records the deterministic rule. The unresolved CSV uses
**category classification**, not exact-path resolution: it contains only rows
with no assignable category, excluding known outputs. The complete table retains
all rows, including excluded outputs and classified references with unknown
paths. All fields are generated from scratch; these CSVs are not manually
annotated catalogues.

For reasoning `.md` and forecast `.csv` files, the date is extracted from the
filename and the explicit `_vN` suffix is preserved (`unsuffixed` means no suffix,
not a verified content version). A missing older version is never substituted
with the latest available version. Current/future dated artifacts are exported
with status `excluded` and do not become previous-forecast citations, except for
same-day files established as existing inputs by the input manifest or by tool
evidence under `prior_forecasts/`. This preserves a mounted same-day reasoning
input when the run writes a new `_v2` explanation.
Undated reasoning/forecast artifacts remain unresolved. Summaries and preprocessed
data retain repository/path identity without weekly or content-version tracking.

Python `.py` references use their filename date, or the nearest dated parent
directory when the filename has none. Valid `YYYY-MM-DD`, `YYYY_MM_DD` and
`YYYYMMDD` dates are recognised. A date equal to the forecast date marks an
excluded current output; an earlier date assigns `previous_forecast`; a future
date is excluded. Undated scripts remain uncategorised even if their path is
known. Multiple dates in the selected component remain unresolved unless one
matches the current forecast date, which establishes a current output. The
same-day mounted-input exception for reasoning/CSV files does not apply to
Python files. `artifact_date_source` distinguishes filename and directory dates.

`citation_categories.py` combines classified local references with web citations
for the category summaries, citation figures and source-effect analyses. Each
run/category counts once, including category-only references. Identified-file
counts (`source_id`, `n_sources_cited`) still require a resolved path; category-only
references never create access evidence. `runs.csv` also records
`n_cited_categories`. Publisher/material diagnostics use identified sources.

The full collector updates citation flags and exports these tables automatically.
To reproduce only the local-reference tables from an existing audit:

```bash
.venv/bin/python scripts/collect_local_references.py
```

Use `--output-dir /tmp/local-reference-check` for an independent reproducibility
check. Identical saved inputs and code produce identical CSVs; the metadata JSON
records input and filename-rule hashes without a generation timestamp. This standalone command
does not update the audit's citation flags or downstream figures. After changing
resolution rules, rebuild those with:

```bash
.venv/bin/python scripts/run_pipeline.py --from collect_source_audit --skip collect_method_inputs
```

The principal percentage is **runs with documented access in a category / runs
with tool logs**. Missing logs produce missing counts, not zero access. Citation
percentages instead use runs with saved explanations, and availability
percentages use runs with manifests. The `all_runs` cohort describes the whole
corpus; the `matched_forecasts` cohort keeps only forecast date, setting, mode
and task combinations with logged runs from both models, and takes the latest
run per model in each, so repeats cannot overweight one model.
The broad setting figures pool individual tasks;
the run tables retain task/date detail. No exclusions used only for forecast
scoring are silently applied to this descriptive audit.

The access figures show documented direct `accessed` evidence, the citation
figures (below) show `cited` evidence, and `external_source_evidence_matched`
compares the evidence types. Category labels pair the run percentage with the
number of distinct source IDs, and arrange categories from local workspace
inputs to external web sources. Every `data/...`, `reasoning/...` or other local
locator is assigned to a local-material category, regardless of its original
publisher. A `data/...` path outside the agent's workspace is not a local
input: a file inside a downloaded GitHub archive (`<owner>-<repo>-<sha>/`) is
recorded as that repository's file, provided the run has evidence for that
repository, and any other such path is logged as a `path_outside_workspace`
extraction issue. Forecast figures pool X, Facebook, Reddit, other social media and
YouTube as **Social media**; the CSV tables and summary-agent figures retain the
five distinct categories. Web repositories are split into data, code and
unknown-content categories. External model outputs have a separate category;
peer-reviewed journal classification uses presumptions from journal-specific
URL/DOI rules or journal-identity metadata, labelled **presumed**.
The tables retain the distinction in `peer_review_status`. All source figures pool
identified miscellaneous web sources and unclassified web sources as
**Other web sources**, counting each run once even if it cites or accesses both.
The combined Claude source/method figure uses a broader **Other web / social**
row: repository URLs with unknown content, all social-media platforms,
`other_web` and `web_unknown`. The raw audit categories remain separate.

Which sources a forecast used is approximated by references in its saved explanation
and web URLs in its generated Python. This is stated
reliance, not influence on the forecast. `forecast_citations_by_task` and
`forecast_citations_by_setting` show the % of runs with a saved explanation
that cite each category; `forecast_citations_by_setting_claude` and
`forecast_citations_by_setting_codex` show each model's settings alone.
`forecast_citation_provenance` splits the cited web
sources by the strongest evidence in the same run's tool logs that it saw
them: opened, opening
failed or unconfirmed, seen inside a prepared input such as a summary, search
result only, or no trace. "No trace" may come from the model's own knowledge,
a fetch inside a script (not recorded), or another URL for the same document;
most are on websites the run never touched.

The audit calls all eight upstream roles **summary agents**: context, NPI,
pharmaceutical, spread, news, social media, flexible research and mobility.
News and social media belong to the weekly web-research phase, flexible
research to the flexible web-research phase, context, NPI, pharmaceutical and
spread to the report-summaries phase, and mobility to the mobility-summary
phase. `summary_agent_source_categories.png` shows their access patterns
separately instead of pooling them under a generic preparation label. In a
filtered audit (`--task`), the pooled summary figures name the agents they cover.

Only final/selected task attempts are included. Orchestrator work, earlier
(failed) attempts and `Claude_stochastic_repetitions` are outside this audit.
Linked helper transcripts are included; latest transcript versions are selected
by the `collect_token_usage.py` inventory, and duplicate tool results within a
transcript are ignored. Reads/citations of dated forecasts and explanations on or after the
run's date are excluded as output/self-checks. Undated methods artefacts remain
in the catalogue.

`source_category` is the mutually exclusive field intended for the headline
comparison. It separates named social platforms, presumed peer-reviewed journal publications,
preprints, WHO, non-WHO public-health authorities, news, humanitarian sources,
other academic research, external model outputs, repository data/code/unknown content, methods and
teaching material, other identified web sources, and named types of local
input. *Methods / teaching material* covers textbooks, course notes and
tutorials (e.g. *Forecasting: Principles and Practice*); package documentation
stays under repository code/documentation. The raw `other_web` category pools publisher
types that are each too rare for a category of their own: Wikipedia
(`encyclopedia`), government and intergovernmental bodies outside public health
(`government`, e.g. IGAD, the UN Secretariat, the World Bank), blogs and forums
(`blog_forum`, e.g. Substack, Discourse) and companies and think tanks
(`company_thinktank`); `publisher_type` keeps them apart. The displayed
**Other web sources** row also includes `web_unknown`: sources for which no
classification rule matched. The audit keeps `web_unknown` separately, labelled
*Unclassified web sources* when inspected, so missing classification can still
be reviewed. Neither label is a judgement of source quality.
The existing publisher and material fields remain
available for finer inspection. Local inputs are separated into prepared
summaries, previous forecasts, epidemiological data, mobility data,
metadata/inventories (screening lists, manifests, and the run reports a summary
agent leaves for the next run, e.g. `run_output_<date>.json`), local
public-health reports, referenced reports, and other local files. *Other local
files* is the catch-all for any workspace file that no other rule claims, such as
forecast-score files (`forecast_scores`, `forecast_overlay`); the current corpus
has none.
Epidemiological data is tabular: local CSV/TSV/XLSX files that no mobility,
forecast-evaluation or metadata rule claims, which in the current corpus are all
case/death series. Local public-health reports are the PDF reports in the INSP,
Africa CDC and WHO folders, sitreps included, whatever their file name (the INSP
sitreps are saved as `<date>_INSP_report.pdf`). Referenced reports are not
files: when a prepared summary returned to an agent lists a report's
`"file_name"`, the audit records it as an `indirect_reference` to
`data/referenced_reports/<file_name>`, a path that does not exist on disk. They
can therefore never be `accessed`, and the access figures leave them out; the
tables count them as indirect references. The forecast figures also leave out
local public-health reports and other local files, which no forecast run
accessed or cited; the summary-agent figures keep them. Many name the same document as a PDF
in the report folders, but they keep separate source IDs. `repository_unknown`
still has a separate displayed row: the repository is identified, but the cited
URL does not establish whether it supplies data or code.

**Web data repositories** covers web-hosted datasets and dashboards. Tabular
CSV/TSV/XLSX paths, including sitrep-derived data, take precedence over a
`sitrep` keyword. News pages on data hosts are classified as news; blog, about
and narrative pages are other research or other web sources according to the
publisher. Explicit code files remain code even on a data host.
**External forecasts / model results** (`external_model_output`, material
`model_output`) covers identified live estimates, forecasts, evaluations and
risk assessments: the [BVDOutbreakSize result pages](https://epiforecasts.io/BVDOutbreakSize/stable/),
its `results-*` releases, and [EPISTORM outbreak risk reports](https://epistorm.github.io/EBV2026/report_03_international.html).
This uses specific project/path rules. API documentation stays under code;
research methods and limitations pages stay under other research. A generic
model repository or a modelling keyword alone does not establish a model result.
**Public-health agencies excluding WHO** excludes WHO and its regional offices,
including PAHO, which are grouped under WHO.

Classification uses explicit host/path rules; unknowns remain visible. The
publisher of a web source comes from the hand-reviewed list
[`source_publishers.csv`](source_publishers.csv) (`domain,publisher,publisher_type`):
a domain covers its subdomains, and the most specific listed domain wins (e.g.
`rw.usembassy.gov`, health notices, over `usembassy.gov`, government). A
domain is added only once its publisher has been identified;
`unclassified_cited_domains.csv` and `summary_citation_unclassified_domains.csv`
list the cited domains still missing. PAHO, the WHO Regional Office for the
Americas, counts as WHO. `journal_publication` contains **presumed** peer-reviewed
publications. There is no article-specific decision catalogue and no automatic
`confirmed` status.

Academic identification uses the publisher/domain registry, known journal hosts,
scholarly URL paths and identifiers. Journal policies and URL rules, together with
cached metadata, determine whether an article qualifies for a peer-review presumption.
The category `academic_research_other` covers academic material outside the
`journal_publication` and `preprint` categories: both publication candidates with
`peer_review_status=unconfirmed` and non-article academic pages with
`peer_review_status=not_applicable`. A homepage's status is not `confirmed`.
This category was formerly named `academic_research_nonjournal`; the rename changes
no allocations. Saved baselines retain the historical name, which the allocation
comparison normalizes when reading them.

Classification runs offline in this order:

1. Keep local inputs local. For web sources, classify social platforms, known
   external-model result paths, repository data/code, software documentation,
   WHO/other public-health agencies, news, humanitarian publishers, educational
   sites and other recognized publisher categories before publication assessment.
   Specific OSF `/preprints/` and CDC Emerging Infectious Diseases article paths
   take precedence over the generic repository/agency category. Model outputs use
   the existing named-project/path rules; a generic modelling keyword is insufficient.
2. Assess only plausible scholarly candidates: recognized preprint hosts/routes,
   DOI/PMC/PubMed identifiers, configured article URL rules, or article/content/
   publication/paper paths on scholarly sites. Journal homepages, author instructions,
   and project discussion pages are `not_applicable`, even when their source category
   is `academic_research_other`. Skipped sources are never passed to the
   publication assessor or sent to its metadata refresher.
3. Recognized preprint hosts and cached destinations/types identify the cited version
   as `not_peer_reviewed` / `preprint`. A later journal version never changes that label.
4. URL exclusions, cached article types (including publisher types), and leading title
   labels such as *Comment*, *Editorial*, *Opinion*, *Author Correction*, *News* or
   *Retraction* block presumption. They stay `unconfirmed`: a content label is not
   proof that an item never received review.
5. Match journal-specific URL/DOI rules, metadata-qualified Springer/BMC DOI families,
   or exact journal ISSNs with article metadata. Matches are `presumed` and become
   `journal_publication`, unless `--confirmed-only` is supplied. Mixed-content journals
   such as Lancet require a specific research/review type. Unmatched candidates stay
   `unconfirmed` / `academic_research_other`.

The authoritative inputs are [`source_publication_rules.csv`](source_publication_rules.csv)
and [`source_publication_journals.csv`](source_publication_journals.csv), with the saved
machine-fetched metadata cache. The removed `source_publication_reviews.csv` is retained
only in the before-change baseline for provenance, and is never read by classification.

Coverage includes the PLOS, Nature, BMC and Royal Society journals already listed,
Epidemics and other infectious-disease journals, The Lancet, The Lancet Infectious
Diseases, The Lancet Global Health, NEJM, PNAS, Emerging Infectious Diseases,
Eurosurveillance, Pan African Medical Journal, Viruses, PLOS Digital Health,
Emerging Microbes & Infections, International Journal of Forecasting, Cell Reports
Medicine, Infectious Medicine, Journal of Tropical Medicine, Clinical Infectious Diseases,
Scientific Data, PeerJ, Journal of Infection and Public Health, Frontiers in Virology,
Frontiers in Pharmacology, Epidemiology, and further
epidemiology and statistical journals. The two CSVs are the authoritative coverage lists.
Nature's `d41586-*` magazine identifiers are excluded. The URL CSV contains an
exact normalized host, a regex matched against the **entire decoded URL path**,
action (`presumed` or `exclude`), journal, rule ID, evidence URL, notes and optional
`require_research_type` and `require_journal_metadata` (`true`/`false`, default `false`).
Exclusions precede presumptions regardless of row order. Query strings are not
matched; PLOS article `id` queries and supported publisher `/doi/` paths already
normalize to DOI URLs. Add separate rules for publisher and DOI forms when needed.
Broad publisher hosts and generic DOI/PubMed/PMC URLs are not allowlisted.
Springer's `10.1007/sNNNNN-*` and legacy `10.1007/BF*` journal DOI families,
and BMC's `10.1186/sNNNNN-*` and legacy ISSN-based families, use
`require_journal_metadata=true`: exact-identifier metadata must include a journal,
ISSN and journal-article/research/review type. This covers additional journals
without a row for every journal or article. Book/chapter and conference-proceedings
metadata cannot satisfy that requirement; editorial/letter/title exclusions still
take precedence. A Springer host or DOI prefix by itself is insufficient. The
journal-policy CSV matches exact print/electronic ISSNs from metadata, with a
policy evidence URL. For Lancet journals, generic PubMed `Journal Article` and
Crossref `journal-article` labels are insufficient: the record needs a specific
research/review type, and any comment, letter, editorial or correction type blocks
presumption. Types can be incomplete, so some real research remains unresolved.
NEJM's `oa`/`ra`/`sa`/`sr` DOI families identify original articles, review articles,
special articles and special reports directly. Correspondence (`c`), editorials (`e`)
and perspectives (`p`) do not receive that URL-based presumption.

[`resolve_publication_metadata.py`](resolve_publication_metadata.py) refreshes
`results/source_audit/publication_metadata.json` using public Europe PMC metadata
in batches, Crossref metadata for missing DOIs, and the DOI Handle API's registered
destination URL. PLOS's public search API supplies structured article types for every
eligible PLOS DOI (including DOIs found through PMC/PubMed), matched by exact DOI,
in batches of 20. This distinguishes Opinion, Perspective and other content types
without hand-written article exceptions. The journal-policy CSV optionally lists
`excluded_article_types` (lowercase labels separated by semicolons): Global Public
Health Opinions and Biology Perspectives are not routinely externally reviewed;
Computational Biology Perspectives retain the journal presumption. Content labels
are therefore interpreted with their journal policy. It can be refreshed separately with
`--publisher-types-only`. CDC EID article/PDF/figure/table paths supply a DOI lookup
key from their volume, issue and manuscript number; the metadata API must return
that exact DOI before it is used. This resolves the DOI without downloading the publisher's full
article. Every metadata match must reproduce the requested DOI, PMCID or PMID;
there is no fuzzy title matching. Related-version links are ignored. Only exact
cited-version identifiers enrich classification; source IDs, original titles,
locators and logged access/citation events stay intact. `classification_locator`
records the original URL that supplied a source decision, so online refreshes
preserve agency/repository precedence even if its canonical ID is a DOI. Trailing quote characters
left by log extraction are removed for identifier lookup only. Springer/BMC article
PDF and numbered figure/table routes use the parent article DOI; the `.pdf` filename
extension is not sent as part of that DOI. Recognized OUP article-code DOI links
with an appended numeric webpage ID also use the underlying DOI for lookup. These
repairs preserve the original URL-based source IDs and evidence counts.

The metadata cache is not tracked by Git. Keep it
with the audit outputs for reproducibility; its SHA-256 is recorded in audit metadata.
Successful records refresh after 30 days, missing records after 7 days, and request
errors are retried on the next refresh. Temporary failures preserve previous
successful metadata. The collector and tests otherwise work offline; absent cache
entries remain unresolved unless an existing URL rule suffices. Metadata is current
at lookup time, not a reconstruction of what was known on the forecast date.

`sources.csv`, `accessed_sources.csv` and `summary_citations.csv` export
`peer_review_status`, `peer_review_basis`, `peer_review_journal` and
`peer_review_evidence_url`, plus `publication_identifier`, `publication_doi`,
`publication_resolved_url`, `publication_metadata_title`, `publication_article_types`,
`publication_metadata_journal`, `publication_metadata_issns`,
`publication_metadata_evidence_url`, `publication_metadata_checked_at`,
`publication_resolution_status` and `publication_resolution_error`, plus the separate
`publication_publisher_types`, `publication_publisher_type_evidence_url` and
`publication_publisher_types_checked_at` fields.
Rule IDs distinguish direct/resolved URL presumptions, ISSN matches, content exclusions and unmatched candidates. Missing titles do not block a URL
presumption; unlabelled editorials or corrections can therefore be false positives.
A later exception title observed in the logs overrides a generic earlier title.
This heuristic is not a systematic retraction or historical publication-status audit. `unconfirmed` does not mean `not_peer_reviewed`.

Every collection regenerates these review and maintenance outputs:

| Output | Purpose |
| --- | --- |
| `publication_classifications.csv` | Start here: every scholarly source URL, title, status, rule/evidence, inclusion in the peer-review group and cited/accessed run counts |
| `publications_not_peer_reviewed.csv` | Only the explicit `not_peer_reviewed` status (including recognized preprint-host URLs); does not include unresolved items |
| `publication_review_summary.csv` | Counts of source URLs by status, including accessed and cited subsets |
| `publication_review_queue.csv` | Unconfirmed scholarly sources and reasons, prioritized by cited/accessed run counts |
| `publication_rule_gaps.csv` | Unmatched URLs grouped by host or DOI registration prefix, with counts and examples for rule maintenance |
| `publication_journal_gaps.csv` | Resolved journal identities still missing a usable policy/rule, including ISSNs and example URLs |
| `publication_content_exclusions.csv` | Comments, letters, editorials, corrections and other content exceptions; kept unconfirmed because their type alone does not establish absence of review |

These are URL counts, not counts of unique papers. Edit journal rules for recurring
groups; do not annotate individual articles. Neither rule CSV is modified by the collector. Metadata records their SHA-256 hashes and
whether presumed publications are included. Online metadata lookup never counts
as evidence that a forecasting agent accessed or cited an article.

For review in a spreadsheet, open `publication_classifications.csv` and filter
`peer_review_status`. To see everything excluded from the plotted peer-review
group, filter `included_in_peer_review_group` to `False`: this includes both
unresolved sources and those marked not peer-reviewed. Those are different claims.
The `n_cited_runs` and `n_accessed_runs` columns prioritize frequently used sources.
Generated review outputs are replaced on rerun. Durable changes belong in reusable
rules or metadata adapters, not manually edited output rows. The unresolved queue
contains only candidates with `peer_review_status=unconfirmed`; non-article research
pages are visible in `publication_classifications.csv` with `not_applicable`.

To rebuild tables and compare allocations **without recreating figures or effect analyses**:

```bash
.venv/bin/python scripts/collect_source_audit.py
.venv/bin/python scripts/collect_summary_citations.py
.venv/bin/python scripts/compare_source_allocations.py \
  --before results/source_audit/baselines/before_publication_rule_only
```

The comparison writes `results/source_audit/allocation_changes/`:

- `allocation_counts.csv`: before/after URL counts and distinct run/source citation
  counts, separately for the complete web inventory, forecast citations and summary citations.
- `changed_source_allocations.csv`: every URL whose source category changed, with
  previous/new decisions, metadata evidence and citation counts.
- `changed_publication_decisions.csv`: also includes status/basis changes within
  the same category, including former confirmations now treated as presumptions.
- `category_transitions.csv`: totals for each source-category transition.
- `cohort_citation_changes.csv`: citation prevalence using the figure's existing
  Claude cohort definitions, calculated without drawing the figure or fitting effects.
- `comparison_metadata.json`: input hashes, identity/evidence/local-reference checks,
  and verification against the baseline's saved figure hashes when present.

The baseline preserves the old inputs and allocations; do not overwrite it. With a
fixed cache and configuration the classifier is deterministic. Metadata refreshes
are separate network operations whose evidence and timestamps remain recorded.

With new data, refresh new/stale identifiers during collection and rebuild outputs:

```bash
.venv/bin/python scripts/run_pipeline.py --from collect_source_audit --refresh-publication-metadata
```

Omit `--refresh-publication-metadata` for an entirely offline rebuild using the
saved cache. For a standalone metadata refresh from an existing `sources.csv`,
run `.venv/bin/python scripts/resolve_publication_metadata.py`; add `--refresh`
to ignore expiry or `--limit 50` for a small batch. Recollect afterward to update
classifications. Transport failures are reported and exported; retry them rather
than treating failed resolution as evidence against peer review.

For a separate sensitivity analysis, retain the status evidence but place presumed
publications in other research. The legacy `--confirmed-only` option now excludes all
presumed publications: no replacement source of article-level confirmations has been introduced.

```bash
.venv/bin/python scripts/collect_source_audit.py --confirmed-only --output-dir results/source_audit_confirmed
.venv/bin/python scripts/collect_summary_citations.py --audit-dir results/source_audit_confirmed
.venv/bin/python scripts/visualize_source_audit.py --audit-dir results/source_audit_confirmed
.venv/bin/python scripts/analyze_forecast_success.py --audit-dir results/source_audit_confirmed --output-dir results/forecast_success_confirmed
```

The summary-citation collector inherits the audit's mode for newly encountered
URLs too. For audits predating these rules it defaults to confirmed-only behavior.
SSRN, Preprints.org, Research Square, and OSF `/preprints/` pages count as
preprints. A page fetched through the r.jina.ai reader, the Wayback Machine
(`web.archive.org/web/<timestamp>/`) or Google Translate (`*.translate.goog`)
is the page it wraps: it shares that page's source ID and classification, while
the evidence ledger keeps the requested URL. A host
such as PubMed or ReliefWeb is not necessarily the document's original
publisher. Literature databases (PubMed, PMC, NCBI, ResearchGate, Semantic
Scholar, Google Scholar) count as other research unless an explicitly reviewed
publication alias establishes the journal article; they are not data/code
repositories. Topic hints use locator/title keywords and are not verified usage
roles. Tracking parameters/fragments and explicit DOI variants are normalized;
meaningful URL queries and revision suffixes are preserved. Different mirrors
without an explicit shared identifier may remain separate. Local paths denote
artefacts, not immutable document versions; hashes are retained where recorded.

Current summaries are never used to infer historical access. The screening
snapshot preserves recorded publication/screening dates separately. The audit
does not verify source validity, infer missing publication dates, or establish
which source changed a prediction. Ambiguous dynamic code and truncated
multi-file outputs remain extraction gaps; the resulting access counts are
descriptive lower bounds, not a complete measure of what the model knew.

## Forecast methods

`collect_method_inputs.py` prepares inputs for labelling **DRC numbers forecasts**
from `numbers` and `all` runs, including do-it-all settings. Other source tasks
are excluded. It needs `results/source_audit/runs.csv`, so run
`collect_source_audit.py` first. It writes one Markdown file per eligible
forecast run with a saved explanation (producing attempt): metadata, automatic code
signals, the saved explanation(s) (the `reasoning_files` in `runs.csv`), and
saved Python scripts attributed by the same rules as the source audit, plus
the Python/R code the run executed or wrote, taken from its tool logs (the
`log_files`; Claude: Bash, Write and Edit calls, including helper agents;
Codex: shell commands and the scripts it added through patches in its session
logs). The code signals are keyword matches in that code: random sampling,
distribution functions, model fitting and many iterations. Tool outputs, data
reads, duplicate code and written forecast files are left out; overlong data
lines are shortened. Shared explanations and code in all-task runs are retained
so their numbers calculations remain interpretable; signals cover the whole run
and may refer to other tasks. Script invocation references are shown separately
from written code, and do not by themselves verify successful execution.
Saved scripts are included even without tool logs and are labeled as saved files,
not verified execution. Identical saved and logged code share a block while
retaining both provenance labels. The input index records `saved_python_files`.

The input builder also applies the shared explanation-discovery rules to
supplement missing or incomplete Claude audit paths. Each input-index row records
the actual `reasoning_files` included. Method-analysis coverage uses the same
rules, so an early `forecasts/all/methods/<date>.md` file counts as available
reasoning even if a stale audit omitted it. Rebuild the audit and labeling inputs
after discovery-rule changes; existing label JSON files and their frozen
`labels/index.csv` remain intact.

The labelling itself runs in Claude Code sessions, one or more forecast weeks
at a time, following
[`forecast_method_classification_prompt.md`](forecast_method_classification_prompt.md),
which holds the `numbers-v2` codebook and workflow. Each run gets two records,
one for DRC cases and one for DRC deaths, covering central paths and intervals
across four horizons. Different known central methods within a metric are
`mixed`; cases and deaths are never forced into one shared method label.
Simple arithmetic is split into `count_extrapolation` (the metric's own recent
counts carried forward, optionally times growth factors) and
`ratio_extrapolation` (an existing series scaled by a ratio, e.g. forecast
cases × CFR); anything more complex is `statistical_model` or
`mechanistic_model`. Every field offers `none` (the input establishes an
absence, e.g. no intervals) and `unclear` (the input cannot establish the
label); `flags` is never empty.

Each record also has a `misc` field. Its `spatial_information` says how
geographic spread fed that metric's forecast (`spatial_model`,
`spatial_adjustment` for observed spread, `spatial_prediction` for predicted
spread, or `spatial_context` without a stated effect). Its `literature` lists
every scientific publication the explanations or code explicitly mention,
verbatim with its location; both records list the same publications, and
`use` says whether each fed that metric's forecast: `implemented` (its method
was coded and that code was used to create or inform the forecast),
`numbers_forecast` (a value, distribution or projection was adopted, or its
method applied by hand), `mentioned_only` or `unclear`.

`parameter_selection` separately records how central and interval parameters
were obtained: `judgemental`, `literature_value`, `data_derived`,
`none`, `mixed`, or `unclear`. `parameter_selection_other` lists at
least two contributing sources only for `mixed`; otherwise it is empty.
Notes map sources to the actual parameters. A subjectively chosen growth
multiplier remains `count_extrapolation` with judgemental parameter
selection, just as a mechanistic model retains its family when its parameters
are chosen subjectively. Directly chosen final values retain the central-method
label `judgement`.

```bash
.venv/bin/python scripts/collect_method_inputs.py                     # build inputs (seconds)
.venv/bin/python scripts/collect_method_inputs.py --status --from 2026-07-27 --to 2026-07-28
.venv/bin/python scripts/collect_method_inputs.py --status --sample validation
.venv/bin/python scripts/collect_method_inputs.py --export            # merge labels
```

| file | meaning |
| --- | --- |
| `inputs/<forecast date>/<model>_<setting>_<mode>_<source task>_<audit_run_id>.md` | trimmed input of one run; the only material the labelling reads |
| `inputs/index.csv` | only numbers/all runs; source task, codebook version, target task (`numbers`), country (`DRC`), metrics, explanation and saved-script paths, signals, token estimates and validation-sample membership |
| `labels/index.csv` | frozen copy of the input index used for this label collection; preserves the original `run_id` and audit identity when the live source audit is later rebuilt |
| `labels/<audit_run_id>.json` | two records per run, DRC cases and deaths, each with parameter selection, a misc field (spatial use and literature) and five evidence fields; `--status` checks the schema and label combinations |
| `method_labels.csv` | valid labels, one row per run and metric, with the spatial labels and the number of cited publications, of those implemented and of those otherwise used for that metric; retains `source_task` (`numbers`/`all`) separately from labelled `task` (`numbers`) |
| `literature_labels.csv` | one row per run, metric and cited publication: verbatim citation, location in the input and use for that metric, with the same run metadata |

The validation sample (`--sample validation`) is every indexed run of the
forecast date `VALIDATION_DATE` (2026-10-06): all models, settings, modes and
source tasks of one week (currently 26 runs).
Status validates only the requested selection; both metric records must be valid
for a run to count as complete. Export reports coverage and permits partial
collections, but refuses invalid labels or an empty export. If
`labels/index.csv` exists, export uses that frozen provenance index rather than
the current `inputs/index.csv`; this makes `method_labels.csv` and
`literature_labels.csv` reproducible even if rebuilding the source audit changes
derived `audit_run_id` values.

Labels with a codebook version other than `numbers-v2` are reported as invalid.
The collector never converts or overwrites label files, and labels in
subdirectories are not read.

`results/` is not tracked by git, so back up `labels/`: the labels cost model
usage to reproduce.

These files live in `results/forecast_methods_Claude/`, the Claude-annotated
collection that the method analysis and its figures use. The Codex annotations
of the same 505 runs are in `results/forecast_methods_Codex/`; only
`compare_method_annotations.py` reads them. Part of each collection exists only
in its exported tables: every Claude label, and the Codex labels for
2026-07-27 to 2026-10-20 have no `labels/<audit_run_id>.json`. `--status` and
`--export` read only the JSON files, so `--status` reports those runs as
unlabelled, and `--export` would drop them from `method_labels.csv` and
`literature_labels.csv`. Add new labels to the exported tables rather than
re-exporting such a collection.


## Source audit: manual review of extracted evidence

During implementation, the extraction was checked on a pilot sample of twelve task runs: four forecast configurations and two summary-agent tasks (context, news) per model, centred on 2026-09-08. The `--pilot` option that selected them has since been removed. The following original records were inspected by hand. This targeted review does not estimate extraction precision or recall for the full corpus. On 2026-10-06 all eight records still produced the expected evidence type in the full audit (`results/source_audit/source_events.jsonl`).

| Model | Expected evidence | Review finding | Original record |
| --- | --- | --- | --- |
| Claude | access_failed | The returned text reports an unreadable PDF; this is not successful consultation. | [agent-aa317df9e5643bd8a.jsonl:94](../../Ebola-Forecast-Claude-Numbers-Full/transcripts/agent-aa317df9e5643bd8a.jsonl#L94) |
| Claude | access_failed | The result explicitly reports HTTP 403. | [agent-aa317df9e5643bd8a.jsonl:93](../../Ebola-Forecast-Claude-Numbers-Full/transcripts/agent-aa317df9e5643bd8a.jsonl#L93) |
| Claude | search_result | The URL is in the returned WebSearch Links list. | [agent-aa317df9e5643bd8a.jsonl:81](../../Ebola-Forecast-Claude-Numbers-Full/transcripts/agent-aa317df9e5643bd8a.jsonl#L81) |
| Claude | indirect_reference | This URL appears in returned local metadata, not in a fetch result. | [agent-a1bbd3dc469f7a42e.jsonl:22](../../Ebola-Forecast-Claude-Numbers/transcripts/subagents/agent-a1bbd3dc469f7a42e.jsonl#L22) |
| Codex | accessed | The saved open result includes a page header and numbered content lines. | [rollout-2026-09-08T03-09-22-01a07efd-e0a7-77c2-aee3-9776be63807d.jsonl:36](../../Ebola_data_Codex/data/agent-runs/20260908T001201Z-2026-09-08/forecasts/no-limits/online/all/session/sessions/2026/09/08/rollout-2026-09-08T03-09-22-01a07efd-e0a7-77c2-aee3-9776be63807d.jsonl#L36) |
| Codex | search_result | This is a search-result header and snippet. | [rollout-2026-09-08T01-03-29-01a07e8a-a1a9-7fe2-94e9-0d04b7ef55bb.jsonl:85](../../Ebola_data_Codex/data/agent-runs/20260908T001201Z-2026-09-08/forecasts/all-data/online/all/session/sessions/2026/09/08/rollout-2026-09-08T01-03-29-01a07e8a-a1a9-7fe2-94e9-0d04b7ef55bb.jsonl#L85) |
| Codex | access_failed | An individually failed request in a batch remains separate from successful pages. | [events.jsonl:24](../../Ebola_data_Codex/data/agent-runs/20260908T001201Z-2026-09-08/weekly-research/news/events.jsonl#L24) |
| Codex | indirect_reference | The URL is visible in a local metadata read. | [events.jsonl:7](../../Ebola_data_Codex/data/agent-runs/20260908T001201Z-2026-09-08/forecasts/counts-only/online/numbers/events.jsonl#L7) |

Corrections arising from this review: decode additionally encoded Codex web results; retain per-request failures within batches; treat unreadable PDF responses as failed consultation; include dated explanations stored under the unrestricted Claude forecast methods folder; exclude current forecast self-checks from source inputs. Further schema inspection added local Grep passages as partial access, distinguished from filename-only results.

The regression suite (`test_source_audit.py`) additionally checks URL identity, meaningful queries and revisions, indirect references, duplicate records, missing-log denominators, repeated-run matching, Python script writes versus reads, and shell HTTP headers versus document bodies.
