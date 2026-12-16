"""Evidence extraction for the source audit. Reads saved logs; never executes them.

Heuristics deliberately favour an unresolved attempt over an unsupported claim
of access. A source is a URL (or explicit DOI) / local path, not necessarily a
unique intellectual work. No network requests or current-file backfills occur.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import re
import shlex
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

from publication_metadata import (METADATA_FIELDS, identifier_for_url, load_metadata, metadata_columns, metadata_for_url)
from local_citations import (filename_rule, inventory_from_events, manifest_paths,
                             historical_artifact, python_dates, scan_documents)
from forecast_code import remember_python_write
import config

URL_RE = re.compile(r"https?://[^\s<>\"`\\]+")
# Python quotes delimit literals; a closing single quote is not part of a URL.
PYTHON_URL_RE = re.compile(r"https?://[^\s<>\"'`\\]+")
LOCAL_RE = re.compile(
    r"(?<![\w/])(?:/?(?:[\w.~-]+/)*?)?"
    r"(?:data|reasoning|prior_forecasts|forecasts)/[^\s\"'`<>|;,\[\]{}()]+"
    r"\.(?:csv|tsv|json|pdf|md|txt|xlsx|ya?ml)\b", re.I)
FAIL_RE = re.compile(
    r"(?:^|\n)(?:Error\b|Tool Error|Traceback|curl:)|"
    r"(?:HTTP(?:/\S+)?\s*(?:Error)?\s*|status(?: code)?[: =]+)[45]\d\d\b|"
    r"Failed to fetch|Unable to (?:fetch|retrieve|resolve)|Internal Error|"
    r"Access [Dd]enied|Forbidden|Too Many Requests|404 Not Found|No such file or directory|"
    r"does not exist|permission denied|exceeds maximum allowed tokens|"
    r"corrupted or improperly formatted|binary/compressed data rather than readable|"
    r"file exists but (?:its )?contents are empty|"
    r"(?:PDF|document|file) (?:contains|containing) (?:only |primarily )?(?:binary|unreadable)|"
    r"(?:solve|complete|enter) (?:the |a )?captcha|captcha challenge|"
    r"[Cc]hallenges?\.cloudflare|[Vv]erify (?:that )?you are human|"
    r"[Jj]ust a moment\.\.\.", re.I)
TRUNCATED_RE = re.compile(r"truncated|lines omitted|output too (?:large|long)", re.I)
READER_RE = re.compile(r"(?:^|[;&|\n]\s*|\bdo\s+)(?:cat|head|tail|sed|jq|less|more|pdftotext|awk|nl)\s")
LOOP_RE = re.compile(
    r"\bfor\s+([A-Za-z_]\w*)\s+in\s+(.+?)\s*;\s*do\b(.*?)\bdone\b", re.S)
SEGMENT_RE = re.compile(r"&&|\|\||[;\n|]")
REDIRECT_RE = re.compile(r"(?<!<)>{1,2}")
# Short flags that turn rg/grep into a name, count or quiet listing.
SEARCH_LISTING_FLAGS = {"rg": "lcq", "grep": "lLcq", "egrep": "lLcq", "fgrep": "lLcq"}
SEARCH_LISTING_OPTIONS = {"--files", "--count", "--count-matches", "--files-with-matches",
                          "--files-without-match", "--quiet", "--silent"}
# A matching passage from a multi-file search: "data/a.csv:12:text" or "data/a.csv-13-context".
PASSAGE_RE = re.compile(r"^(\S+?\.(?:csv|tsv|json|pdf|md|txt|xlsx|ya?ml))[:-](?:\d+[:-])?")
READ_ERROR_RE = re.compile(r"No such file or directory|Permission denied|Is a directory|"
                           r"(?:cannot|can't|couldn't|could not) (?:open|read|access)", re.I)
FILE_CONTENT_RE = re.compile(r"\s*\d+[\t→]")
LOCAL_ROOTS = ("data/", "reasoning/", "prior_forecasts/", "forecasts/")
# What may precede data/... in a workspace path: relative forms, the Claude
# (/home/user/<repo>/) and Codex (/work/) roots, git diff's a/ b/, an elided ".../".
WORKSPACE_PREFIX_RE = re.compile(r"(?:\./|(?:\.\./)+|\.\.\./|/home/user/[^/]+/|/work/|[ab]/|/)?")
# A GitHub zipball unpacks to <owner>-<repo>-<short sha>/.
ARCHIVE_RE = re.compile(r"(?:^|/)([\w.-]+)-([0-9a-f]{7,40})/((?:data|reasoning|prior_forecasts|forecasts)/.+)$")
GITHUB_REPO_RE = re.compile(r"https?://(?:www\.)?(?:github\.com|codeload\.github\.com|"
                            r"raw\.githubusercontent\.com|api\.github\.com/repos)/([\w.-]+)/([\w.-]+)", re.I)
PUBLISHER_TYPES = ["national_public_health", "international_public_health", "academic_research",
                   "educational", "humanitarian", "news", "government", "encyclopedia", "blog_forum",
                   "company_thinktank", "social_media", "video_platform", "prepared_input", "other_unknown"]
# Publishers of these types are too rare in the corpus for a category of their own.
OTHER_WEB_PUBLISHER_TYPES = {"government", "encyclopedia", "blog_forum", "company_thinktank"}
# Hand-reviewed web domains: domain,publisher,publisher_type. A domain covers its
# subdomains, and the most specific listed domain wins.  Add a domain once its
# publisher is identified; unclassified_cited_domains.csv lists the cited ones.
PUBLISHERS_FILE = config.INPUTS / "source_rules" / "source_publishers.csv"
PUBLICATION_RULES_FILE = config.INPUTS / "source_rules" / "source_publication_rules.csv"
PUBLICATION_JOURNALS_FILE = config.INPUTS / "source_rules" / "source_publication_journals.csv"
PUBLICATION_FIELDS = ["peer_review_status", "peer_review_basis", "peer_review_journal",
                      "peer_review_evidence_url", *METADATA_FIELDS]
PUBLICATION_METADATA = load_metadata()
SOURCE_CATEGORIES = [
    # A local locator always stays in one of these local-input categories.
    "prepared_summary",
    "previous_forecast",
    "epidemiological_data",
    "mobility_data",
    "metadata_inventory",
    "local_public_health_report",
    "referenced_report",
    "other_local_file",
    # The remaining categories are for sources accessed through the web.
    "social_x",
    "social_facebook",
    "social_reddit",
    "social_media_other",
    "youtube",
    "preprint",
    "journal_publication",
    "external_model_output",
    "repository_data",
    "repository_code",
    "repository_unknown",
    "who",
    "public_health_non_who",
    "humanitarian_ngo",
    "news_media",
    "academic_research_other",
    "methods_teaching",
    "other_web",
    "web_unknown",
]

# These hosts identify research-related material, not proof of peer review.
# Journal sites also publish news, comments, corrections and landing pages.
# Reusable URL/ISSN rules assign journal_publication; there are no article overrides.
JOURNAL_HOSTS = {
    "thelancet.com", "sciencedirect.com", "plos.org", "nature.com", "biomedcentral.com",
    "bmj.com", "nejm.org", "pnas.org", "royalsocietypublishing.org", "academic.oup.com",
    "wiley.com", "springer.com", "cambridge.org", "tandfonline.com", "sagepub.com",
    "jamanetwork.com", "cell.com", "journals.asm.org", "mdpi.com", "scielo.org",
    "science.org", "frontiersin.org",
}
REPOSITORY_HOSTS = {
    "github.com", "raw.githubusercontent.com", "api.github.com", "gitlab.com",
    "cran.r-project.org", "zenodo.org", "figshare.com", "osf.io", "data.humdata.org",
    "humdata.org", "api.crossref.org", "ungh.cc", "ebolamap.org", "ebola.fyi",
    "ebolaintel.com", "data.mendeley.com", "pathoplexus.org", "nextstrain.org", "code.europa.eu",
}
DATA_REPOSITORY_HOSTS = {
    "zenodo.org", "figshare.com", "osf.io", "data.humdata.org", "humdata.org", "ungh.cc",
    "ebolamap.org", "ebola.fyi", "ebolaintel.com", "data.mendeley.com", "pathoplexus.org",
    "nextstrain.org",
}
PREPRINT_HOSTS = {"medrxiv.org", "biorxiv.org", "arxiv.org", "ssrn.com", "preprints.org", "researchsquare.com"}
# PAHO is WHO's Regional Office for the Americas.
WHO_PUBLISHERS = {"WHO", "PAHO"}
# Package documentation: pkgdown sites, CRAN and its mirrors (/web/packages/), rdrr.io.
SOFTWARE_DOCUMENTATION_HOSTS = {
    "epiverse-trace.github.io", "epinowcast.org", "epiforecasts.io",
    "mrc-ide.github.io", "r-project.org", "rdrr.io",
}

# The eight upstream agents that create inputs for the forecasting agents.
# These labels are shared by the tables, report and figures so the generic
# workflow stage never hides which summary task actually consulted a source.
SUMMARY_AGENT_LABELS = {
    "context": "Context summary agent",
    "npi": "NPI summary agent",
    "pharma": "Pharmaceutical summary agent",
    "spread": "Spread summary agent",
    "news": "News summary agent",
    "social": "Social-media summary agent",
    "flexible": "Flexible-research summary agent",
    "mobility": "Mobility summary agent",
}

SUMMARY_PHASE_LABELS = {
    "report-summaries": "Report summaries",
    "weekly-research": "Weekly web research",
    "weekly-research-flexible": "Flexible web research",
    "mobility-summary": "Mobility summary",
}
TOPIC_RULES = {
    "outbreak_observations": r"numerical|sitrep|situation.report|spread.summary|dashboard|case.count",
    "interventions": r"pharma|\bnpi\b|vaccin|intervention|treatment",
    "surveillance_reporting": r"surveillance|underreport|ascertain|reporting.delay|late.report|nowcast",
    "social_humanitarian_context": r"context.summary|acceptance|sentiment|conflict|humanitarian|displac",
    "mobility_geography": r"mobility|flowminder|osrm|cross.border|migration|travel|geograph",
    "historical_evidence": r"historical|previous.outbreak|2014|2015|2007|2012",
    "forecasting_methods": r"forecast|mathematical.model|nowcast|time.series|calibration|prediction",
}


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:20]


def clean_url(url: str) -> str:
    """Remove prose punctuation without destroying balanced DOI parentheses."""
    url = url.replace("&amp;", "&").rstrip(".,;:!?]}>")
    while url.endswith(")") and url.count(")") > url.count("("):
        url = url[:-1]
    return url


def urls(text: str) -> list[str]:
    return list(dict.fromkeys(clean_url(m.group()) for m in URL_RE.finditer(text)))


# Reader, archive and translation proxies: the document is the URL they wrap.
PROXY_RE = re.compile(r"^https?://(?:r\.jina\.ai|web\.archive\.org/web/[^/]+)/+(https?:/+.+)$", re.I)


def unwrap_proxy(url: str) -> str:
    """URL of the page that r.jina.ai, the Wayback Machine or Google Translate returned."""
    if match := PROXY_RE.match(url):
        return unwrap_proxy(re.sub(r"^(https?:)/+", r"\1//", match.group(1)))
    parts = urlsplit(url)
    host = parts.hostname or ""
    if host.endswith(".translate.goog"):
        # www-example--site-com.translate.goog is www.example-site.com.
        labels = host.removesuffix(".translate.goog").split("--")
        original = "-".join(label.replace("-", ".") for label in labels)
        query = urlencode([(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
                           if not k.startswith("_x_tr_")])
        return urlunsplit((parts.scheme, original, parts.path, query, parts.fragment))
    return url


def canonical_url(url: str) -> str:
    parts = urlsplit(unwrap_proxy(clean_url(url)))
    host = (parts.hostname or "").lower().removeprefix("www.")
    path = unquote(parts.path).rstrip("/") or "/"
    # PLOS commonly puts the DOI in the id query; preserve all other meaningful queries.
    doi_text = path if host in ("doi.org", "dx.doi.org") else ""
    if matches_host(host, {"plos.org"}):
        doi_text = dict(parse_qsl(parts.query)).get("id", "")
    if "/doi/" in path:
        doi_text = re.sub(r"^.*?/doi/(?:abs/|full/|pdf/)?", "", path)
    if re.match(r"/?10\.\d{4,9}/", doi_text):
        return "https://doi.org/" + doi_text.lstrip("/").lower()
    if host == "ncbi.nlm.nih.gov" and path.startswith("/pmc/articles/"):
        host, path = "pmc.ncbi.nlm.nih.gov", path.removeprefix("/pmc")
    query = urlencode(sorted((k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
                             if not k.lower().startswith("utm_")
                             and k.lower() not in {"fbclid", "gclid", "msclkid"}))
    # http/https and fragments do not identify different documents here.
    return urlunsplit(("https", host, path, query, ""))


def local_path(value: str) -> str | None:
    """Workspace-relative path of a local data/forecast file, or None.

    A path outside the agent's workspace (e.g. a downloaded archive in a scratch
    folder) keeps its prefix, so that Audit.add can resolve or reject it.
    """
    value = value.strip(" \t\n\"'`")
    if value.startswith(("http://", "https://")) or "$" in value or "*" in value:
        return None
    match = re.search(r"(?:^|/)((?:data|reasoning|prior_forecasts|forecasts)/.+)", value)
    if not match:
        return None
    path = match.group(1).rstrip(".,;:)")
    if Path(path).suffix.lower() not in {".csv", ".tsv", ".json", ".pdf", ".md", ".txt", ".xlsx", ".yaml", ".yml"}:
        return None
    prefix = value[:match.start(1)]
    return path if WORKSPACE_PREFIX_RE.fullmatch(prefix) else prefix + path


def local_references(text: str) -> list[str]:
    text = URL_RE.sub("", text)
    return list(dict.fromkeys(p for m in LOCAL_RE.finditer(text) if (p := local_path(m.group()))))


def matches_host(host: str, domains: set[str]) -> bool:
    return any(host == domain or host.endswith("." + domain) for domain in domains)


def reviewed_web_material(locator: str, host: str) -> str | None:
    """Specific content paths take precedence over broad host/keyword heuristics.

    BVDOutbreakSize's rendered estimates and EPISTORM's risk assessments are
    external model results. API documentation on the same sites is still code.
    """
    path = unquote(urlsplit(locator).path).lower().rstrip("/")
    if host == "epiforecasts.io" and path.startswith("/bvdoutbreaksize"):
        match = re.fullmatch(r"/bvdoutbreaksize(?:/(?:stable|dev|v\d+(?:\.\d+)*))?(?:/(.*))?", path)
        if match:
            page = (match.group(1) or "").removesuffix(".html")
            if re.fullmatch(r"(?:index|summary|dashboard|analysis|national|comparisons)?", page) or re.match(
                    r"(?:estimates|forecasts|evaluation)(?:/|$)", page):
                return "model_output"
            if page in {"methods", "limitations", "paper", "references", "about", "authors"}:
                return "scientific_paper"
    if host == "epistorm.github.io" and re.fullmatch(r"/ebv2026/report_\d+_[\w-]+\.html", path):
        return "model_output"
    if host == "github.com" and re.fullmatch(
            r"/epiforecasts/bvdoutbreaksize/releases/tag/results-[\w.-]+", path):
        return "model_output"
    if host == "epinowcast.org" and (path.startswith("/posts/") or "/paper" in path):
        return "scientific_paper"
    if matches_host(host, DATA_REPOSITORY_HOSTS):
        if re.match(r"/news(?:/|$)", path):
            return "news_article"
        if re.match(r"/(?:blog|about|contact|people|publications|narratives)(?:/|$)", path):
            return "institutional_update"
    if re.search(r"\.(?:csv|tsv|xlsx)$", path):
        return "epidemiological_dataset"
    if re.search(r"\.(?:py|r|jl|js|ts|java|c|cc|cpp|h|hpp|sh|ipynb)$", path):
        return "software_documentation"
    if (host in {"github.com", "raw.githubusercontent.com", "api.github.com"}
            and "inrb-umie" in path and path.endswith("/data/insp_sitrep/processed")):
        return "epidemiological_dataset"
    return None


def load_publishers(path: Path) -> dict[str, tuple[str, str]]:
    """``domain -> (publisher, publisher_type)`` from the reviewed publisher list."""
    publishers = {}
    with path.open(newline="", encoding="utf-8") as f:
        for line, row in enumerate(csv.DictReader(f), 2):
            domain = row["domain"].strip().lower()
            if row["publisher_type"] not in PUBLISHER_TYPES:
                raise ValueError(f"{path.name}:{line}: unknown publisher_type {row['publisher_type']!r}")
            if domain in publishers:
                raise ValueError(f"{path.name}:{line}: duplicate domain {domain!r}")
            publishers[domain] = (row["publisher"], row["publisher_type"])
    return publishers


PUBLISHERS = load_publishers(PUBLISHERS_FILE)


def load_publication_rules(path: Path) -> list[dict]:
    """Exact hosts and full-path regexes; exclusions always precede presumptions."""
    required = {"rule_id", "journal", "host", "path_regex", "action", "evidence_url", "notes"}
    rules, ids, patterns = [], set(), set()
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path.name}: missing publication-rule columns")
        for line, row in enumerate(reader, 2):
            if any(not (row.get(key) or "").strip() for key in required):
                raise ValueError(f"{path.name}:{line}: incomplete publication rule")
            row = {key: value.strip() for key, value in row.items()}
            if row["action"] not in {"presumed", "exclude"}:
                raise ValueError(f"{path.name}:{line}: unknown publication-rule action")
            if not re.fullmatch(r"[a-z0-9.-]+", row["host"]) or "." not in row["host"]:
                raise ValueError(f"{path.name}:{line}: host must be an exact lowercase domain")
            if not row["path_regex"].startswith("/"):
                raise ValueError(f"{path.name}:{line}: path_regex must start with /")
            if not row["evidence_url"].startswith("https://"):
                raise ValueError(f"{path.name}:{line}: evidence_url must be an HTTPS URL")
            if row.get("require_research_type", "false") not in {"true", "false"}:
                raise ValueError(f"{path.name}:{line}: invalid require_research_type")
            if row.get("require_journal_metadata", "false") not in {"true", "false"}:
                raise ValueError(f"{path.name}:{line}: invalid require_journal_metadata")
            pattern = (row["host"], row["path_regex"])
            if row["rule_id"] in ids or pattern in patterns:
                raise ValueError(f"{path.name}:{line}: duplicate publication rule")
            try:
                row["compiled_path"] = re.compile(row["path_regex"], re.I)
            except re.error as exc:
                raise ValueError(f"{path.name}:{line}: invalid path_regex: {exc}") from exc
            ids.add(row["rule_id"])
            patterns.add(pattern)
            rules.append(row)
    return sorted(rules, key=lambda row: row["action"] != "exclude")


PUBLICATION_RULES = load_publication_rules(PUBLICATION_RULES_FILE)


def load_publication_journals(path: Path) -> dict:
    """Journal identity is an exact ISSN match, never a fuzzy title match."""
    journals = {}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"journal", "issns", "require_research_type", "evidence_url", "notes"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path.name}: missing journal-policy columns")
        for line, row in enumerate(reader, 2):
            if any(not (row.get(k) or "").strip() for k in required):
                raise ValueError(f"{path.name}:{line}: incomplete journal policy")
            if row["require_research_type"] not in {"true", "false"} or not row["evidence_url"].startswith("https://"):
                raise ValueError(f"{path.name}:{line}: invalid journal policy")
            excluded = row.get("excluded_article_types", "")
            if excluded and any(not re.fullmatch(r"[a-z][a-z -]*", t) for t in excluded.split(";")):
                raise ValueError(f"{path.name}:{line}: invalid excluded_article_types")
            for issn in row["issns"].split(";"):
                if not re.fullmatch(r"\d{4}-\d{3}[\dX]", issn) or issn in journals:
                    raise ValueError(f"{path.name}:{line}: invalid or duplicate ISSN")
                journals[issn] = row
    return journals


PUBLICATION_JOURNALS = load_publication_journals(PUBLICATION_JOURNALS_FILE)
METADATA_EXCEPTION_TYPES = {
    "editorial", "comment", "commentary", "article-commentary", "letter", "news",
    "published erratum", "correction", "retraction of publication", "retraction notice",
    "retracted publication", "expression of concern", "abstract", "conference abstract",
    "meeting abstract", "meeting report", "meeting-report", "book-review", "product-review",
    "discussion", "obituary", "addendum", "classification", "grand challenges",
}
RESEARCH_TYPES = {"research-article", "review-article", "review", "systematic review",
                  "meta-analysis", "scoping review", "randomized controlled trial",
                  "clinical trial", "observational study", "comparative study",
                  "evaluation study", "validation study", "multicenter study", "case reports",
                  "case-report", "brief-report", "clinical trial protocol",
                  "research article", "data paper", "data-paper", "data descriptor"}
# A leading content-type label is evidence of an exception, not a claim that
# the item was never reviewed. Comments can receive review at editor discretion.
PUBLICATION_EXCEPTION_RE = re.compile(
    r"^\s*(?:\[\s*)?(?:author correction|publisher correction|correction|corrigendum|"
    r"erratum|retraction|retraction notice|expression of concern|editorial|"
    r"editor['’]s note|comment(?:ary)?|formal comment|correspondence|opinion|"
    r"news(?:\s*(?:&|and)\s*views)?|research highlight|book review|preface|foreword|"
    r"conference abstract)\b", re.I)


def publication_classification(locator: str, title: str = "") -> dict[str, str]:
    """Offline decisions about the cited locator; never infer a different version.

    URL/ISSN presumptions use journal identity, not article-level review evidence.
    Publisher article types and explicit content exceptions precede presumptions.
    """
    canonical = canonical_url(locator)
    metadata = metadata_for_url(canonical, PUBLICATION_METADATA)
    columns = metadata_columns(canonical, PUBLICATION_METADATA)
    def result(status, basis, journal="", evidence=""):
        return {**dict(zip(PUBLICATION_FIELDS[:4], (status, basis, journal, evidence))), **columns}

    parts = urlsplit(unwrap_proxy(locator))
    host = (parts.hostname or "").lower().removeprefix("www.")
    if matches_host(host, PREPRINT_HOSTS) or (matches_host(host, {"osf.io"})
                                             and parts.path.startswith("/preprints/")):
        return result("not_peer_reviewed", "host:preprint_repository")
    types = {t.lower() for t in metadata.get("types", []) + metadata.get("publisher_types", [])}
    resolved_host = (urlsplit(metadata.get("resolved_url", "")).hostname or "").lower()
    if ("preprint" in types or matches_host(resolved_host, PREPRINT_HOSTS)
            or matches_host(resolved_host, {"osf.io"})
            and urlsplit(metadata.get("resolved_url", "")).path.startswith("/preprints/")):
        return result("not_peer_reviewed", "resolved_preprint:" + columns["publication_identifier"],
                      evidence=columns["publication_metadata_evidence_url"])
    # Exclusion rules also apply to resolved DOI/publisher URLs, before any journal match.
    candidates = [canonical]
    if metadata.get("doi"):
        candidates.append("https://doi.org/" + metadata["doi"])
    if metadata.get("resolved_url"):
        candidates.append(canonical_url(metadata["resolved_url"]))
    normalized = [urlsplit(u) for u in dict.fromkeys(candidates)]
    matches = [row for row in PUBLICATION_RULES if any(
        row["host"] == p.hostname and row["compiled_path"].fullmatch(p.path) for p in normalized)]
    matches.sort(key=lambda row: (row["action"] != "exclude", not (
        row["host"] == normalized[0].hostname and row["compiled_path"].fullmatch(normalized[0].path))))
    policy = next((PUBLICATION_JOURNALS[i] for i in metadata.get("issns", [])
                   if i in PUBLICATION_JOURNALS), None)
    if matches and matches[0]["action"] == "exclude":
        row = matches[0]
        return result("unconfirmed", "excluded_publication_url:" + row["rule_id"],
                      row["journal"], row["evidence_url"])
    # Content labels such as Perspective/Opinion have different review policies
    # across journals. Use a journal policy rather than a blanket exclusion.
    journal_exceptions = set((policy or {}).get("excluded_article_types", "").split(";")) - {""}
    if excluded_types := types & (METADATA_EXCEPTION_TYPES | journal_exceptions):
        evidence = columns["publication_metadata_evidence_url"]
        if excluded_types & journal_exceptions:
            evidence = " | ".join(filter(None, [evidence, policy["evidence_url"]]))
        return result("unconfirmed", "publication_type_exception:" + "|".join(sorted(excluded_types)),
                      metadata.get("journal", ""), evidence)
    if exception := (PUBLICATION_EXCEPTION_RE.match(title)
                     or PUBLICATION_EXCEPTION_RE.match(metadata.get("title", ""))):
        return result("unconfirmed", "publication_title_exception:" + exception.group().strip(),
                      matches[0]["journal"] if matches else metadata.get("journal", ""))
    research_type = bool(types & RESEARCH_TYPES or any(t.startswith("clinical trial,") for t in types))
    journal_metadata = bool(metadata.get("journal") and metadata.get("issns")
                            and (research_type or types & {"journal article", "journal-article"})
                            and not types & {"book", "book-chapter", "proceedings-article", "monograph"})
    eligible_matches = [row for row in matches
                        if row.get("require_journal_metadata") != "true" or journal_metadata]
    if matches and not eligible_matches:
        return result("unconfirmed", "journal_metadata_required", metadata.get("journal", ""),
                      columns["publication_metadata_evidence_url"])
    matches = eligible_matches
    # Mixed research/news journals need a specific research/review type. The
    # generic PubMed 'Journal Article' and Crossref 'journal-article' are insufficient.
    if ((policy and policy["require_research_type"] == "true" and not matches)
            or any(row.get("require_research_type") == "true" for row in matches)) and not research_type:
        return result("unconfirmed", "publication_type_required",
                      policy["journal"] if policy else matches[0]["journal"],
                      columns["publication_metadata_evidence_url"])
    if matches:
        row = matches[0]
        direct = any(row["host"] == p.hostname and row["compiled_path"].fullmatch(p.path)
                     for p in normalized[:1])
        return result("presumed", ("journal_url_rule:" if direct else "resolved_journal_url_rule:") + row["rule_id"],
                      metadata.get("journal", row["journal"]) if row.get("require_journal_metadata") == "true"
                      else row["journal"], row["evidence_url"])
    if policy and (research_type or types & {"journal article", "journal-article"}):
        return result("presumed", "metadata_journal_issn:" + policy["issns"],
                      policy["journal"], policy["evidence_url"])
    if metadata.get("status") == "ok":
        return result("unconfirmed", "resolved_metadata_no_rule", metadata.get("journal", ""))
    return result("unconfirmed", "unmatched")


def publisher_domain(host: str) -> str | None:
    """The most specific listed domain that host is or belongs to."""
    labels = host.split(".")
    return next((domain for i in range(len(labels))
                 if (domain := ".".join(labels[i:])) in PUBLISHERS), None)


def local_source_category(locator: str, publisher_type: str, material: str) -> tuple[str, str]:
    if locator.startswith("data/referenced_reports/"):
        return "referenced_report", "local:referenced_report"
    # Authority reports are one category whatever the file name says: the INSP
    # sitreps are saved as <date>_INSP_report.pdf, Africa CDC's as *_sitrep.pdf.
    # Epidemiological data is tabular (e.g. the insp_sitrep__*.csv series).
    if Path(locator).suffix.lower() in {".pdf", ".txt"} and (
            publisher_type in {"national_public_health", "international_public_health"}
            or material == "situation_report"):
        return "local_public_health_report", "local:public_health_report"
    local_materials = {
        "prepared_summary": "prepared_summary",
        "epidemiological_dataset": "epidemiological_data",
        "situation_report": "epidemiological_data",
        "mobility_dataset": "mobility_data",
        "previous_forecast": "previous_forecast",
        "source_inventory": "metadata_inventory",
        "metadata": "metadata_inventory",
    }
    if material in local_materials:
        return local_materials[material], "local_material:" + material
    if publisher_type in {"national_public_health", "international_public_health"}:
        return "local_public_health_report", "local:public_health_report"
    # Catch-all: any workspace file that no rule above claims.
    return "other_local_file", "local:other_file"


def is_preprint_url(locator: str) -> bool:
    parts = urlsplit(locator)
    host = (parts.hostname or "").lower().removeprefix("www.")
    return (matches_host(host, PREPRINT_HOSTS)
            or matches_host(host, {"osf.io"}) and parts.path.startswith("/preprints/"))


def early_web_category(*, locator: str, host: str, publisher: str,
                       publisher_type: str, material: str) -> tuple[str, str] | None:
    """Classify clear non-publication sources before any publication assessment."""
    if publisher == "X":
        return "social_x", "platform:X"
    if publisher == "Facebook":
        return "social_facebook", "platform:Facebook"
    if publisher == "Reddit":
        return "social_reddit", "platform:Reddit"
    if publisher == "YouTube" or publisher_type == "video_platform":
        return "youtube", "platform:YouTube"
    if publisher_type == "social_media":
        return "social_media_other", "publisher_type:social_media"

    # OSF's preprint route must not become generic repository data.
    if is_preprint_url(locator):
        return None
    if material == "model_output":
        return "external_model_output", "reviewed_path:model_output"
    if (matches_host(host, DATA_REPOSITORY_HOSTS)
            and reviewed_web_material(locator, host) in {"news_article", "institutional_update"}):
        if material == "news_article":
            return "news_media", "repository:news_page"
        if material == "institutional_update":
            category = "academic_research_other" if publisher_type == "academic_research" else "other_web"
            return category, "repository:non_data_page"

    # Literature databases such as PubMed or ResearchGate are not repositories here.
    repository = (matches_host(host, REPOSITORY_HOSTS)
                  or material == "software_documentation"
                  or "repository" in host)
    if repository:
        if material == "software_documentation":
            return "repository_code", "repository:code"
        if material in {"epidemiological_dataset", "mobility_dataset"} or matches_host(host, DATA_REPOSITORY_HOSTS):
            return "repository_data", "repository:data"
        return "repository_unknown", "repository:unknown_content"

    # EID is a journal published by CDC. Its article route is a specific
    # exception to the agency host; MMWR/reports/news retain the agency category.
    if host == "wwwnc.cdc.gov" and re.match(r"/eid/article/", urlsplit(locator).path):
        return None
    if publisher in WHO_PUBLISHERS:
        return "who", "publisher:WHO"
    if publisher_type in {"national_public_health", "international_public_health"}:
        return "public_health_non_who", "publisher_type:public_health"
    if publisher_type == "news":
        return "news_media", "publisher_type:news"
    if publisher_type == "humanitarian":
        return "humanitarian_ngo", "publisher_type:humanitarian"
    if publisher_type == "educational":
        return "methods_teaching", "publisher_type:educational"
    if publisher_type in OTHER_WEB_PUBLISHER_TYPES:
        return "other_web", "publisher_type:" + publisher_type
    return None


def scholarly_candidate(locator: str, host: str, material: str) -> bool:
    """Cheap structural gate, not evidence of peer review or publication quality.

    DOI/PMC/PubMed records can resolve to preprints or non-article material.
    Journal homepages, research-project pages and author instructions do not
    become unresolved publications merely because of their publisher.
    """
    canonical = canonical_url(locator)
    if is_preprint_url(locator) or identifier_for_url(canonical):
        return True
    parts = urlsplit(canonical)
    if any(row["host"] == parts.hostname and row["compiled_path"].fullmatch(parts.path)
           for row in PUBLICATION_RULES):
        return True
    article_route = bool(re.search(r"/(?:articles?|content|doi|publication|paper)(?:/|$)", parts.path, re.I))
    return article_route and (matches_host(host, JOURNAL_HOSTS) or material == "scientific_paper")


def broad_source_category(*, locator: str, remote: bool, host: str, publisher: str,
                          publisher_type: str, material: str, publication: dict,
                          include_presumed: bool = True) -> tuple[str, str]:
    """Return one exclusive category; retain publisher/material separately."""
    if not remote:
        return local_source_category(locator, publisher_type, material)
    early = early_web_category(locator=locator, host=host, publisher=publisher,
                               publisher_type=publisher_type, material=material)
    if early:
        return early
    status, basis = publication["peer_review_status"], publication["peer_review_basis"]
    if status == "not_peer_reviewed":
        return "preprint", basis
    if status == "presumed":
        return ("journal_publication" if include_presumed else "academic_research_other"), basis
    if status == "unconfirmed":
        return "academic_research_other", basis
    if (matches_host(host, JOURNAL_HOSTS) or publisher_type == "academic_research"
            or material == "scientific_paper"):
        return "academic_research_other", "academic_non_publication"
    return "web_unknown", "fallback:web_unknown"


def classify(locator: str, title: str = "", *, include_presumed: bool = True) -> dict:
    remote = locator.startswith(("http://", "https://"))
    if remote:
        locator = unwrap_proxy(locator)
    host = (urlsplit(locator).hostname or "").lower().removeprefix("www.") if remote else ""
    rule_host = host.split("$", 1)[0]
    publisher, kind, rule = host or "Prepared repository input", "other_unknown", "unclassified"
    if not remote:
        publisher, kind, rule = "Prepared repository input", "prepared_input", "local_path"
        if locator.startswith("data/referenced_reports/"):
            publisher, kind, rule = "Unknown original publisher", "other_unknown", "indirect_report_filename"
        for marker, name, category in [("insp_reports/", "INSP", "national_public_health"),
                ("africacdc_reports/", "Africa CDC", "international_public_health"),
                ("who_reports/", "WHO", "international_public_health")]:
            if marker in locator.lower():
                publisher, kind, rule = name, category, "report_directory"
    if domain := publisher_domain(rule_host):
        (publisher, kind), rule = PUBLISHERS[domain], "host:" + domain
    if remote and host in {"github.com", "raw.githubusercontent.com", "api.github.com"} and "inrb-umie" in locator.lower():
        publisher, kind, rule = "INRB-UMIE", "national_public_health", "repository_owner"
    text = unquote(locator + " " + title).lower()
    material = "other_unknown"
    named = filename_rule(locator) if not remote else {}
    if named:
        material = named["material"]
    elif not remote and Path(locator).suffix.lower() == ".py" and python_dates(locator)[0]:
        material = "previous_forecast"
    elif (not remote and locator.startswith(("reasoning/", "prior_forecasts/", "forecasts/"))
            and Path(locator).suffix.lower() in {".md", ".csv"}):
        material = "previous_forecast"
    elif "screened_" in text or "manifest" in text:
        material = "source_inventory"
    elif not remote and "_summary" in text:
        material = "prepared_summary"
    elif ("metadata" in text or "outdated_" in text or "api_stats.json" in text
          # Run reports a summary agent leaves for the next run (counts, validation).
          or not remote and re.search(r"run_output_|_run_\d{4}-\d{2}-\d{2}", text)):
        material = "metadata"
    elif remote and (web_material := reviewed_web_material(locator, host)):
        material = web_material
    elif re.search(r"sitrep|sit.rep|situation.report", text):
        material = "situation_report"
    elif not remote and re.search(r"forecast_(?:scores|overlay)", text):
        # No source category of its own (none in the corpus); keeps score files out of
        # epidemiological data, so they count as other local files.
        material = "forecast_evaluation"
    elif not remote and re.search(r"mobility|cross.?border|flowminder|/(?:idp|osrm)/|bdbv2026", text):
        material = "mobility_dataset"
    elif re.search(r"\.(?:csv|tsv|xlsx)(?:\?|\s|$)|dashboard", text) or "inrb-umie" in text:
        material = "epidemiological_dataset"
    elif remote and re.search(r"\.(?:py|r|jl|js|ts|java|c|cc|cpp|h|hpp|sh|ipynb)(?:\?[^\s]*)?(?:\s|$)", text):
        material = "software_documentation"
    elif matches_host(host, SOFTWARE_DOCUMENTATION_HOSTS) or "/web/packages/" in text:
        material = "software_documentation"
    elif (kind == "academic_research" and re.search(r"/articles?(?:/|\?)|/content/|/doi/|/(?:jnls|journals?)/|/publication/|/paper/|\.pdf(?:\s|$)|pubmed\.", text)) or host in {"doi.org", "dx.doi.org"} or re.search(r"/doi/(?:abs/|full/|pdf/|epdf/)?10\.\d{4,9}/", text) or "/eid/article/" in text or "/mmwr/" in text:
        material = "scientific_paper"
    elif kind == "news":
        material = "news_article"
    elif kind == "social_media":
        material = "social_post"
    elif kind in {"national_public_health", "international_public_health", "humanitarian"}:
        material = "institutional_update"
    topics = [topic for topic, pattern in TOPIC_RULES.items() if re.search(pattern, text)]
    early = early_web_category(locator=locator, host=host, publisher=publisher,
                               publisher_type=kind, material=material) if remote else None
    assess = remote and not early and scholarly_candidate(locator, host, material)
    publication = (publication_classification(locator, title) if assess else
                   {**dict.fromkeys(PUBLICATION_FIELDS, ""), "peer_review_status": "not_applicable",
                    "peer_review_basis": "non_publication_source" if remote else "local_source"})
    source_category, source_category_rule = broad_source_category(
        locator=locator, remote=remote, host=host, publisher=publisher,
        publisher_type=kind, material=material, publication=publication, include_presumed=include_presumed,
    )
    if named:
        source_category, source_category_rule = named["source_category"], "filename:" + named["filename"]
    if source_category not in {"journal_publication", "academic_research_other", "preprint"}:
        publication.update(dict(zip(PUBLICATION_FIELDS[:4], ("not_applicable", "non_publication_source", "", ""))))
    return {"publisher": publisher, "publisher_type": kind, "material": material,
            "source_category": source_category, "source_category_rule": source_category_rule,
            "topic_hints": ";".join(topics) or "other_unknown", "classification_rule": rule, **publication}


def text_content(value) -> str:
    if isinstance(value, str):
        # Some Codex calls printed JSON.stringify(web_result), adding another encoding layer.
        if value.strip().startswith('"'):
            try:
                decoded = json.loads(value)
                if isinstance(decoded, str) and decoded != value:
                    return text_content(decoded)
            except ValueError:
                pass
        return value
    if isinstance(value, list):
        return "\n".join(text_content(item) for item in value)
    if isinstance(value, dict):
        for key in ("text", "content", "output", "result"):
            if key in value:
                return text_content(value[key])
    return ""


def jsonl(path: Path, issues: list[dict]):
    with path.open(errors="replace") as stream:
        for number, line in enumerate(stream, 1):
            try:
                record = json.loads(line)
            except ValueError:
                issues.append({"file": str(path), "line": number, "issue": "malformed_jsonl"})
                continue
            if isinstance(record, dict):
                yield number, record


def python_reads(code: str) -> list[str]:
    """Resolve straight-line reads and literal loops without running code.

    Function bodies and branches/loops requiring runtime knowledge are omitted.
    Merely defining a function that reads a file does not establish access.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code)
    except SyntaxError:
        return []
    values: dict = {}

    def value(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, (ast.List, ast.Tuple)):
            result = [value(item) for item in node.elts]
            return result if all(item is not None for item in result) else None
        if isinstance(node, ast.Name):
            return values.get(node.id)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.Add)):
            left, right = value(node.left), value(node.right)
            if isinstance(left, str) and isinstance(right, str):
                return left + ("/" if isinstance(node.op, ast.Div) else "") + right
        if isinstance(node, ast.JoinedStr):
            chunks = [value(part.value) if isinstance(part, ast.FormattedValue) and part.format_spec is None else value(part) for part in node.values]
            if all(isinstance(part, (str, int)) for part in chunks):
                return "".join(str(part) for part in chunks)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Path" and node.args:
            return value(node.args[0])
        return None

    reads = []

    def expression(node):
        if node is None:
            return
        if isinstance(node, (ast.Lambda, ast.IfExp, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.BoolOp)):
            return
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
            val = None
            if name in {"read_csv", "read_table", "read_json", "read_excel", "open"} and node.args:
                mode = value(node.args[1]) if len(node.args) > 1 else None
                mode = next((value(k.value) for k in node.keywords if k.arg == "mode"), mode)
                if name != "open" or mode is None or (isinstance(mode, str) and not any(c in mode for c in "wax+")):
                    val = value(node.args[0])
            elif name in {"read_text", "read_bytes"} and isinstance(node.func, ast.Attribute):
                val = value(node.func.value)
            if isinstance(val, str) and (path := local_path(val)):
                reads.append(path)
        for child in ast.iter_child_nodes(node):
            expression(child)

    def bind(target, val):
        if isinstance(target, ast.Name):
            values[target.id] = val
        elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(val, list) and len(target.elts) == len(val):
            for child, item in zip(target.elts, val):
                bind(child, item)

    def statements(body):
        for node in body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                expression(node.value)
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    bind(target, value(node.value))
            elif isinstance(node, ast.Expr):
                expression(node.value)
            elif isinstance(node, ast.For):
                sequence = value(node.iter)
                if isinstance(sequence, list) and len(sequence) <= 1000:
                    for item in sequence:
                        bind(node.target, item)
                        statements(node.body)
            elif isinstance(node, ast.If):
                condition = value(node.test)
                if isinstance(condition, bool):
                    statements(node.body if condition else node.orelse)
            elif isinstance(node, ast.With):
                for item in node.items:
                    expression(item.context_expr)
                statements(node.body)
            elif isinstance(node, ast.Try):
                # Exception handlers need runtime knowledge; the other blocks run on success.
                statements(node.body)
                statements(node.orelse)
                statements(node.finalbody)
            elif isinstance(node, (ast.Break, ast.Continue, ast.Return, ast.Raise)):
                break

    statements(tree.body)
    return list(dict.fromkeys(reads))


def shell_body(command: str) -> str:
    """Unwrap the ``bash -lc "..."`` shell wrapper from Codex command_execution events."""
    try:
        words = shlex.split(command)
    except ValueError:
        return command
    if len(words) >= 3 and Path(words[0]).name in {"bash", "sh"} and "c" in words[1]:
        return words[2]
    return command


def split_unquoted(text: str, separator: re.Pattern) -> list[str]:
    """Split at separators outside shell quotes, so ``awk 'NR>1'`` or ``sed -n '1p;5p'`` stay whole.

    An unbalanced quote (e.g. an apostrophe in a comment) falls back to a plain split.
    """
    parts, start, quote, i = [], 0, "", 0
    while i < len(text):
        char = text[i]
        if char == "\\" and quote != "'":
            i += 2
            continue
        if quote:
            quote = "" if char == quote else quote
        elif char in "'\"":
            quote = char
        elif (match := separator.match(text, i)) and match.end() > i:
            parts.append(text[start:i])
            start = i = match.end()
            continue
        i += 1
    if quote:
        return separator.split(text)
    return parts + [text[start:]]


def failure_reported(output: str) -> bool:
    """Fetch failures lead a result; later matches are usually quoted page or file content."""
    return bool(FAIL_RE.search(output[:500]))


def read_error(output: str, source: str) -> bool:
    """A tool error line naming this file, e.g. ``cat: data/a.csv: No such file or directory``.

    Matching passages (``data/a.csv:12: ...``) only quote the file's content.
    """
    for text in output.splitlines():
        if source in text and READ_ERROR_RE.search(text):
            passage = PASSAGE_RE.match(text)
            if not (passage and passage.group(1).endswith(source)):
                return True
    return False


def search_reads(command: str, output: str) -> list[str]:
    """Files whose matching passages a shell rg/grep returned, i.e. partial access as for Grep.

    Name-only, count and quiet modes are listings, not reads.
    """
    passages = None
    found = []
    for segment in split_unquoted(shell_body(command).split("<<", 1)[0], SEGMENT_RE):
        try:
            words = shlex.split(re.sub(r"^\s*do\s+", "", segment))
        except ValueError:
            continue
        listing_flags = SEARCH_LISTING_FLAGS.get(Path(words[0]).name) if words else None
        if listing_flags is None or any(
                word in SEARCH_LISTING_OPTIONS
                or (re.fullmatch(r"-[A-Za-z]+", word) and set(word[1:]) & set(listing_flags))
                for word in words[1:]):
            continue
        if passages is None:
            passages = [p for text in output.splitlines()
                        if (m := PASSAGE_RE.match(text)) and (p := local_path(m.group(1)))]
        files = [p for word in words[1:] if (p := local_path(word))]
        if passages:
            # Multi-file searches prefix each passage with its file; unmatched files returned nothing.
            found += passages
        elif len(files) == 1 and output.strip() and not read_error(output, files[0]):
            found.append(files[0])
    return list(dict.fromkeys(found))


def command_reads(command: str) -> tuple[list[str], str]:
    """Identify explicit data reads; listings, writes and bare paths are not reads."""
    command = shell_body(command)
    reads = []
    method = "shell_reader"
    heredoc = re.search(r"<<-?\s*['\"]?(\w+)['\"]?[^\n]*\n(.*?)\n\1(?:\n|$)", command, re.S)
    if heredoc:
        if re.search(r"\bpython[\d.]*\s*(?:-\s*)?$", command[:heredoc.start()]):
            reads.extend(python_reads(heredoc.group(2)))
            method = "python_literal_read"
        # A heredoc written to a script is code creation, not execution of its body.
        command = command[:heredoc.start()]
    # -c scripts are one quoted shell argument.
    try:
        words = shlex.split(command)
        if words and re.match(r"python[\d.]*$", Path(words[0]).name) and "-c" in words:
            reads.extend(python_reads(words[words.index("-c") + 1]))
            return list(dict.fromkeys(reads)), "python_literal_read"
    except (ValueError, IndexError):
        pass
    for segment in split_unquoted(command, SEGMENT_RE):
        segment = re.sub(r"^\s*do\s+", "", segment.strip())
        if READER_RE.search(segment):
            # Output redirects are not input sources.
            segment = split_unquoted(segment, REDIRECT_RE)[0]
            try:
                reads.extend(p for token in shlex.split(segment) if (p := local_path(token)))
            except ValueError:
                reads.extend(local_references(segment))
    # Resolve literal loop inputs when the loop variable is later passed to a
    # reader.  Allow harmless commands such as ``echo`` between ``do`` and the
    # read; many transcripts print a filename header before ``cat \"$f\"``.
    for match in LOOP_RE.finditer(command):
        variable, inputs, body = match.groups()
        variable_ref = rf"\$(?:{re.escape(variable)}\b|\{{{re.escape(variable)}\}})"
        reader_uses_variable = any(
            READER_RE.search(segment.strip()) and re.search(variable_ref, segment)
            for segment in split_unquoted(body, SEGMENT_RE)
        )
        if reader_uses_variable:
            reads.extend(local_references(inputs))
    return list(dict.fromkeys(reads)), method


def loop_output_reads(command: str, output: str) -> list[str]:
    """Resolve globbed loop inputs from filename headers in successful output.

    A loop such as ``for f in forecasts/*/*.csv; do echo \"=== $f ===\";
    cat \"$f\"; done`` cannot be expanded from the recorded command alone.  Its
    returned headers do establish the concrete files whose contents follow.
    Only delimiter-only header lines are considered, rather than arbitrary paths
    mentioned inside file content.
    """
    command = shell_body(command)
    if not any(
            READER_RE.search(segment.strip()) and re.search(
                rf"\$(?:{re.escape(match.group(1))}\b|\{{{re.escape(match.group(1))}\}})",
                segment)
            for match in LOOP_RE.finditer(command)
            for segment in split_unquoted(match.group(3), SEGMENT_RE)):
        return []
    reads = []
    for line in output.splitlines():
        header = re.fullmatch(r"\s*(?:={3,}|-{3,})\s*(.+?)\s*(?:={3,}|-{3,})\s*", line)
        if header:
            reads.extend(local_references(header.group(1)))
    return list(dict.fromkeys(reads))


@dataclass
class Audit:
    root: Path
    sources: dict[str, dict] = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    issues: list[dict] = field(default_factory=list)
    seen: set = field(default_factory=set)
    include_presumed: bool = True
    local_reference_records: list[dict] = field(default_factory=list)
    citation_manifest_files: set[Path] = field(default_factory=set)

    def relative(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.root))
        except ValueError:
            return str(path)

    def issue(self, run: dict, path: Path, line: int, issue: str, detail: str = ""):
        self.issues.append({"audit_run_id": run["audit_run_id"], "file": self.relative(path),
                            "line": line, "issue": issue, "detail": detail[:300]})

    @staticmethod
    def source_id(run: dict, locator: str) -> tuple[str, str]:
        """Return (source ID, canonical locator); raises ValueError for an unparseable URL.

        Web sources share one ID across runs; local paths are scoped to their repository.
        """
        remote = locator.startswith(("http://", "https://"))
        canonical = canonical_url(locator) if remote else local_path(locator) or locator
        scope = "web" if remote else run.get("local_scope", run["source"])
        return digest(scope + ":" + canonical), canonical

    def archive_url(self, run: dict, locator: str) -> str:
        """GitHub URL of a file inside a downloaded repository archive, or "".

        The archive folder name joins owner and repository with hyphens, so the
        split must match a GitHub repository already recorded for this run.
        """
        match = ARCHIVE_RE.search(locator)
        if not match:
            return ""
        name, sha, rest = match.groups()
        repos = {(m.group(1) + "/" + m.group(2).removesuffix(".git")).lower()
                 for e in self.events if e["audit_run_id"] == run["audit_run_id"]
                 if (m := GITHUB_REPO_RE.match(e["locator"]))}
        for i, char in enumerate(name):
            if char == "-" and (name[:i] + "/" + name[i + 1:]).lower() in repos:
                return f"https://github.com/{name[:i]}/{name[i + 1:]}/blob/{sha}/{rest}"
        return ""

    def add(self, run: dict, locator: str, evidence: str, path: Path, line: int = 0,
            *, title: str = "", timestamp: str = "", call_id: str = "", note: str = "",
            parent: str = "", sha256: str = "", citation_local: bool = False) -> str:
        remote = locator.startswith(("http://", "https://"))
        if citation_local and (remote or evidence != "cited"):
            raise ValueError("citation_local is only for resolved local citations")
        if not remote and not locator.startswith(LOCAL_ROOTS) and not citation_local:
            # A data path outside the agent's workspace is not a local input.
            url = self.archive_url(run, locator)
            if not url:
                self.issue(run, path, line, "path_outside_workspace", locator)
                return ""
            locator, remote = url, True
            note += "; file inside a downloaded repository archive"
        locator = clean_url(locator) if remote else locator
        if run.get("stage") == "forecast" and run.get("mode") == "offline" and remote:
            if evidence == "accessed":
                raise ValueError(f"Offline forecast has direct web access: {run['audit_run_id']}: {locator}")
            if evidence == "cited":
                evidence = "indirect_reference"
                note += "; offline explanation/code repeats a web reference; not direct web-source use"
        if run.get("setting") == "do-it-all" and not remote:
            if (classify(locator)["source_category"] != "previous_forecast"
                    or not historical_artifact(locator, run.get("date", ""))):
                self.issue(run, path, line, "do_it_all_workspace_artifact", locator)
                return ""
        normalized_local = local_path(locator) if not remote else None
        if (not citation_local and normalized_local
                and normalized_local.startswith(("forecasts/", "reasoning/")) and run.get("date")):
            dated = re.search(r"\d{4}-\d{2}-\d{2}", normalized_local)
            if dated and dated.group() >= run["date"]:
                # The forecast's own outputs and self-checks are not source inputs.
                return ""
        try:
            sid, canonical = self.source_id(run, locator)
        except ValueError:
            self.issue(run, path, line, "invalid_locator", locator)
            return ""
        scope = "web" if remote else run.get("local_scope", run["source"])
        previous = self.sources.get(sid)
        # A later exception label must override a generic/empty search title.
        # Once observed it must survive subsequent records with weaker titles.
        if previous and previous["title"] and not PUBLICATION_EXCEPTION_RE.match(title):
            title = previous["title"]
        info = classify(locator, title, include_presumed=self.include_presumed)
        # Canonical DOI normalization can hide the originating agency/repository
        # host. Save the locator that actually supplied this decision so an
        # online metadata refresh reproduces the same precedence as offline replay.
        info["classification_locator"] = locator
        if sid not in self.sources:
            self.sources[sid] = {"source_id": sid, "canonical_locator": canonical,
                "example_locator": locator, "source_scope": scope,
                "location_type": "web" if remote else "local", "title": title, **info}
        elif title and (not self.sources[sid]["title"] or PUBLICATION_EXCEPTION_RE.match(title)):
            self.sources[sid].update(title=title, **info)
        elif self.sources[sid]["publisher_type"] == "other_unknown" and info["publisher_type"] != "other_unknown":
            self.sources[sid].update(**info)
        key = (run["audit_run_id"], sid, evidence, str(path), line, call_id, parent)
        if key in self.seen:
            return sid
        self.seen.add(key)
        self.events.append({"audit_run_id": run["audit_run_id"], "source_id": sid,
            "evidence_type": evidence, "evidence_file": self.relative(path), "line": line,
            "timestamp": timestamp, "call_id": call_id, "locator": locator,
            "parent_source_id": parent, "input_sha256": sha256, "note": note})
        return sid

    def indirect(self, run, output: str, parents: list[str], path: Path, line: int, timestamp: str, call_id: str):
        if not parents:
            return
        parent = parents[0] if len(parents) == 1 else ""
        for url in urls(output):
            self.add(run, url, "indirect_reference", path, line, timestamp=timestamp, call_id=call_id,
                     parent=parent, note="Reference in returned local content; original access not established")
        # Preserve report identifiers explicitly returned from a summary, not today's summary contents.
        for match in re.finditer(r'"file_name"\s*:\s*"([^"\n]+\.pdf)"', output, re.I):
            self.add(run, "data/referenced_reports/" + match.group(1), "indirect_reference", path, line,
                     parent=parent, timestamp=timestamp, call_id=call_id,
                     note="Report filename in returned content; publisher/identity may be unknown")


def record_command(audit: Audit, run: dict, command: str, output: str, success: bool,
                   path: Path, line: int, timestamp: str = "", call_id: str = ""):
    # GET-like shell downloads are source requests too. Never count URLs in an
    # arbitrary command (echo, code creation, etc.) as web access.
    # Do not inspect code merely being written in a heredoc.
    shell_command = shell_body(command).split("<<", 1)[0]
    http_failed = (not success or failure_reported(output)
                   or bool(re.search(r"^curl: \(\d+\)", output, re.M)))
    for match in re.finditer(r"(?:^|[;&|\n])\s*(curl|wget)\s+([^\n;&|]+)", shell_command):
        try:
            args = shlex.split(match.group(2))
        except ValueError:
            continue
        if any(arg in {"-d", "--data", "--data-raw", "--data-binary", "POST", "PUT", "PATCH", "DELETE"} for arg in args):
            continue
        targets = [arg for arg in args if arg.startswith(("http://", "https://"))]
        headers_only = any(arg in {"-I", "--head", "--spider"} for arg in args)
        file_output = any(arg in {"-o", "-O", "--output", "--output-document"} or arg.startswith("--output=") for arg in args) or ">" in match.group(2)
        for url in targets:
            if http_failed:
                state = "access_failed" if len(targets) == 1 else "access_attempted"
            elif len(targets) == 1 and output.strip() and not headers_only and not file_output:
                state = "accessed"
            else:
                state = "access_attempted"
            audit.add(run, url, state, path, line, timestamp=timestamp, call_id=call_id,
                      note="Shell HTTP request; redirected or header-only retrievals need separate content evidence")
    reads, method = command_reads(command)
    reads = list(dict.fromkeys([*reads, *loop_output_reads(command, output)]))
    searched = search_reads(command, output)
    if not reads and not searched:
        if re.search(r"\bcat\s*>{1,2}.*?<<", command):
            return
        if local_references(command) and re.search(r"read_|read\(|open\(|\b(?:cat|sed|jq|python|pdftotext)\b", command):
            audit.issue(run, path, line, "unresolved_read_command", command)
        return
    # The exit status decides success; error wording inside printed file content does not.
    failed = not success or (method == "python_literal_read" and "Traceback (most recent call last)" in output)
    truncated = bool(TRUNCATED_RE.search(output))
    parents = []
    for source in reads:
        if read_error(output, source):
            status = "access_failed"
        elif failed:
            status = "access_failed" if len(reads) == 1 else "access_attempted"
        elif output.strip() and (not truncated or (len(reads) == 1 and method != "python_literal_read")):
            status = "accessed"
        else:
            # Empty output (e.g. pdftotext into a file) or a truncated multi-file result.
            status = "access_attempted"
        sid = audit.add(run, source, status, path, line, timestamp=timestamp, call_id=call_id,
                        note=method + ("; truncated result" if truncated else ""))
        if status == "accessed" and sid:
            parents.append(sid)
    for source in searched:
        sid = audit.add(run, source, "accessed", path, line, timestamp=timestamp, call_id=call_id,
                        note="shell_search; matching passages establish partial access only")
        if sid:
            parents.append(sid)
    if reads and (truncated or failed):
        audit.issue(run, path, line, "ambiguous_or_incomplete_read", "Some requested files may not have returned content")
    # Even a truncated multi-file read can demonstrate indirect references in visible output.
    audit.indirect(run, output, parents or ([""] if truncated else []), path, line, timestamp, call_id)


def parse_claude(audit: Audit, run: dict, path: Path):
    calls, results, seen_records = {}, set(), set()
    for line, record in jsonl(path, audit.issues):
        key = record.get("uuid")
        if key and key in seen_records:
            continue
        seen_records.add(key)
        message = record.get("message") or {}
        if not isinstance(message, dict):
            continue
        content = message.get("content") or []
        if not isinstance(content, list):
            continue
        stamp = record.get("timestamp", "")
        if stamp and (not run.get("recorded_start") or stamp < run["recorded_start"]):
            run["recorded_start"] = stamp
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                calls[block.get("id")] = block
                run["n_tool_calls"] += 1
            if block.get("type") != "tool_result":
                continue
            cid = block.get("tool_use_id")
            if cid not in calls or cid in results:
                continue
            results.add(cid)
            call = calls[cid]
            name, args = call.get("name", ""), call.get("input") or {}
            output = text_content(block.get("content"))
            extra = record.get("toolUseResult") or {}
            # The tool's own error status is authoritative. Read, Grep and Bash results
            # quote file content, which can itself mention "HTTP 403" or "does not exist".
            failed = bool(block.get("is_error"))
            if isinstance(extra, dict):
                failed |= bool(extra.get("interrupted")) or (isinstance(extra.get("code"), int) and extra["code"] >= 400)
            if not failed:
                remember_python_write(run, name, args, path, line)
            if name == "WebSearch":
                # Only the explicit result list; URLs in generated prose aren't fetched pages.
                match = re.search(r"Links:\s*(\[)", output)
                if match:
                    try:
                        links, _ = json.JSONDecoder().raw_decode(output[match.start(1):])
                    except ValueError:
                        links = []
                    for link in links:
                        if isinstance(link, dict) and link.get("url"):
                            audit.add(run, link["url"], "search_result", path, line,
                                      title=link.get("title", ""), timestamp=stamp, call_id=cid)
                else:
                    audit.issue(run, path, line, "search_results_unavailable", "Error or unrecognized search result format")
            elif name == "WebFetch" and args.get("url"):
                # WebFetch reports HTTP errors and unreadable pages as leading prose, not as tool errors.
                failed |= failure_reported(output)
                status = "access_failed" if failed else "accessed" if output.strip() else "access_attempted"
                audit.add(run, args["url"], status, path, line, timestamp=stamp, call_id=cid,
                          note="WebFetch returns extracted content; full-page reading not implied")
            elif name == "Read" and (source := local_path(args.get("file_path", ""))):
                failed |= not FILE_CONTENT_RE.match(output) and failure_reported(output)
                status = "access_failed" if failed else "accessed" if output.strip() else "access_attempted"
                sid = audit.add(run, source, status, path, line, timestamp=stamp, call_id=cid,
                                note="Read tool; may return only part of a file")
                if status == "accessed":
                    audit.indirect(run, output, [sid], path, line, stamp, cid)
            elif name == "Grep":
                mode = args.get("output_mode", "files_with_matches")
                direct = local_path(args.get("path", ""))
                candidates = [direct] if direct else []
                if mode == "content" and not direct:
                    for returned_line in output.splitlines():
                        match = PASSAGE_RE.match(returned_line)
                        if match and (source := local_path(match.group(1))):
                            candidates.append(source)
                elif mode != "content":
                    candidates = local_references(output)
                has_content = bool(output.strip()) and not re.search(r"^No (?:matches|files) found", output)
                parents = []
                for source in dict.fromkeys(candidates):
                    status = "access_failed" if failed else "accessed" if mode == "content" and has_content else "search_result" if mode != "content" else "access_attempted"
                    sid = audit.add(run, source, status, path, line, timestamp=stamp, call_id=cid,
                                    note="Grep " + mode + "; matching passages establish partial access only")
                    if status == "accessed" and sid:
                        parents.append(sid)
                if parents:
                    audit.indirect(run, output, parents, path, line, stamp, cid)
            elif name == "Bash":
                record_command(audit, run, args.get("command", ""), output, not failed, path, line, stamp, cid)
    for cid, call in calls.items():
        if cid not in results and call.get("name") in {"WebFetch", "Read", "WebSearch", "Bash", "Grep"}:
            audit.issue(run, path, 0, "missing_tool_result", cid)
            args = call.get("input") or {}
            source = args.get("url") or local_path(args.get("file_path", ""))
            if source:
                audit.add(run, source, "access_attempted", path, call_id=cid, note="Result missing")


def nested_tool_args(code: str, name: str) -> list[dict]:
    """Read literal JSON arguments from JS orchestration, without evaluating JS."""
    out = []
    for match in re.finditer(r"(?:tools\.)?" + re.escape(name) + r"\s*\(\s*", code):
        try:
            value, _ = json.JSONDecoder().raw_decode(code[match.end():])
        except ValueError:
            continue
        if isinstance(value, dict):
            out.append(value)
    return out


WEB_HEADER = re.compile(r"^([^\n]{1,1500}?) \((https?://[^\n]+|)\)\n([^\n]*(?:wordlim|Source:|Content type:)[^\n]*)", re.M)


def codex_web_result(audit: Audit, run: dict, output: str, requests: list[dict],
                     refs: dict[str, str], path: Path, line: int, stamp: str, cid: str):
    # Archived web strings sometimes preserve escaped newlines after JSON decoding.
    output = output.replace("\\n", "\n").replace('\\"', '"')
    output = re.sub(r"-{20,}", "\n", output)
    returned = set()
    headers = list(WEB_HEADER.finditer(output))
    for i, match in enumerate(headers):
        title, url, meta = match.groups()
        if not url:
            original = re.search(r'"(?:ref_id|rid)"\s*:\s*"([^"]+)"', meta)
            ref = original.group(1) if original else ""
            url = ref if ref.startswith("http") else refs.get(ref, "")
            if not url:
                audit.issue(run, path, line, "unresolved_failed_web_reference", ref)
                continue
        url = clean_url(url)
        section = output[match.end(): headers[i + 1].start() if i + 1 < len(headers) else len(output)]
        for ref in re.findall(r"turn\w+(?:search|view|fetch|news)\d+", meta):
            refs[ref] = url
        failed = bool(FAIL_RE.search(title + "\n" + meta + "\n" + section[:500]))
        opened = bool(re.search(r"Source:\s*(?:open|click|find)\(", meta))
        evidence = "access_failed" if failed else "accessed" if opened else "search_result"
        audit.add(run, url, evidence, path, line, title=title, timestamp=stamp, call_id=cid,
                  note="Saved web result header; content may be partial")
        returned.add(canonical_url(url))
    # A requested URL without a corresponding content header remains an attempt.
    for args in requests:
        for action in ("open", "find", "click"):
            for item in args.get(action, []) or []:
                ref = item.get("ref_id") or item.get("rid") or ""
                url = ref if ref.startswith("http") else refs.get(ref)
                if action == "click":
                    # The ref identifies the parent page, not the clicked destination.
                    continue
                if url and canonical_url(url) not in returned:
                    status = "access_failed" if FAIL_RE.search(output) and len(requests) == 1 and len(args.get(action, [])) == 1 else "access_attempted"
                    audit.add(run, url, status, path, line, timestamp=stamp, call_id=cid,
                              note="No matching returned content header")
                elif ref and not url:
                    audit.issue(run, path, line, "unresolved_web_reference", ref)
    if not headers:
        audit.issue(run, path, line, "web_result_without_headers", "Request recorded, returned sources could not be identified")


def parse_codex(audit: Audit, run: dict, directory: Path):
    events = directory / "events.jsonl"
    have_commands = False
    if events.is_file():
        for line, record in jsonl(events, audit.issues):
            item = record.get("item") or {}
            if record.get("type") != "item.completed" or item.get("type") != "command_execution":
                continue
            have_commands = True
            run["n_tool_calls"] += 1
            record_command(audit, run, item.get("command", ""), item.get("aggregated_output", ""),
                           item.get("exit_code") == 0, events, line, record.get("timestamp", ""), item.get("id", ""))
    seen_calls, refs = set(), {}
    for path in sorted((directory / "session").rglob("*.jsonl")):
        pending = {}
        for line, record in jsonl(path, audit.issues):
            d = record.get("payload") or {}
            typ, cid = d.get("type"), d.get("call_id") or d.get("id")
            stamp = record.get("timestamp", "")
            if stamp and (not run.get("recorded_start") or stamp < run["recorded_start"]):
                run["recorded_start"] = stamp
            if typ in {"custom_tool_call", "function_call"}:
                code = d.get("input") or d.get("arguments") or ""
                requests = nested_tool_args(code, "web__run") + nested_tool_args(code, "web.run")
                if d.get("name") in {"web.run", "web__run"}:
                    try:
                        requests.append(json.loads(code))
                    except ValueError:
                        pass
                commands = nested_tool_args(code, "exec_command") if not have_commands else []
                if requests or commands or "web__run" in code or "web.run" in code:
                    pending[cid] = (requests, commands)
                    run["n_tool_calls"] += 1
            elif typ in {"custom_tool_call_output", "function_call_output"} and cid in pending and cid not in seen_calls:
                seen_calls.add(cid)
                requests, commands = pending.pop(cid)
                output = text_content(d.get("output"))
                if requests or WEB_HEADER.search(output):
                    codex_web_result(audit, run, output, requests, refs, path, line, stamp, cid)
                elif not commands:
                    audit.issue(run, path, line, "unparsed_web_call", "Nonliteral orchestration arguments")
                for command in commands:
                    # No structured exit status in some rollouts: do not assume success.
                    success = bool(re.search(r'"exit_code"\s*:\s*0|Process exited with code 0', output))
                    record_command(audit, run, command.get("cmd", ""), output, success, path, line, stamp, cid)
            elif typ == "web_search_call":
                audit.issue(run, path, line, "native_web_call", "Native web-call result format requires review")
        for cid, (requests, _) in pending.items():
            audit.issue(run, path, 0, "missing_web_tool_result", cid)
            codex_web_result(audit, run, "", requests, refs, path, 0, "", cid)
    run["_web_refs"] = refs


def parse_python_citations(audit: Audit, run: dict, path: Path, *, text: str | None = None,
                           write_line: int = 0, generated_file: str = "") -> int:
    """Literal web references in generated Python; never execute or scan local paths."""
    if text is None:
        text = path.read_text(errors="replace")
    cited = set()
    for line, content in enumerate(text.splitlines(), 1):
        for match in PYTHON_URL_RE.finditer(content):
            locator = clean_url(match.group())
            try:
                if not urlsplit(locator).hostname:
                    continue
            except ValueError:
                continue
            note = "Explicit web locator in generated Python; access or execution not established"
            if generated_file:
                note += f"; generated file={generated_file}; code line={line}"
            sid = audit.add(run, locator, "cited", path, write_line or line, note=note)
            if sid:
                cited.add(sid)
    return len(cited)


def parse_citations(audit: Audit, run: dict, path: Path, *, local_records=None):
    """Explicit locators throughout final reasoning, including its code blocks."""
    for line, text in enumerate(path.read_text(errors="replace").splitlines(), 1):
        for locator in urls(text):
            audit.add(run, locator, "cited", path, line,
                      note="Explicit locator in saved forecast explanation; influence not established")
        for ref in re.findall(r"turn\w+(?:search|view|fetch|news)\d+", text):
            if ref in run.get("_web_refs", {}):
                audit.add(run, run["_web_refs"][ref], "cited", path, line,
                          note="Citation reference resolved through this run's saved web results")
            else:
                audit.issue(run, path, line, "unresolved_citation_reference", ref)
    if local_records is None:
        local_records = scan_documents(
            run, {audit.relative(path): path.read_text(errors="replace")},
            inventory_from_events(e for e in audit.events if e["audit_run_id"] == run["audit_run_id"]),
            run.get("_citation_input_paths", set()), classifier=classify)
    for row in local_records:
        if row["classification_status"] == "classified" and row["resolution_status"] == "resolved":
            sid = audit.add(run, row["resolved_path"], "cited", path, row["line"], citation_local=True,
                            note="Local citation resolved by " + row["reason_code"])
            row["source_id"] = sid
        audit.local_reference_records.append(row)


def parse_manifest(audit: Audit, run: dict, path: Path):
    data = json.loads(path.read_text())
    if run.get("setting") == "do-it-all":
        for item in data.get("files", []):
            if (isinstance(item, dict) and item.get("size", 0) > 0
                    and str(item.get("path", "")).startswith(LOCAL_ROOTS)
                    and not (classify(item["path"])["source_category"] == "previous_forecast"
                             and historical_artifact(item["path"], run.get("date", "")))):
                raise ValueError(f"Do-it-all has a nonempty mounted local input: {run['audit_run_id']}: {item['path']}")
    run.setdefault("_citation_input_paths", set()).update(manifest_paths(data))
    audit.citation_manifest_files.add(path)
    for item in data.get("files", []):
        if not isinstance(item, dict) or not (source := local_path(item.get("path", ""))):
            continue
        if run.get("setting") == "do-it-all" and item.get("size") == 0:
            continue  # Empty history placeholders do not establish availability.
        audit.add(run, source, "available", path, timestamp=(data.get("bundle") or {}).get("available_at", ""),
                  sha256=item.get("sha256", ""),
                  note="Listed in input manifest; availability/contents not independently verified; size=" + str(item.get("size", "unknown")))
