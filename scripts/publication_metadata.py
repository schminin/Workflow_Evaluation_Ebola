"""Saved identifier metadata, shared by the online refresher and offline audit.

Identifiers refer to the cited version. Related/preprint/published-version links
are deliberately not used as aliases. Importing this module never uses network.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit
import config

CACHE_FILE = config.INPUTS / "source_rules" / "publication_metadata.json"
METADATA_FIELDS = ["publication_identifier", "publication_doi", "publication_resolved_url",
                   "publication_metadata_title", "publication_article_types",
                   "publication_metadata_journal", "publication_metadata_issns", "publication_metadata_evidence_url",
                   "publication_metadata_checked_at", "publication_resolution_status", "publication_resolution_error",
                   "publication_publisher_types", "publication_publisher_type_evidence_url",
                   "publication_publisher_types_checked_at"]
DOI_HOSTS = {"doi.org", "dx.doi.org", "link.springer.com", "link.springernature.com",
             "frontiersin.org", "onlinelibrary.wiley.com", "journals.plos.org",
             "bmj.com", "bmjopen.bmj.com", "science.org", "pnas.org", "nejm.org",
             "royalsocietypublishing.org", "tandfonline.com", "journals.sagepub.com",
             "journals.asm.org"}


def identifier_for_url(url: str) -> str:
    """Recognize article identifiers only on relevant hosts and article paths."""
    parts = urlsplit(url)
    host = (parts.hostname or "").lower().removeprefix("www.")
    # Log extraction sometimes retains a closing prose/shell quote. Repair the
    # lookup only; do not change historical canonical locators or source IDs.
    path = unquote(parts.path).rstrip("'\u2019\u201d").rstrip("/")
    # EID encodes volume, issue and manuscript number in its article routes.
    # This yields a lookup key only: the API must confirm that exact DOI before
    # its journal/type metadata is used. News, issues and homepages do not match.
    if host == "wwwnc.cdc.gov" and (m := re.fullmatch(
            r"/eid/article/(\d{1,2})/(\d{1,2})/(?:pdfs/)?(\d{2})-(\d{4})"
            r"(?:_article|-[ft]\d+|(?:-combined|-app\d+)?\.pdf)?", path, re.I)):
        return f"doi:10.3201/eid{int(m[1]):02d}{int(m[2]):02d}.{m[3]}{m[4]}"
    # Springer article PDFs and figure/table pages identify the parent article.
    # These are publisher routes, not arbitrary suffixes of a DOI.org identifier.
    if host in {"link.springer.com", "link.springernature.com"} or host.endswith(".biomedcentral.com"):
        if m := re.fullmatch(
                r"/(?:articles?|content/pdf|counter/pdf)/(10\.\d{4,9}/[^/]+?)"
                r"(?:\.pdf|/(?:figures|tables)/\d+)?", path, re.I):
            return "doi:" + m[1].lower()
    if host in {"pmc.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov", "europepmc.org"}:
        if m := re.fullmatch(r"/(?:pmc/)?articles?/(PMC\d+)(?:/pdf/[^/]+)?", path, re.I):
            return "pmcid:" + m[1].upper()
        if host == "europepmc.org" and (m := re.fullmatch(r"/articles?/(?:MED|PPR)/(\d+)", path, re.I)):
            if "/MED/" in path.upper():
                return "pmid:" + m[1]
    if host == "pubmed.ncbi.nlm.nih.gov" and re.fullmatch(r"/\d+", path):
        return "pmid:" + path[1:]
    if host == "ncbi.nlm.nih.gov" and (m := re.fullmatch(r"/pubmed/(\d+)", path)):
        return "pmid:" + m[1]
    # Lancet's PII is also the suffix of its Elsevier DOI. Keep parentheses.
    if host in {"thelancet.com", "lancet.com", "linkinghub.elsevier.com", "sciencedirect.com"}:
        if m := re.search(r"/(?:PII)?(S\d{4}-\d{4}\(\d{2}\)\d{5}-[\dX])(?:/|$)", path, re.I):
            return "doi:10.1016/" + m[1].lower()
        if m := re.search(r"/(?:PII)?S(01406736|14733099|2214109X)(\d{2})(\d{5})([\dX])(?:/|$)", path, re.I):
            issn = m[1][:4] + "-" + m[1][4:]
            return f"doi:10.1016/s{issn}({m[2]}){m[3]}-{m[4]}".lower()
    if host == "nature.com" and (m := re.fullmatch(r"/articles/([a-z0-9-]+?)(?:\.pdf)?", path, re.I)):
        return "doi:10.1038/" + m[1].lower()
    if host in DOI_HOSTS or host.endswith(".biomedcentral.com"):
        candidate = parse_qs(parts.query).get("id", [path])[0] if host == "journals.plos.org" else path
        if m := re.search(r"(?:^|/)(10\.\d{4,9}/[^\s?#]+)", candidate, re.I):
            doi = re.sub(r"/(?:full|abstract|pdf|epdf)$", "", m[1], flags=re.I)
            # OUP's numeric webpage ID can leak into DOI links in saved logs.
            # Only repair its modern letter+number article codes, not legacy DOIs.
            doi = re.sub(r"^(10\.1093/[a-z]+/[a-z]{2,6}\d{3,6})/\d{6,}$", r"\1", doi, flags=re.I)
            return "doi:" + doi.lower()
    return ""


def load_metadata(path: Path = CACHE_FILE) -> dict:
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    if data.get("schema_version") != 1 or not isinstance(data.get("records"), dict):
        raise ValueError(f"{path}: unsupported publication metadata cache")
    return data["records"]


def metadata_for_url(url: str, records: dict) -> dict:
    """A DOI lookup can enrich an exact PMC/PubMed identity, never a related work."""
    key = identifier_for_url(url)
    record = dict(records.get(key, {}))
    if record.get("doi") and key != "doi:" + record["doi"]:
        doi_record = records.get("doi:" + record["doi"], {})
        if doi_record.get("status") == "ok":
            # Repository metadata has more specific article types than Crossref.
            record["resolved_url"] = doi_record.get("resolved_url", "")
            record["types"] = sorted(set(record.get("types", []) + doi_record.get("types", [])))
            record.update({k: v for k, v in doi_record.items() if k.startswith("publisher_")})
            record["evidence_urls"] = list(dict.fromkeys(
                record.get("evidence_urls", []) + doi_record.get("evidence_urls", [])))
    return record


def metadata_columns(url: str, records: dict) -> dict[str, str]:
    key = identifier_for_url(url)
    record = metadata_for_url(url, records)
    values = [key, record.get("doi", ""), record.get("resolved_url", ""),
              record.get("title", ""), " | ".join(sorted(set(record.get("types", []) + record.get("publisher_types", [])))),
              record.get("journal", ""), ";".join(record.get("issns", [])), " | ".join(record.get("evidence_urls", [])),
              record.get("checked_at", ""), record.get("status", "not_cached" if key else "unsupported_url"),
              "; ".join(filter(None, [record.get("last_error", ""), record.get("publisher_types_error", "")])),
              " | ".join(record.get("publisher_types", [])), record.get("publisher_type_evidence_url", ""),
              record.get("publisher_types_checked_at", "")]
    return dict(zip(METADATA_FIELDS, values))
