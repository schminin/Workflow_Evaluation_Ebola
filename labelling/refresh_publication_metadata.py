"""Refresh public DOI/PMC/PubMed metadata, then rebuild the audit offline.

Reads results/source_audit/sources.csv and caches exact identifier matches in
data/source_rules/publication_metadata.json, from Europe PMC, Crossref
and the DOI Handle API, with PLOS publisher article types. No article bodies, related versions or fuzzy title
matches are used. Successful lookups last 30 days; misses last 7 days. Transport
errors are retried next run and never erase previously successful evidence.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import config  # noqa: E402
from publication_metadata import CACHE_FILE, identifier_for_url, load_metadata  # noqa: E402

EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
PLOS_SEARCH = "https://api.plos.org/search"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def request_json(url: str) -> dict:
    for attempt in range(3):
        time.sleep(0.15)
        try:
            request = Request(url, headers={"User-Agent": "EbolaForecastSourceAudit/1.0 (publication metadata)",
                                            "Accept": "application/json"})
            with urlopen(request, timeout=25) as response:
                return json.load(response)
        except HTTPError as exc:
            if exc.code == 404:
                return {}
            if exc.code not in {429, 500, 502, 503, 504} or attempt == 2:
                raise
            time.sleep(min(float(exc.headers.get("Retry-After", 2 ** attempt)), 15))
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    return {}


def record_keys(item: dict) -> set[str]:
    keys = set()
    if item.get("doi"):
        keys.add("doi:" + item["doi"].lower())
    if item.get("pmcid"):
        keys.add("pmcid:" + item["pmcid"].upper())
    if item.get("source") == "MED":
        keys.add("pmid:" + item["id"])
    return keys


def normalize_epmc(item: dict, evidence: str) -> dict:
    journal = item.get("journalInfo", {}).get("journal", {})
    types = item.get("pubTypeList", {}).get("pubType", [])
    if item.get("source") == "PPR":
        types = list(dict.fromkeys(types + ["preprint"]))
    return {"status": "ok", "checked_at": now(), "doi": item.get("doi", "").lower(),
            "title": item.get("title", ""), "journal": journal.get("title", ""),
            "issns": sorted({journal[k] for k in ["issn", "essn"] if journal.get(k)}),
            "types": types, "resolved_url": "", "evidence_urls": [evidence]}


def fetch_epmc(keys: list[str]) -> dict:
    clauses = []
    for key in keys:
        kind, value = key.split(":", 1)
        if kind == "doi":
            clauses.append('DOI:"' + value.replace('"', '') + '"')
        elif kind == "pmcid":
            clauses.append("PMCID:" + value)
        else:
            clauses.append("(EXT_ID:" + value + " AND SRC:MED)")
    params = {"query": " OR ".join(clauses), "format": "json", "resultType": "core", "pageSize": 1000}
    url = EUROPE_PMC + "?" + urlencode(params)
    data = request_json(url)
    items = data.get("resultList", {}).get("result", [])
    if data.get("hitCount", 0) > len(items):
        raise ValueError("Europe PMC response truncated; reduce batch size")
    result = {}
    for key in keys:
        matches = [item for item in items if key in record_keys(item)]
        # Prefer MED's detailed article types for duplicate records of the SAME DOI.
        matches.sort(key=lambda item: item.get("source") != "MED")
        if matches:
            result[key] = normalize_epmc(matches[0], EUROPE_PMC + "?" + urlencode({
                "query": clauses[keys.index(key)], "format": "json", "resultType": "core"}))
        else:
            result[key] = {"status": "not_found", "checked_at": now(), "evidence_urls": [url]}
    return result


def fetch_doi(key: str, existing: dict) -> dict:
    doi = key.removeprefix("doi:")
    record = dict(existing)
    evidence = list(record.get("evidence_urls", []))
    errors = []
    # Crossref supplies titles/types for DOIs absent from Europe PMC. It is NOT
    # peer-review evidence: journal-article also includes editorials and news.
    if record.get("status") != "ok":
        url = "https://api.crossref.org/works/" + quote(doi, safe="")
        try:
            data = request_json(url).get("message", {})
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
            data = {}
        if data.get("DOI", "").lower() == doi:
            record.update(status="ok", doi=doi, title=" ".join(data.get("title", [])),
                          journal=" | ".join(data.get("container-title", [])),
                          issns=data.get("ISSN", []), types=[data.get("type", "")],
                          resolved_url=data.get("resource", {}).get("primary", {}).get("URL", ""))
            evidence.append(url)
    url = "https://doi.org/api/handles/" + quote(doi, safe="/")
    try:
        data = request_json(url)
    except (OSError, ValueError) as exc:
        errors.append(str(exc))
        data = {}
    if data.get("responseCode") == 1 and data.get("handle", "").lower() == doi:
        destinations = [v.get("data", {}).get("value", "") for v in data.get("values", [])
                        if v.get("type") == "URL" and v.get("data", {}).get("format") == "string"]
        destinations = [u for u in destinations if isinstance(u, str) and u.startswith(("https://", "http://"))]
        if destinations:
            record.update(status="ok", doi=doi, resolved_url=destinations[0])
            evidence.append(url)
    record.update(checked_at=now(), evidence_urls=list(dict.fromkeys(evidence)))
    record.setdefault("status", "not_found")
    if errors:
        record.update(last_error="; ".join(errors), last_attempt=now())
        if record["status"] != "ok":
            record["status"] = "error"
    else:
        record.pop("last_error", None)
    return record


def needs_refresh(record: dict, refresh: bool = False) -> bool:
    if refresh or not record or record.get("last_error") or record.get("status") == "error":
        return True
    checked = datetime.fromisoformat(record["checked_at"])
    return (datetime.now(timezone.utc) - checked).days >= (30 if record["status"] == "ok" else 7)


def save_cache(path: Path, records: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"schema_version": 1, "records": records}, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def fetch_plos_types(dois: list[str]) -> dict:
    """Publisher content labels, matched by exact DOI, never by article title."""
    query = " OR ".join('id:"' + doi.replace('"', '') + '"' for doi in dois)
    url = PLOS_SEARCH + "?" + urlencode({"q": query, "wt": "json", "rows": len(dois),
                                        "fl": "id,article_type,journal,eissn,title_display"})
    response = request_json(url).get("response", {})
    docs = response.get("docs", [])
    if response.get("numFound", 0) > len(docs):
        raise ValueError("PLOS response truncated")
    result = {}
    for item in docs:
        doi = item.get("id", "").lower()
        if doi in dois and item.get("article_type"):
            types = item["article_type"]
            result[doi] = {"publisher_types": types if isinstance(types, list) else [types],
                           "publisher_type_evidence_url": url,
                           "journal": item.get("journal", ""), "title": item.get("title_display", ""),
                           "issns": [item["eissn"]] if item.get("eissn") else []}
    return result


def refresh_publisher_types(keys: list[str], cache: Path = CACHE_FILE, *, refresh: bool = False,
                            limit: int | None = None) -> int:
    """Enrich every eligible PLOS DOI, including those discovered through PMC."""
    records = load_metadata(cache)
    dois = {key[4:] if key.startswith("doi:") else records.get(key, {}).get("doi", "") for key in keys}
    pending = []
    for doi in sorted(d for d in dois if d.startswith("10.1371/journal.")):
        record = records.get("doi:" + doi, {})
        stamp = record.get("publisher_types_checked_at")
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(stamp)).days if stamp else 999
        if refresh or record.get("publisher_types_error") or age >= (30 if record.get("publisher_types") else 7):
            pending.append(doi)
    if limit is not None:
        pending = pending[:limit]
    errors = 0
    for offset in range(0, len(pending), 20):
        batch = pending[offset:offset + 20]
        try:
            fetched = fetch_plos_types(batch)
            for doi in batch:
                record = records.setdefault("doi:" + doi, {"status": "not_found", "checked_at": now()})
                record.update(publisher_types_checked_at=now())
                record.pop("publisher_types_error", None)
                if info := fetched.get(doi):
                    record.update(status="ok", doi=doi, publisher_types=info["publisher_types"],
                                  publisher_type_evidence_url=info["publisher_type_evidence_url"])
                    for field in ["journal", "title", "issns"]:
                        if not record.get(field):
                            record[field] = info[field]
                    record["evidence_urls"] = list(dict.fromkeys(
                        record.get("evidence_urls", []) + [info["publisher_type_evidence_url"]]))
        except (OSError, ValueError) as exc:
            errors += 1
            for doi in batch:
                record = records.setdefault("doi:" + doi, {"status": "error", "checked_at": now()})
                record.update(publisher_types_error=str(exc))
        save_cache(cache, records)
        print(f"PLOS article types: {min(offset + 20, len(pending))}/{len(pending)}; failed batches: {errors}", flush=True)
        if offset + 20 < len(pending):
            time.sleep(6)  # Keep batch traffic below ten requests per minute.
    return errors


def refresh_identifiers(keys: list[str], cache: Path = CACHE_FILE, *, refresh: bool = False,
                        limit: int | None = None) -> int:
    records = load_metadata(cache)
    keys = sorted(set(keys))
    pending = [key for key in keys if needs_refresh(records.get(key, {}), refresh)]
    if limit is not None:
        pending = pending[:limit]
    print(f"Refreshing {len(pending)}/{len(keys)} identifiers; cache: {cache}", flush=True)
    errors = 0
    for offset in range(0, len(pending), 40):
        batch = pending[offset:offset + 40]
        try:
            fetched = fetch_epmc(batch)
            for key, record in fetched.items():
                # Do not discard a previously resolved landing URL during refresh.
                if record["status"] == "ok":
                    record["resolved_url"] = records.get(key, {}).get("resolved_url", "")
                    record.update({k: v for k, v in records.get(key, {}).items() if k.startswith("publisher_")})
                    if record.get("publisher_type_evidence_url"):
                        record["evidence_urls"].append(record["publisher_type_evidence_url"])
                    records[key] = record
                elif records.get(key, {}).get("status") != "ok":
                    records[key] = record
        except (OSError, ValueError) as exc:
            errors += 1
            for key in batch:
                records[key] = {**records.get(key, {"status": "error"}), "last_attempt": now(),
                                "last_error": str(exc)}
        save_cache(cache, records)
        print(f"Europe PMC: {min(offset + 40, len(pending))}/{len(pending)}", flush=True)
    for i, key in enumerate([k for k in pending if k.startswith("doi:")], 1):
        try:
            records[key] = fetch_doi(key, records.get(key, {}))
            errors += bool(records[key].get("last_error"))
        except (OSError, ValueError) as exc:
            errors += 1
            records[key] = {**records.get(key, {"status": "error"}), "last_attempt": now(),
                            "last_error": str(exc)}
        if i % 25 == 0:
            save_cache(cache, records)
            print(f"DOI destinations: {i}; failed requests: {errors}", flush=True)
    save_cache(cache, records)
    print(f"Saved {len(records)} identifiers; {errors} failed requests (retry on next run).", flush=True)
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, default=config.RESULTS / "source_audit")
    parser.add_argument("--cache", type=Path, default=CACHE_FILE)
    parser.add_argument("--refresh", action="store_true", help="Refresh even unexpired records.")
    parser.add_argument("--limit", type=int, help="Maximum identifiers to refresh in this invocation.")
    parser.add_argument("--publisher-types-only", action="store_true", help="Only refresh publisher content types.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    with (args.audit_dir / "sources.csv").open() as stream:
        keys = [key for row in csv.DictReader(stream)
                if row.get("peer_review_status") != "not_applicable"
                and (key := identifier_for_url(row["canonical_locator"]))]
    errors = 0 if args.publisher_types_only else refresh_identifiers(
        keys, args.cache, refresh=args.refresh, limit=args.limit)
    errors += refresh_publisher_types(keys, args.cache, refresh=args.refresh, limit=args.limit)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
