"""Predeclared category eligibility for the seven forecast data settings.

Eligibility is an experimental-design denominator, not observed access or a
claim that every web category has relevant material at every forecast date.
Claude's shared processed directory includes the mobility README even in the
counts families. Codex only mounts mobility material for all-data.
"""
from __future__ import annotations

SOURCE_GROUPS = {
    "Prepared summaries": {"prepared_summary"},
    "Previous forecasts": {"previous_forecast"},
    "Local numerical data": {"epidemiological_data"},
    "Mobility data": {"mobility_data"},
    "Metadata / inventories": {"metadata_inventory"},
    "WHO": {"who"},
    "Public-health agencies excluding WHO": {"public_health_non_who"},
    "Peer-reviewed publications (presumed)": {"journal_publication"},
    "Other research sources": {"preprint", "academic_research_other"},
    "External forecasts / model results": {"external_model_output"},
    "Web data repositories": {"repository_data"},
    "Repository code / documentation": {"repository_code"},
    "News": {"news_media"},
    "Humanitarian / NGO": {"humanitarian_ngo"},
    "Methods / teaching material": {"methods_teaching"},
    "Other web / social": {"repository_unknown", "social_x", "social_facebook", "social_reddit",
                           "social_media_other", "youtube", "other_web", "web_unknown"},
}

LOCAL_LABELS = frozenset(list(SOURCE_GROUPS)[:5])
WEB_LABELS = frozenset(SOURCE_GROUPS) - LOCAL_LABELS
DATA_SETTINGS = [(family, mode) for family in
                 ("counts", "counts-report-summaries", "all-data")
                 for mode in ("offline", "online")] + [("do-it-all", "online")]


def eligible_categories(source: str, family: str, mode: str) -> frozenset[str]:
    """Allowed category universe, fixed independently of the observed citations."""
    if source not in {"Claude", "Codex"} or (family, mode) not in DATA_SETTINGS:
        raise ValueError(f"Unknown source/data setting: {source}, {family}, {mode}")
    if family == "do-it-all":
        return WEB_LABELS | {"Previous forecasts"}
    local = {"Local numerical data", "Metadata / inventories", "Previous forecasts"}
    if family != "counts":
        local.add("Prepared summaries")
    if source == "Claude" or family == "all-data":
        local.add("Mobility data")
    return frozenset(local) | (WEB_LABELS if mode == "online" else frozenset())


