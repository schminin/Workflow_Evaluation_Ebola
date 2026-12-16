"""Category citation evidence, including known categories without a unique path."""
from pathlib import Path

import pandas as pd


def read_local_references(directory: Path):
    path = directory / "local_references.csv"
    if path.is_file():
        return pd.read_csv(path, keep_default_na=False)
    return None


def cited_category_evidence(run_sources, sources, local_references=None):
    columns = ["audit_run_id", "source_id", "source_category"]
    source_columns = [c for c in ["source_id", "source_category", "location_type"] if c in sources]
    observed = run_sources[run_sources["cited"].astype(str).str.lower().eq("true")].merge(
        sources[source_columns], on="source_id", how="left", validate="many_to_one")
    if local_references is not None and "classification_status" in local_references:
        # The local-reference table is authoritative for local category citations.
        # In particular, identified but undated Python files are not citations.
        if "location_type" in observed:
            observed = observed[observed["location_type"].ne("local")]
        local = local_references[local_references["classification_status"].eq("classified")
                                 & local_references["source_category"].fillna("").ne("")]
        observed = pd.concat([observed[columns], local[columns]], ignore_index=True)
    observed = observed[columns].copy()
    # Missing identities contribute a category, not a fabricated distinct file.
    observed["source_id"] = observed["source_id"].replace("", pd.NA)
    return observed.drop_duplicates().reset_index(drop=True)
