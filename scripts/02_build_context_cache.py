"""Script 02: Build duplicate vector index and enrich all October 2024 GitHub events (M1 -> M2)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.common.config import DATA_DIR, load_settings
from src.m1_ingestion.replay_producer import load_events_from_parquet
from src.m2_enrichment.context_enricher import ContextEnricher, VectorDuplicateIndex


def main() -> None:
    settings = load_settings()
    raw_parquet = DATA_DIR / "processed" / "gh_archive_oct2024.parquet"
    if not raw_parquet.exists():
        raise FileNotFoundError(f"Missing {raw_parquet}. Run scripts/01_download_datasets.py first.")

    events = load_events_from_parquet(raw_parquet)
    print(f"Loaded {len(events)} raw events. Building duplicate vector index...")

    dup_index = VectorDuplicateIndex(max_features=4096).fit(events)
    idx_path = DATA_DIR / "faiss_index" / "duplicate_index.pkl"
    dup_index.save(idx_path)
    print(f"Saved duplicate vector index to {idx_path}")

    enricher = ContextEnricher(duplicate_index=dup_index, settings=settings)
    enriched = enricher.process_batch(events)

    out_path = DATA_DIR / "processed" / "enriched_events.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for ev in enriched:
            f.write(ev.model_dump_json() + "\n")

    # Summary stats
    groups = pd.Series([e.contributor_group.value for e in enriched]).value_counts().to_dict()
    sec_count = sum(1 for e in enriched if e.touches_security_path)
    print(f"Enriched {len(enriched)} events -> {out_path}")
    print(f"Contributor group distribution: {groups}")
    print(f"Security-sensitive events: {sec_count}")


if __name__ == "__main__":
    main()
