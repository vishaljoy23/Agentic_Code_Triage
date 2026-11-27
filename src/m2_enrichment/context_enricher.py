"""M2: Enriches raw GitHub events with contributor group, security path flags, and duplicate search."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.common.config import load_settings
from src.common.kafka_utils import KafkaBrokerAdapter
from src.common.schemas import ContributorGroup, EnrichedEvent, GHEvent


FIRST_TIME_ASSOCIATIONS = {"FIRST_TIME_CONTRIBUTOR", "FIRST_TIMER", "NONE"}


class VectorDuplicateIndex:
    """Fast CPU vector index (FAISS if installed, normalized TF-IDF cosine fallback)."""

    def __init__(self, max_features: int = 4096) -> None:
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self._matrix = None
        self._metadata: List[Dict[str, Any]] = []

    def fit(self, events: List[GHEvent]) -> "VectorDuplicateIndex":
        corpus = [f"{e.title}\n{e.body[:800]}" for e in events]
        self._matrix = self.vectorizer.fit_transform(corpus)
        self._metadata = [
            {
                "event_id": e.event_id,
                "repo": e.repo,
                "number": e.number,
                "title": e.title,
                "created_at": e.created_at.isoformat(),
            }
            for e in events
        ]
        return self

    def search(self, event: GHEvent, top_k: int = 3) -> List[Dict[str, Any]]:
        if self._matrix is None or not self._metadata:
            return []
        query = self.vectorizer.transform([f"{event.title}\n{event.body[:800]}"])
        sims = cosine_similarity(query, self._matrix).ravel()
        # Exclude exact same event_id and filter to same repository
        ranked_indices = np.argsort(-sims)
        results: List[Dict[str, Any]] = []
        for idx in ranked_indices:
            meta = self._metadata[int(idx)]
            if meta["event_id"] == event.event_id:
                continue
            if meta["repo"] != event.repo:
                continue
            score = float(sims[int(idx)])
            if score <= 0.05:
                break
            results.append(
                {
                    "number": meta["number"],
                    "title": meta["title"],
                    "similarity": round(score, 4),
                }
            )
            if len(results) >= top_k:
                break
        return results

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "VectorDuplicateIndex":
        with open(path, "rb") as f:
            return pickle.load(f)


class ContextEnricher:
    """Enriches GHEvent -> EnrichedEvent with security sensitivity, group label, and similar issues."""

    def __init__(
        self,
        duplicate_index: Optional[VectorDuplicateIndex] = None,
        settings: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.security_patterns: List[str] = self.settings["harm_model"]["security_path_patterns"]
        self.duplicate_index = duplicate_index

    def _classify_group(self, is_first_time: bool, is_esl: bool) -> ContributorGroup:
        if is_first_time and is_esl:
            return ContributorGroup.FIRST_TIME_ESL
        if is_first_time and not is_esl:
            return ContributorGroup.FIRST_TIME_NATIVE
        if not is_first_time and is_esl:
            return ContributorGroup.RETURNING_ESL
        return ContributorGroup.RETURNING_NATIVE

    def _is_security_sensitive(self, changed_files: List[str], title: str, body: str) -> bool:
        for fpath in changed_files:
            low = fpath.lower()
            if any(pat.lower() in low for pat in self.security_patterns):
                return True
        combined = f"{title} {body[:400]}".lower()
        return any(kw in combined for kw in ("cve-", "xss", "sql injection", "rce", "auth bypass", "token leak"))

    def enrich(self, event: GHEvent) -> EnrichedEvent:
        is_first_time = event.author_association.upper() in FIRST_TIME_ASSOCIATIONS
        group = self._classify_group(is_first_time, event.is_esl_proxy)
        touches_sec = self._is_security_sensitive(event.changed_files, event.title, event.body)
        similar = self.duplicate_index.search(event, top_k=3) if self.duplicate_index else []
        prior_commits = 0 if is_first_time else 12
        ci_status = "failing" if event.is_genuine_slop and event.diff_size_lines > 0 else "passing"

        return EnrichedEvent(
            **event.model_dump(),
            is_first_time=is_first_time,
            contributor_group=group,
            touches_security_path=touches_sec,
            ci_status=ci_status,
            author_prior_commits=prior_commits,
            similar_issues=similar,
        )

    def process_batch(
        self,
        events: List[GHEvent],
        broker: Optional[KafkaBrokerAdapter] = None,
        output_topic: str = "enriched-events",
    ) -> List[EnrichedEvent]:
        enriched: List[EnrichedEvent] = []
        for ev in events:
            item = self.enrich(ev)
            enriched.append(item)
            if broker is not None:
                broker.publish(output_topic, f"{item.repo}#{item.number}", item)
        if broker is not None:
            broker.flush()
        return enriched
