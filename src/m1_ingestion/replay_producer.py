"""M1: Replays historical GH Archive / NLBSE'24 events in event-time order into `gh-events`."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterator, List, Optional

import pandas as pd

from src.common.kafka_utils import KafkaBrokerAdapter
from src.common.schemas import EventType, GHEvent


def load_events_from_parquet(parquet_path: Path, limit: Optional[int] = None) -> List[GHEvent]:
    """Load and sort GitHub events in strict event-time order."""
    df = pd.read_parquet(parquet_path)
    df = df.sort_values("created_at", ascending=True)
    if limit is not None:
        df = df.head(limit)

    events: List[GHEvent] = []
    for row in df.to_dict(orient="records"):
        labels = row.get("labels", [])
        if isinstance(labels, str):
            labels = json.loads(labels) if labels.startswith("[") else [labels] if labels else []
        elif not isinstance(labels, list):
            labels = list(labels) if labels is not None else []

        changed_files = row.get("changed_files", [])
        if isinstance(changed_files, str):
            changed_files = json.loads(changed_files) if changed_files.startswith("[") else []
        elif not isinstance(changed_files, list):
            changed_files = list(changed_files) if changed_files is not None else []

        events.append(
            GHEvent(
                event_id=str(row["event_id"]),
                event_type=EventType(row["event_type"]),
                created_at=pd.Timestamp(row["created_at"]).to_pydatetime(),
                repo=str(row["repo"]),
                number=int(row["number"]),
                actor_login=str(row["actor_login"]),
                action=str(row.get("action", "opened")),
                title=str(row.get("title", "")),
                body=str(row.get("body", "")),
                labels=labels,
                author_association=str(row.get("author_association", "NONE")),
                changed_files=changed_files,
                diff_size_lines=int(row.get("diff_size_lines", 0)),
                ground_truth_label=row.get("ground_truth_label"),
                ground_truth_outcome=row.get("ground_truth_outcome"),
                is_genuine_slop=bool(row.get("is_genuine_slop", False)),
                is_esl_proxy=bool(row.get("is_esl_proxy", False)),
            )
        )
    return events


def replay_stream(
    events: List[GHEvent],
    broker: KafkaBrokerAdapter,
    topic: str = "gh-events",
    replay_speed: float = 0.0,
) -> Iterator[GHEvent]:
    """Publish events in event-time order keyed by (repo, number).

    Args:
        events: Sorted list of GHEvent records.
        broker: KafkaBrokerAdapter (Redpanda or LocalTopicBroker).
        topic: Target Kafka topic name.
        replay_speed: 0.0 for max-throughput deterministic replay; >0 scales inter-arrival sleep.
    """
    prev_ts = None
    for event in events:
        if replay_speed > 0.0 and prev_ts is not None:
            delta_sec = max(0.0, (event.created_at - prev_ts).total_seconds())
            sleep_sec = min(0.05, delta_sec / replay_speed)
            if sleep_sec > 0:
                time.sleep(sleep_sec)
        prev_ts = event.created_at
        key = f"{event.repo}#{event.number}"
        broker.publish(topic, key, event)
        yield event
    broker.flush()
