"""Kafka (Redpanda) broker abstraction with a deterministic local topic-log fallback."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
from pydantic import BaseModel

from src.common.config import DATA_DIR, get_env


TOPICS = [
    "gh-events",
    "enriched-events",
    "agent-proposals",
    "stream-state",
    "decisions",
    "review-outcomes",
    "feedback",
]


class LocalTopicBroker:
    """In-process durable JSONL-backed topic log mimicking Kafka partitions & offsets."""

    def __init__(self, log_dir: Optional[Path] = None, persist: bool = False) -> None:
        self._topics: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        self._offsets: Dict[Tuple[str, str], int] = defaultdict(int)
        self.persist = persist
        self.log_dir = log_dir or (DATA_DIR / "local_topics")
        if self.persist:
            self.log_dir.mkdir(parents=True, exist_ok=True)

    def publish(self, topic: str, key: str, payload: BaseModel | Dict[str, Any]) -> int:
        serialized = (
            payload.model_dump_json()
            if isinstance(payload, BaseModel)
            else json.dumps(payload, default=str)
        )
        self._topics[topic].append((key, serialized))
        offset = len(self._topics[topic]) - 1
        if self.persist:
            with open(self.log_dir / f"{topic}.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"offset": offset, "key": key, "value": serialized}) + "\n")
        return offset

    def consume(
        self,
        topic: str,
        group_id: str = "default",
        max_messages: Optional[int] = None,
        from_beginning: bool = False,
    ) -> List[Tuple[int, str, str]]:
        start = 0 if from_beginning else self._offsets[(group_id, topic)]
        messages = self._topics[topic][start:]
        if max_messages is not None:
            messages = messages[:max_messages]
        result = [(start + idx, k, v) for idx, (k, v) in enumerate(messages)]
        self._offsets[(group_id, topic)] = start + len(result)
        return result

    def topic_length(self, topic: str) -> int:
        return len(self._topics[topic])

    def reset_offsets(self, group_id: str, topic: Optional[str] = None) -> None:
        if topic:
            self._offsets[(group_id, topic)] = 0
        else:
            for t in list(self._topics.keys()):
                self._offsets[(group_id, t)] = 0


class KafkaBrokerAdapter:
    """Unified interface supporting Redpanda (confluent-kafka) or LocalTopicBroker."""

    def __init__(self, mode: Optional[str] = None, persist_local: bool = False) -> None:
        self.mode = mode or get_env("EXECUTION_MODE", "local")
        self.bootstrap_servers = get_env("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
        self.local = LocalTopicBroker(persist=persist_local)
        self._producer = None

        if self.mode == "docker":
            try:
                from confluent_kafka import Producer  # type: ignore

                self._producer = Producer({"bootstrap.servers": self.bootstrap_servers})
            except Exception:
                # Gracefully fall back to local broker if Redpanda is unreachable
                self.mode = "local"

    def publish(self, topic: str, key: str, payload: BaseModel | Dict[str, Any]) -> int:
        if self.mode == "docker" and self._producer is not None:
            serialized = (
                payload.model_dump_json()
                if isinstance(payload, BaseModel)
                else json.dumps(payload, default=str)
            )
            self._producer.produce(topic, key=key.encode("utf-8"), value=serialized.encode("utf-8"))
            self._producer.poll(0)
            return -1
        return self.local.publish(topic, key, payload)

    def flush(self) -> None:
        if self._producer is not None:
            self._producer.flush()

    def consume_models(
        self,
        topic: str,
        model_cls: Callable[[str], Any],
        group_id: str = "default",
        from_beginning: bool = False,
    ) -> List[Any]:
        rows = self.local.consume(topic, group_id=group_id, from_beginning=from_beginning)
        return [model_cls(val) for _, _, val in rows]
