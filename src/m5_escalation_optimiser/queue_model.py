"""Per-maintainer virtual waiting time & M/M/1 queueing delay model (W_k <= D_max)."""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

from src.common.schemas import MaintainerProfile


class MaintainerQueueModel:
    """Tracks virtual queue backlog and M/M/1 expected delay W_k(t) per maintainer."""

    def __init__(
        self,
        maintainers: List[MaintainerProfile],
        max_delay_minutes: float = 180.0,
    ) -> None:
        self.max_delay_minutes = max_delay_minutes
        self.service_rates_per_min: Dict[str, float] = {
            m.maintainer_id: m.service_rate_per_hour / 60.0 for m in maintainers
        }
        self.backlog_minutes: Dict[str, float] = {m.maintainer_id: 0.0 for m in maintainers}
        self.queue_counts: Dict[str, int] = {m.maintainer_id: 0 for m in maintainers}
        self.last_event_time: Optional[datetime] = None

    def advance_clock(self, now: datetime) -> None:
        """Drain each maintainer's review queue proportionally to elapsed event time."""
        if self.last_event_time is None:
            self.last_event_time = now
            return
        elapsed_min = max(0.0, (now - self.last_event_time).total_seconds() / 60.0)
        if elapsed_min <= 0.0:
            return
        # Maintainers work ~40% of wall-clock hours across a week (active review duty factor)
        effective_drain = elapsed_min * 0.40
        for mid in self.backlog_minutes:
            old_b = self.backlog_minutes[mid]
            new_b = max(0.0, old_b - effective_drain)
            self.backlog_minutes[mid] = new_b
            if old_b > 0:
                ratio = new_b / old_b
                self.queue_counts[mid] = int(round(self.queue_counts[mid] * ratio))
            else:
                self.queue_counts[mid] = 0
        self.last_event_time = now

    def projected_delay_minutes(self, maintainer_id: str, review_minutes: float) -> float:
        """Expected waiting + service time W_k(t) if this action is added to maintainer k's queue."""
        return self.backlog_minutes[maintainer_id] + review_minutes

    def within_sla(self, maintainer_id: str, review_minutes: float) -> bool:
        return self.projected_delay_minutes(maintainer_id, review_minutes) <= self.max_delay_minutes

    def enqueue(self, maintainer_id: str, review_minutes: float) -> float:
        self.backlog_minutes[maintainer_id] += review_minutes
        self.queue_counts[maintainer_id] += 1
        return self.backlog_minutes[maintainer_id]

    def current_delay(self, maintainer_id: str) -> float:
        return self.backlog_minutes[maintainer_id]
