"""M3: Event-time sliding & tumbling window analytics (shared by Bytewax worker and replay engine)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Deque, Dict, List, Optional, Tuple

from src.common.schemas import (
    ActionType,
    ContributorGroup,
    GroupFairnessState,
    MaintainerLiveState,
    MaintainerProfile,
    StreamStateSnapshot,
)
from src.m3_stream_analytics.detectors import EWMABurstDetector, PageHinkleyDriftDetector


@dataclass
class WindowOutcomeRecord:
    timestamp: datetime
    group: ContributorGroup
    agent_was_wrong: bool
    was_escalated: bool
    was_genuine_submission: bool
    was_autonomous_close: bool


class StreamStateTracker:
    """Exact event-time stateful operator for sliding/tumbling windows, burst, and drift detection.

    Designed so streaming window statistics equal batch computations to floating-point precision.
    """

    def __init__(
        self,
        maintainers: List[MaintainerProfile],
        sliding_window_hours: int = 168,
        burst_ewma_alpha: float = 0.25,
        burst_z_threshold: float = 2.5,
        drift_delta: float = 0.005,
        drift_lambda: float = 15.0,
    ) -> None:
        self.sliding_window = timedelta(hours=sliding_window_hours)
        self.records: Deque[WindowOutcomeRecord] = deque()
        self.burst_detector = EWMABurstDetector(alpha=burst_ewma_alpha, z_threshold=burst_z_threshold)
        self.drift_detector = PageHinkleyDriftDetector(delta=drift_delta, threshold_lambda=drift_lambda)

        # Hourly tumbling window state for arrival counts
        self._current_hour_bucket: Optional[datetime] = None
        self._current_hour_count: int = 0
        self.last_burst_detected: bool = False
        self.last_burst_z_score: float = 0.0
        self.last_drift_detected: bool = False
        self.last_drift_stat: float = 0.0
        self.burst_events_count: int = 0
        self.drift_events_count: int = 0

        # Maintainer live state
        self.maintainers: Dict[str, MaintainerLiveState] = {
            m.maintainer_id: MaintainerLiveState(
                maintainer_id=m.maintainer_id,
                weekly_budget_hours=m.weekly_budget_hours,
                remaining_hours=m.weekly_budget_hours,
                dual_price_lambda=0.0,
                queue_length=0,
                expected_delay_minutes=0.0,
                expertise_tags=list(m.expertise_tags),
                catch_probability_base=m.catch_probability_base,
            )
            for m in maintainers
        }

        # Fairness prices per group
        self.fairness_prices: Dict[ContributorGroup, float] = {g: 0.0 for g in ContributorGroup}
        self._last_timestamp: Optional[datetime] = None

    def _evict_expired(self, now: datetime) -> None:
        cutoff = now - self.sliding_window
        while self.records and self.records[0].timestamp < cutoff:
            self.records.popleft()

    def record_arrival(self, event_time: datetime) -> Tuple[bool, float]:
        """Advance tumbling hourly arrival window and run EWMA burst detection."""
        self._last_timestamp = event_time
        hour_bucket = event_time.replace(minute=0, second=0, microsecond=0)
        if self._current_hour_bucket is None:
            self._current_hour_bucket = hour_bucket
            self._current_hour_count = 1
            return self.last_burst_detected, self.last_burst_z_score

        if hour_bucket == self._current_hour_bucket:
            self._current_hour_count += 1
        elif hour_bucket > self._current_hour_bucket:
            burst, z = self.burst_detector.update(float(self._current_hour_count))
            self.last_burst_detected = burst
            self.last_burst_z_score = z
            if burst:
                self.burst_events_count += 1
            self._current_hour_bucket = hour_bucket
            self._current_hour_count = 1
        return self.last_burst_detected, self.last_burst_z_score

    def record_decision_outcome(
        self,
        event_time: datetime,
        group: ContributorGroup,
        agent_was_wrong: bool,
        was_escalated: bool,
        proposed_action: ActionType,
        is_genuine_slop: bool,
    ) -> Tuple[bool, float]:
        """Insert a decision outcome into the 7-day sliding window and run drift detection."""
        self._last_timestamp = event_time
        self._evict_expired(event_time)

        is_close_action = proposed_action in {ActionType.CLOSE_SLOP, ActionType.CLOSE_DUPLICATE}
        was_autonomous_close = (not was_escalated) and is_close_action
        was_genuine_submission = not is_genuine_slop

        self.records.append(
            WindowOutcomeRecord(
                timestamp=event_time,
                group=group,
                agent_was_wrong=agent_was_wrong,
                was_escalated=was_escalated,
                was_genuine_submission=was_genuine_submission,
                was_autonomous_close=was_autonomous_close,
            )
        )

        drift, stat = self.drift_detector.update(1.0 if agent_was_wrong else 0.0)
        self.last_drift_detected = drift
        self.last_drift_stat = stat
        if drift:
            self.drift_events_count += 1
        return drift, stat

    def compute_group_states(self, now: Optional[datetime] = None) -> Tuple[float, Dict[ContributorGroup, GroupFairnessState]]:
        """Compute exact sliding-window miss rates M_g(t), wrongful-close rates, and overall M(t)."""
        if now is not None:
            self._evict_expired(now)

        totals = {g: 0 for g in ContributorGroup}
        wrong_totals = {g: 0 for g in ContributorGroup}
        wrong_unreviewed = {g: 0 for g in ContributorGroup}
        genuine_counts = {g: 0 for g in ContributorGroup}
        wrongful_auto_closes = {g: 0 for g in ContributorGroup}

        all_wrong = 0
        all_wrong_unreviewed = 0

        for rec in self.records:
            g = rec.group
            totals[g] += 1
            if rec.agent_was_wrong:
                wrong_totals[g] += 1
                all_wrong += 1
                if not rec.was_escalated:
                    wrong_unreviewed[g] += 1
                    all_wrong_unreviewed += 1
            if rec.was_genuine_submission:
                genuine_counts[g] += 1
                if rec.was_autonomous_close and rec.agent_was_wrong:
                    wrongful_auto_closes[g] += 1

        overall_miss_rate = all_wrong_unreviewed / max(1, all_wrong)

        group_states: Dict[ContributorGroup, GroupFairnessState] = {}
        for g in ContributorGroup:
            m_g = wrong_unreviewed[g] / max(1, wrong_totals[g])
            wcr_g = wrongful_auto_closes[g] / max(1, genuine_counts[g])
            group_states[g] = GroupFairnessState(
                group=g,
                window_total_actions=totals[g],
                window_wrong_total=wrong_totals[g],
                window_wrong_unreviewed=wrong_unreviewed[g],
                window_genuine_submissions=genuine_counts[g],
                window_wrongful_auto_closes=wrongful_auto_closes[g],
                miss_rate=m_g,
                wrongful_close_rate=wcr_g,
                fairness_price_mu=self.fairness_prices[g],
            )
        return overall_miss_rate, group_states

    def snapshot(self, now: Optional[datetime] = None, repo: str = "ALL") -> StreamStateSnapshot:
        ts = now or self._last_timestamp or datetime.utcnow()
        overall_miss, groups = self.compute_group_states(now=ts)
        return StreamStateSnapshot(
            timestamp=ts,
            repo=repo,
            overall_miss_rate=overall_miss,
            burst_detected=self.last_burst_detected,
            burst_z_score=self.last_burst_z_score,
            drift_detected=self.last_drift_detected,
            drift_statistic=self.last_drift_stat,
            maintainers={k: v.model_copy(deep=True) for k, v in self.maintainers.items()},
            groups=groups,
        )


def build_bytewax_dataflow(
    maintainers: List[MaintainerProfile],
    kafka_brokers: List[str] | None = None,
):
    """Construct a Bytewax Dataflow wrapping StreamStateTracker when Bytewax is installed."""
    try:
        from bytewax.dataflow import Dataflow  # type: ignore
        import bytewax.operators as op  # type: ignore
        from bytewax.connectors.kafka import operators as kop  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Bytewax optional dependency is not installed. Install with `pip install -e .[streaming]` "
            "or use `StreamStateTracker` directly in local mode."
        ) from exc

    brokers = kafka_brokers or ["localhost:9092"]
    flow = Dataflow("triage_stream_analytics")
    kinp = kop.input("kafka-in", flow, brokers=brokers, topics=["decisions"])
    tracker = StreamStateTracker(maintainers=maintainers)

    def _process(msg):
        return tracker.snapshot().model_dump_json()

    op.map("compute-window-state", kinp.oks, _process)
    return flow
