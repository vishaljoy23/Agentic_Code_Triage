"""Unit tests for M3 streaming sliding/tumbling windows, burst detection, and drift detection."""

from datetime import datetime, timedelta, timezone

from src.common.config import load_maintainers
from src.common.schemas import ActionType, ContributorGroup
from src.m3_stream_analytics.bytewax_flow import StreamStateTracker
from src.m3_stream_analytics.detectors import EWMABurstDetector, PageHinkleyDriftDetector


def test_sliding_window_matches_batch_exact():
    maintainers = load_maintainers()
    tracker = StreamStateTracker(maintainers, sliding_window_hours=24)
    t0 = datetime(2024, 10, 1, 0, 0, tzinfo=timezone.utc)

    # Record an expired event (26 hours old relative to t0+26h)
    tracker.record_decision_outcome(
        t0, ContributorGroup.FIRST_TIME_ESL, True, False, ActionType.CLOSE_SLOP, False
    )
    # Record 4 events inside active 24h window: 2 wrong unreviewed, 1 wrong escalated, 1 correct
    t1 = t0 + timedelta(hours=25)
    tracker.record_decision_outcome(t1, ContributorGroup.FIRST_TIME_ESL, True, False, ActionType.CLOSE_SLOP, False)
    tracker.record_decision_outcome(t1 + timedelta(minutes=10), ContributorGroup.FIRST_TIME_ESL, True, False, ActionType.CLOSE_SLOP, False)
    tracker.record_decision_outcome(t1 + timedelta(minutes=20), ContributorGroup.FIRST_TIME_ESL, True, True, ActionType.CLOSE_SLOP, False)
    tracker.record_decision_outcome(t1 + timedelta(minutes=30), ContributorGroup.FIRST_TIME_ESL, False, False, ActionType.LABEL_ONLY, False)

    overall_miss, groups = tracker.compute_group_states(now=t1 + timedelta(hours=1))
    esl = groups[ContributorGroup.FIRST_TIME_ESL]
    assert esl.window_total_actions == 4
    assert esl.window_wrong_total == 3
    assert esl.window_wrong_unreviewed == 2
    assert abs(esl.miss_rate - (2.0 / 3.0)) < 1e-6
    assert abs(overall_miss - (2.0 / 3.0)) < 1e-6


def test_burst_and_drift_detectors():
    burst = EWMABurstDetector(alpha=0.25, z_threshold=2.0, min_samples=6)
    for val in [10, 11, 9, 10, 12, 10, 11]:
        flag, _ = burst.update(val)
        assert not flag
    flag, z = burst.update(45)
    assert flag and z > 2.0

    drift = PageHinkleyDriftDetector(delta=0.005, threshold_lambda=5.0, min_instances=10)
    detected = False
    for _ in range(30):
        drift.update(0.05)
    for _ in range(40):
        d, _ = drift.update(0.85)
        if d:
            detected = True
            break
    assert detected
