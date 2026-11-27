"""Unit tests for canonical Pydantic schemas, local broker, and SQLite audit DB."""

from datetime import datetime, timezone

from src.common.db import AuditDatabase
from src.common.kafka_utils import KafkaBrokerAdapter
from src.common.schemas import (
    ActionType,
    ContributorGroup,
    EscalationDecision,
    EventType,
    GHEvent,
)


def test_event_roundtrip_kafka_local():
    broker = KafkaBrokerAdapter(mode="local")
    ev = GHEvent(
        event_id="ev_001",
        event_type=EventType.ISSUES,
        created_at=datetime(2024, 10, 5, 14, 0, tzinfo=timezone.utc),
        repo="facebook/react",
        number=101,
        actor_login="alice",
        title="Crash in useEffect",
        body="Steps to reproduce...",
    )
    offset = broker.publish("gh-events", f"{ev.repo}#{ev.number}", ev)
    assert offset == 0
    consumed = broker.consume_models("gh-events", GHEvent.model_validate_json, group_id="t1")
    assert len(consumed) == 1
    assert consumed[0].event_id == "ev_001"


def test_audit_db_persistence(tmp_path):
    db_url = f"sqlite:///{(tmp_path / 'test_audit.db').as_posix()}"
    db = AuditDatabase(database_url=db_url)
    dec = EscalationDecision(
        event_id="ev_002",
        created_at=datetime(2024, 10, 5, 14, 5, tzinfo=timezone.utc),
        repo="facebook/react",
        number=102,
        policy_name="primal_dual_fair",
        proposed_action=ActionType.CLOSE_SLOP,
        contributor_group=ContributorGroup.FIRST_TIME_ESL,
        p_wrong=0.45,
        severity=50.0,
        group_weight=1.5,
        expected_harm=33.75,
        escalated=True,
        assigned_maintainer="m_priya",
        review_minutes_allocated=6.0,
    )
    db.bulk_log_decisions([dec], replies={"ev_002": "[AI] appeal link"})
    with db.session() as s:
        from src.common.db import AuditLogRecord

        rows = s.query(AuditLogRecord).all()
        assert len(rows) == 1
        assert rows[0].assigned_maintainer == "m_priya"
