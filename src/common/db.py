"""SQLAlchemy persistence layer for audit logs, review outcomes, appeals, and live metrics."""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from src.common.config import DATA_DIR, get_database_url
from src.common.schemas import EscalationDecision, FeedbackEvent, ReviewOutcome


class Base(DeclarativeBase):
    pass


class AuditLogRecord(Base):
    __tablename__ = "audit_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(String(128), index=True, nullable=False)
    created_at = Column(DateTime, index=True, nullable=False)
    repo = Column(String(128), index=True, nullable=False)
    number = Column(Integer, nullable=False)
    policy_name = Column(String(64), index=True, nullable=False)
    proposed_action = Column(String(64), nullable=False)
    contributor_group = Column(String(64), index=True, nullable=False)
    p_wrong = Column(Float, nullable=False)
    severity = Column(Float, nullable=False)
    group_weight = Column(Float, nullable=False)
    expected_harm = Column(Float, nullable=False)
    hard_rule_triggered = Column(Boolean, default=False)
    escalated = Column(Boolean, index=True, nullable=False)
    assigned_maintainer = Column(String(64), nullable=True)
    net_benefit_score = Column(Float, default=0.0)
    lambda_used = Column(Float, default=0.0)
    mu_used = Column(Float, default=0.0)
    review_minutes_allocated = Column(Float, default=0.0)
    expected_queue_delay_minutes = Column(Float, default=0.0)
    ground_truth_is_agent_wrong = Column(Boolean, default=False)
    rationale = Column(Text, default="")
    ai_disclosed_reply = Column(Text, default="")


class ReviewOutcomeRecord(Base):
    __tablename__ = "review_outcomes"

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(String(128), index=True, nullable=False)
    reviewed_at = Column(DateTime, nullable=False)
    repo = Column(String(128), nullable=False)
    number = Column(Integer, nullable=False)
    maintainer_id = Column(String(64), index=True, nullable=False)
    policy_name = Column(String(64), index=True, nullable=False)
    verdict = Column(String(32), nullable=False)
    error_caught = Column(Boolean, nullable=False)
    rubber_stamped = Column(Boolean, default=False)
    actual_review_minutes = Column(Float, nullable=False)


class AppealFeedbackRecord(Base):
    __tablename__ = "appeals_feedback"

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(String(128), index=True, nullable=False)
    feedback_at = Column(DateTime, nullable=False)
    repo = Column(String(128), nullable=False)
    number = Column(Integer, nullable=False)
    contributor_group = Column(String(64), index=True, nullable=False)
    feedback_type = Column(String(64), nullable=False)
    agent_was_wrong = Column(Boolean, nullable=False)
    decision_reversed = Column(Boolean, default=False)
    time_to_reversal_hours = Column(Float, nullable=True)
    notes = Column(Text, default="")


class AuditDatabase:
    """Lightweight database manager supporting PostgreSQL and SQLite."""

    def __init__(self, database_url: Optional[str] = None) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.url = database_url or get_database_url()
        self.engine = create_engine(self.url, future=True)
        Base.metadata.create_all(self.engine)
        self._session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)

    def session(self) -> Session:
        return self._session_factory()

    def clear_policy_records(self, policy_name: str) -> None:
        with self.session() as s:
            s.query(AuditLogRecord).filter(AuditLogRecord.policy_name == policy_name).delete()
            s.query(ReviewOutcomeRecord).filter(ReviewOutcomeRecord.policy_name == policy_name).delete()
            s.commit()

    def bulk_log_decisions(
        self, decisions: List[EscalationDecision], replies: Optional[dict[str, str]] = None
    ) -> None:
        replies = replies or {}
        records = [
            AuditLogRecord(
                event_id=d.event_id,
                created_at=d.created_at,
                repo=d.repo,
                number=d.number,
                policy_name=d.policy_name,
                proposed_action=d.proposed_action.value,
                contributor_group=d.contributor_group.value,
                p_wrong=d.p_wrong,
                severity=d.severity,
                group_weight=d.group_weight,
                expected_harm=d.expected_harm,
                hard_rule_triggered=d.hard_rule_triggered,
                escalated=d.escalated,
                assigned_maintainer=d.assigned_maintainer,
                net_benefit_score=d.net_benefit_score,
                lambda_used=d.lambda_used,
                mu_used=d.mu_used,
                review_minutes_allocated=d.review_minutes_allocated,
                expected_queue_delay_minutes=d.expected_queue_delay_minutes,
                ground_truth_is_agent_wrong=d.ground_truth_is_agent_wrong,
                rationale=d.rationale,
                ai_disclosed_reply=replies.get(d.event_id, ""),
            )
            for d in decisions
        ]
        with self.session() as s:
            s.bulk_save_objects(records)
            s.commit()

    def bulk_log_reviews(self, outcomes: List[ReviewOutcome]) -> None:
        records = [
            ReviewOutcomeRecord(
                event_id=o.event_id,
                reviewed_at=o.reviewed_at,
                repo=o.repo,
                number=o.number,
                maintainer_id=o.maintainer_id,
                policy_name=o.policy_name,
                verdict=o.verdict,
                error_caught=o.error_caught,
                rubber_stamped=o.rubber_stamped,
                actual_review_minutes=o.actual_review_minutes,
            )
            for o in outcomes
        ]
        with self.session() as s:
            s.bulk_save_objects(records)
            s.commit()

    def bulk_log_feedback(self, events: List[FeedbackEvent]) -> None:
        records = [
            AppealFeedbackRecord(
                event_id=e.event_id,
                feedback_at=e.feedback_at,
                repo=e.repo,
                number=e.number,
                contributor_group=e.contributor_group.value,
                feedback_type=e.feedback_type,
                agent_was_wrong=e.agent_was_wrong,
                decision_reversed=e.decision_reversed,
                time_to_reversal_hours=e.time_to_reversal_hours,
                notes=e.notes,
            )
            for e in events
        ]
        with self.session() as s:
            s.bulk_save_objects(records)
            s.commit()
