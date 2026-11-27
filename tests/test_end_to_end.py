"""End-to-end integration test covering M1 -> M2 -> M3 -> M4 -> M5 -> M6 -> M7."""

from datetime import datetime, timedelta, timezone

from src.common.config import load_maintainers, load_settings
from src.common.db import AuditDatabase
from src.common.kafka_utils import KafkaBrokerAdapter
from src.common.schemas import EventType, GHEvent
from src.m1_ingestion.replay_producer import replay_stream
from src.m2_enrichment.context_enricher import ContextEnricher, VectorDuplicateIndex
from src.m4_agentic_triage.graph import AgenticTriageWorkflow
from src.m5_escalation_optimiser.harm_model import HarmEstimator
from src.m5_escalation_optimiser.primal_dual import OnlinePrimalDualPolicy
from src.m6_human_review.reviewer_sim import HumanReviewSimulator
from src.m7_feedback_audit.audit_feedback import ContestabilityFeedbackEngine


def test_full_pipeline_m1_to_m7(tmp_path):
    settings = load_settings()
    maintainers = load_maintainers()
    t0 = datetime(2024, 10, 4, 13, 0, tzinfo=timezone.utc)

    raw_events = [
        GHEvent(
            event_id=f"e2e_{i}",
            event_type=EventType.PULL_REQUEST if i % 4 == 0 else EventType.ISSUES,
            created_at=t0 + timedelta(minutes=10 * i),
            repo="facebook/react",
            number=2000 + i,
            actor_login=f"user_{i}",
            title="Crash in useEffect" if i % 2 == 0 else "Comprehensive enhancement to README",
            body="Kindly check error sorry for my english" if i % 2 == 0 else "In conclusion, seamless integration robust solution.",
            author_association="FIRST_TIME_CONTRIBUTOR" if i % 2 == 0 else "CONTRIBUTOR",
            changed_files=["src/auth/login.py"] if i == 0 else ["README.md"],
            diff_size_lines=5 if i % 2 != 0 else 25,
            ground_truth_label="bug" if i % 2 == 0 else "slop",
            ground_truth_outcome="kept_open" if i % 2 == 0 else "closed_slop",
            is_genuine_slop=(i % 2 != 0),
            is_esl_proxy=(i % 2 == 0),
        )
        for i in range(25)
    ]

    broker = KafkaBrokerAdapter(mode="local")
    replayed = list(replay_stream(raw_events, broker, replay_speed=0.0))
    assert broker.local.topic_length("gh-events") == 25

    dup_idx = VectorDuplicateIndex().fit(replayed)
    enricher = ContextEnricher(duplicate_index=dup_idx, settings=settings)
    enriched = enricher.process_batch(replayed, broker=broker)
    assert broker.local.topic_length("enriched-events") == 25

    wf = AgenticTriageWorkflow(use_live_gemini=False)
    proposals = [wf.run_event(ev) for ev in enriched]
    props_by_id = {p.event_id: p for p in proposals}

    harm = HarmEstimator(settings)
    budgets = {m.maintainer_id: 25.0 for m in maintainers}
    pol = OnlinePrimalDualPolicy(maintainers, harm, budgets, fairness_epsilon=0.03)
    decisions = pol.run_stream(proposals)

    sim = HumanReviewSimulator(maintainers, harm, seed=42)
    reviews = sim.simulate_batch(decisions, props_by_id)

    fb_engine = ContestabilityFeedbackEngine(seed=42)
    feedback = fb_engine.generate_feedback(decisions, reviews, props_by_id)

    db = AuditDatabase(database_url=f"sqlite:///{(tmp_path / 'e2e.db').as_posix()}")
    fb_engine.persist_all(db, decisions, reviews, feedback, props_by_id)

    with db.session() as s:
        from src.common.db import AuditLogRecord

        assert s.query(AuditLogRecord).count() == 25
