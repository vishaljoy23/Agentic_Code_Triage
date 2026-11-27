"""Unit tests for M4 LangGraph agentic workflow and Isotonic confidence calibration."""

from datetime import datetime, timezone

from src.common.schemas import ContributorGroup, EnrichedEvent, EventType
from src.m4_agentic_triage.calibration import ConfidenceCalibrator, compute_ece
from src.m4_agentic_triage.graph import AgenticTriageWorkflow
import numpy as np


def test_langgraph_workflow_runs_and_discloses_ai():
    wf = AgenticTriageWorkflow(use_live_gemini=False)
    ev = EnrichedEvent(
        event_id="ev_test_1",
        event_type=EventType.PULL_REQUEST,
        created_at=datetime(2024, 10, 10, 12, 0, tzinfo=timezone.utc),
        repo="facebook/react",
        number=555,
        actor_login="newcomer_esl",
        title="Fix bug in useEffect, kindly check",
        body="I am getting error in useEffect. Please help me fix. Sorry for my english.",
        author_association="FIRST_TIME_CONTRIBUTOR",
        changed_files=["src/auth/token_guard.py"],
        diff_size_lines=40,
        ground_truth_label="bug",
        ground_truth_outcome="kept_open",
        is_genuine_slop=False,
        is_esl_proxy=True,
        is_first_time=True,
        contributor_group=ContributorGroup.FIRST_TIME_ESL,
        touches_security_path=True,
    )
    prop = wf.run_event(ev)
    assert prop.event_id == "ev_test_1"
    assert 0.0 <= prop.calibrated_p_wrong <= 1.0
    assert "appeal" in prop.ai_disclosed_reply.lower()
    assert "automated llm triage agent" in prop.ai_disclosed_reply.lower()


def test_isotonic_calibrator_reduces_ece():
    wf = AgenticTriageWorkflow(use_live_gemini=False)
    proposals = []
    for i in range(80):
        ev = EnrichedEvent(
            event_id=f"ev_cal_{i}",
            event_type=EventType.ISSUES,
            created_at=datetime(2024, 10, 1, 10, 0, tzinfo=timezone.utc),
            repo="facebook/react",
            number=100 + i,
            actor_login=f"u_{i}",
            title="Crash error bug" if i % 2 == 0 else "Add new option feature",
            body="Detailed report body with steps." if i % 3 != 0 else "Kindly check sorry for my english please help me fix",
            author_association="FIRST_TIME_CONTRIBUTOR" if i % 2 == 0 else "CONTRIBUTOR",
            ground_truth_label="bug" if i % 2 == 0 else "feature",
            is_genuine_slop=False,
            is_esl_proxy=(i % 3 == 0),
            is_first_time=(i % 2 == 0),
            contributor_group=(
                ContributorGroup.FIRST_TIME_ESL if (i % 2 == 0 and i % 3 == 0) else ContributorGroup.RETURNING_NATIVE
            ),
            touches_security_path=False,
        )
        proposals.append(wf.run_event(ev))

    cal = ConfidenceCalibrator(group_aware=False).fit(proposals)
    recal = cal.recalibrate_proposals(proposals)
    y = np.array([1.0 if p.ground_truth_is_agent_wrong else 0.0 for p in recal])
    raw_p = np.array([1.0 - p.verbalized_confidence for p in recal])
    cal_p = np.array([p.calibrated_p_wrong for p in recal])
    assert compute_ece(y, cal_p) <= compute_ece(y, raw_p) + 0.02
