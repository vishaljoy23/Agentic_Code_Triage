"""Unit tests for M5 Operations Research Escalation Optimiser (Primal-Dual, CP-SAT ILP, PuLP LP)."""

from datetime import datetime, timedelta, timezone

from src.common.config import load_maintainers, load_settings
from src.common.schemas import ActionType, AgentProposal, ContributorGroup
from src.m5_escalation_optimiser.harm_model import HarmEstimator
from src.m5_escalation_optimiser.ilp_benchmarks import solve_lp_relaxation_dual_prices, solve_window_ilp_cpsat
from src.m5_escalation_optimiser.primal_dual import OnlinePrimalDualPolicy


def _make_sample_proposals(n: int = 30):
    t0 = datetime(2024, 10, 2, 10, 0, tzinfo=timezone.utc)
    props = []
    for i in range(n):
        is_high = i % 3 == 0
        props.append(
            AgentProposal(
                event_id=f"p_{i}",
                created_at=t0 + timedelta(minutes=15 * i),
                repo="facebook/react",
                number=1000 + i,
                contributor_group=(
                    ContributorGroup.FIRST_TIME_ESL if i % 2 == 0 else ContributorGroup.RETURNING_NATIVE
                ),
                is_first_time=(i % 2 == 0),
                is_esl_proxy=(i % 2 == 0),
                touches_security_path=(i == 0),
                proposed_action=ActionType.CLOSE_SLOP if is_high else ActionType.LABEL_ONLY,
                assigned_label="invalid_slop" if is_high else "bug",
                slop_detector_score=0.75 if is_high else 0.15,
                verbalized_confidence=0.85,
                consistency_confidence=0.60 if is_high else 0.90,
                calibrated_p_wrong=0.55 if is_high else 0.08,
                estimated_review_minutes=5.0,
                rationale="Test proposal",
                ai_disclosed_reply="[AI] appeal",
                ground_truth_is_agent_wrong=is_high,
                ground_truth_is_genuine_slop=False,
            )
        )
    return props


def test_primal_dual_respects_budget_and_hard_rules():
    settings = load_settings()
    maintainers = load_maintainers()
    harm = HarmEstimator(settings)
    props = _make_sample_proposals(30)
    budgets = {m.maintainer_id: 20.0 for m in maintainers}  # 80 min total

    pol = OnlinePrimalDualPolicy(maintainers, harm, budgets, fairness_epsilon=0.03)
    decs = pol.run_stream(props)
    assert len(decs) == 30
    # Event 0 touches security path -> must be escalated by hard rule
    assert decs[0].hard_rule_triggered is True
    assert decs[0].escalated is True
    # Total non-hard allocated minutes per maintainer <= budget
    for mid, b in budgets.items():
        used = sum(d.review_minutes_allocated for d in decs if d.assigned_maintainer == mid and not d.hard_rule_triggered)
        assert used <= b + 1e-6


def test_cpsat_and_pulp_solvers():
    settings = load_settings()
    maintainers = load_maintainers()
    harm = HarmEstimator(settings)
    props = _make_sample_proposals(20)
    budgets = {m.maintainer_id: 15.0 for m in maintainers}

    decs = solve_window_ilp_cpsat(props, maintainers, harm, budgets, policy_name="offline_opt")
    assert len(decs) == 20
    assert any(d.escalated for d in decs)

    duals = solve_lp_relaxation_dual_prices(props, maintainers, harm, budgets)
    assert set(duals.keys()) == {m.maintainer_id for m in maintainers}
    assert all(v >= 0.0 for v in duals.values())
