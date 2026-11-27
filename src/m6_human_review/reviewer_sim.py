"""M6: Simulates maintainer reviews with expertise-dependent catch probability and rubber-stamping bias."""

from __future__ import annotations

from datetime import timedelta
import random
from typing import Dict, List, Optional

from src.common.schemas import AgentProposal, EscalationDecision, MaintainerProfile, ReviewOutcome
from src.m5_escalation_optimiser.harm_model import HarmEstimator


class HumanReviewSimulator:
    """Simulates imperfect human reviewers subject to automation bias (Buçinca et al., 2021)."""

    def __init__(
        self,
        maintainers: List[MaintainerProfile],
        harm_estimator: HarmEstimator,
        rubber_stamp_override: Optional[float] = None,
        seed: int = 42,
    ) -> None:
        self.maintainers = {m.maintainer_id: m for m in maintainers}
        self.harm_estimator = harm_estimator
        self.rubber_stamp_override = rubber_stamp_override
        self.rng = random.Random(seed)

    def simulate_review(
        self, decision: EscalationDecision, proposal: AgentProposal
    ) -> Optional[ReviewOutcome]:
        if not decision.escalated or decision.assigned_maintainer is None:
            return None

        prof = self.maintainers[decision.assigned_maintainer]
        r_rubber = (
            self.rubber_stamp_override
            if self.rubber_stamp_override is not None
            else prof.rubber_stamp_susceptibility
        )
        base_catch = self.harm_estimator.catch_probability(
            proposal, prof, rubber_stamp_rate=0.0, automation_bias_aware=False
        )

        rubber_stamped = self.rng.random() < r_rubber
        error_caught = False
        verdict = "approved"

        if proposal.ground_truth_is_agent_wrong:
            if not rubber_stamped and self.rng.random() < base_catch:
                error_caught = True
                verdict = "rejected" if decision.proposed_action.value.startswith("close") else "edited"
            else:
                # Reviewer missed the error (either rubber-stamped or overlooked)
                error_caught = False
                verdict = "approved"
        else:
            verdict = "approved"

        reviewed_at = decision.created_at + timedelta(
            minutes=max(1.0, decision.expected_queue_delay_minutes)
        )

        return ReviewOutcome(
            event_id=decision.event_id,
            reviewed_at=reviewed_at,
            repo=decision.repo,
            number=decision.number,
            maintainer_id=prof.maintainer_id,
            policy_name=decision.policy_name,
            verdict=verdict,
            error_caught=error_caught,
            rubber_stamped=rubber_stamped and proposal.ground_truth_is_agent_wrong,
            actual_review_minutes=decision.review_minutes_allocated,
        )

    def simulate_batch(
        self, decisions: List[EscalationDecision], proposals_by_id: Dict[str, AgentProposal]
    ) -> List[ReviewOutcome]:
        outcomes: List[ReviewOutcome] = []
        for d in decisions:
            res = self.simulate_review(d, proposals_by_id[d.event_id])
            if res is not None:
                outcomes.append(res)
        return outcomes
