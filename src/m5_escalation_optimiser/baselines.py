"""Baseline Escalation Policies: Random, Fixed Confidence Threshold, and Greedy-by-Harm."""

from __future__ import annotations

import random
from typing import Dict, List, Optional

from src.common.schemas import AgentProposal, EscalationDecision, MaintainerProfile
from src.m5_escalation_optimiser.harm_model import HarmEstimator
from src.m5_escalation_optimiser.queue_model import MaintainerQueueModel


class BaseEscalationBaseline:
    """Shared budget and queue bookkeeping for baseline policies."""

    def __init__(
        self,
        maintainers: List[MaintainerProfile],
        harm_estimator: HarmEstimator,
        budget_minutes_by_maintainer: Dict[str, float],
        policy_name: str,
        max_delay_minutes: float = 180.0,
        seed: int = 42,
    ) -> None:
        self.maintainers = {m.maintainer_id: m for m in maintainers}
        self.harm_estimator = harm_estimator
        self.remaining_min = dict(budget_minutes_by_maintainer)
        self.policy_name = policy_name
        self.queue_model = MaintainerQueueModel(maintainers, max_delay_minutes=max_delay_minutes)
        self.rng = random.Random(seed)

    def _pick_maintainer(self, proposal: AgentProposal, respect_sla: bool = True) -> Optional[str]:
        candidates = []
        for mid, profile in self.maintainers.items():
            t_ik = self.harm_estimator.review_time_minutes(proposal, profile)
            if self.remaining_min[mid] < t_ik:
                continue
            if respect_sla and not self.queue_model.within_sla(mid, t_ik):
                continue
            e_ik = self.harm_estimator.catch_probability(proposal, profile)
            candidates.append((e_ik / t_ik, mid, t_ik))
        if not candidates:
            return None
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]

    def _build_decision(
        self,
        proposal: AgentProposal,
        escalate: bool,
        mid: Optional[str],
        hard_rule: bool = False,
        reason: str = "",
    ) -> EscalationDecision:
        h_i, s_i, w_g = self.harm_estimator.expected_harm(proposal)
        alloc_min = 0.0
        delay_min = 0.0
        if escalate and mid is not None:
            alloc_min = self.harm_estimator.review_time_minutes(proposal, self.maintainers[mid])
            self.remaining_min[mid] = max(0.0, self.remaining_min[mid] - alloc_min)
            delay_min = self.queue_model.enqueue(mid, alloc_min)

        return EscalationDecision(
            event_id=proposal.event_id,
            created_at=proposal.created_at,
            repo=proposal.repo,
            number=proposal.number,
            policy_name=self.policy_name,
            proposed_action=proposal.proposed_action,
            contributor_group=proposal.contributor_group,
            p_wrong=proposal.calibrated_p_wrong,
            severity=s_i,
            group_weight=w_g,
            expected_harm=h_i,
            hard_rule_triggered=hard_rule,
            escalated=escalate and (mid is not None),
            assigned_maintainer=mid if escalate else None,
            review_minutes_allocated=alloc_min,
            expected_queue_delay_minutes=delay_min,
            rationale=reason,
            ground_truth_is_agent_wrong=proposal.ground_truth_is_agent_wrong,
        )


class RandomEscalationPolicy(BaseEscalationBaseline):
    """Escalates events uniformly at random at rate p_esc until budget is exhausted."""

    def __init__(
        self,
        maintainers: List[MaintainerProfile],
        harm_estimator: HarmEstimator,
        budget_minutes_by_maintainer: Dict[str, float],
        escalation_prob: float = 0.25,
        seed: int = 42,
    ) -> None:
        super().__init__(maintainers, harm_estimator, budget_minutes_by_maintainer, "random", seed=seed)
        self.escalation_prob = escalation_prob

    def run_stream(self, proposals: List[AgentProposal]) -> List[EscalationDecision]:
        decisions: List[EscalationDecision] = []
        for p in proposals:
            self.queue_model.advance_clock(p.created_at)
            hard = self.harm_estimator.is_hard_rule(p)
            want = hard or (self.rng.random() < self.escalation_prob)
            mid = self._pick_maintainer(p, respect_sla=not hard) if want else None
            decisions.append(self._build_decision(p, want and mid is not None, mid, hard, "Random policy"))
        return decisions


class FixedThresholdPolicy(BaseEscalationBaseline):
    """Standard HITL baseline: escalates whenever raw verbalized confidence < threshold tau."""

    def __init__(
        self,
        maintainers: List[MaintainerProfile],
        harm_estimator: HarmEstimator,
        budget_minutes_by_maintainer: Dict[str, float],
        confidence_threshold: float = 0.80,
        seed: int = 42,
    ) -> None:
        super().__init__(maintainers, harm_estimator, budget_minutes_by_maintainer, "fixed_threshold", seed=seed)
        self.confidence_threshold = confidence_threshold

    def run_stream(self, proposals: List[AgentProposal]) -> List[EscalationDecision]:
        decisions: List[EscalationDecision] = []
        for p in proposals:
            self.queue_model.advance_clock(p.created_at)
            hard = self.harm_estimator.is_hard_rule(p)
            # Naive HITL uses raw verbalized confidence without severity, capacity, or group awareness
            want = hard or (p.verbalized_confidence < self.confidence_threshold)
            mid = self._pick_maintainer(p, respect_sla=not hard) if want else None
            decisions.append(
                self._build_decision(
                    p,
                    want and mid is not None,
                    mid,
                    hard,
                    f"Fixed confidence threshold (conf={p.verbalized_confidence:.2f} < {self.confidence_threshold:.2f})",
                )
            )
        return decisions


class GreedyHarmPolicy(BaseEscalationBaseline):
    """Myopic harm-threshold policy: escalates whenever h_i >= min_harm without dual capacity pricing."""

    def __init__(
        self,
        maintainers: List[MaintainerProfile],
        harm_estimator: HarmEstimator,
        budget_minutes_by_maintainer: Dict[str, float],
        min_harm_threshold: float = 3.0,
        seed: int = 42,
    ) -> None:
        super().__init__(maintainers, harm_estimator, budget_minutes_by_maintainer, "greedy_harm", seed=seed)
        self.min_harm_threshold = min_harm_threshold

    def run_stream(self, proposals: List[AgentProposal]) -> List[EscalationDecision]:
        decisions: List[EscalationDecision] = []
        for p in proposals:
            self.queue_model.advance_clock(p.created_at)
            hard = self.harm_estimator.is_hard_rule(p)
            h_i, _, _ = self.harm_estimator.expected_harm(p)
            want = hard or (h_i >= self.min_harm_threshold)
            mid = self._pick_maintainer(p, respect_sla=not hard) if want else None
            decisions.append(
                self._build_decision(
                    p,
                    want and mid is not None,
                    mid,
                    hard,
                    f"Greedy-by-harm (h_i={h_i:.2f} >= {self.min_harm_threshold:.2f})",
                )
            )
        return decisions
