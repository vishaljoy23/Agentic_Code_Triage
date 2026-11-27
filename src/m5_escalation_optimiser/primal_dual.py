"""Proposed Online Primal-Dual Threshold Policy with Live Capacity (lambda_k) and Fairness (mu_g) Prices."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from src.common.schemas import (
    AgentProposal,
    ContributorGroup,
    EscalationDecision,
    MaintainerProfile,
)
from src.m3_stream_analytics.bytewax_flow import StreamStateTracker
from src.m5_escalation_optimiser.harm_model import HarmEstimator
from src.m5_escalation_optimiser.queue_model import MaintainerQueueModel


@dataclass
class DualTrajectoryPoint:
    timestamp: datetime
    mean_lambda: float
    mu_by_group: Dict[str, float]
    miss_rate_by_group: Dict[str, float]
    overall_miss_rate: float


class OnlinePrimalDualPolicy:
    """Online Generalized Assignment with Exponential Capacity Dual Prices and Subgradient Fairness Prices.

    Score(i, k) = h_i * e_ik - lambda_k * t_ik + mu_{g(i)}
    """

    def __init__(
        self,
        maintainers: List[MaintainerProfile],
        harm_estimator: HarmEstimator,
        budget_minutes_by_maintainer: Dict[str, float],
        fairness_epsilon: Optional[float] = 0.03,
        max_delay_minutes: float = 180.0,
        lambda_min: float = 1.5,
        lambda_alpha: float = 3.0,
        mu_step_size: float = 45.0,
        policy_name: str = "primal_dual_fair",
        rubber_stamp_rate: Optional[float] = None,
        automation_bias_aware: bool = True,
        enable_fairness: bool = True,
    ) -> None:
        self.maintainers = {m.maintainer_id: m for m in maintainers}
        self.harm_estimator = harm_estimator
        self.total_budget_min = dict(budget_minutes_by_maintainer)
        self.remaining_min = dict(budget_minutes_by_maintainer)
        self.fairness_epsilon = fairness_epsilon
        self.lambda_min = lambda_min
        self.lambda_alpha = lambda_alpha
        self.mu_step_size = mu_step_size
        self.policy_name = policy_name
        self.rubber_stamp_rate = rubber_stamp_rate
        self.automation_bias_aware = automation_bias_aware
        self.enable_fairness = enable_fairness and (fairness_epsilon is not None)

        self.queue_model = MaintainerQueueModel(maintainers, max_delay_minutes=max_delay_minutes)
        self.tracker = StreamStateTracker(maintainers)

        self.lambda_prices: Dict[str, float] = {m.maintainer_id: 0.0 for m in maintainers}
        self.mu_prices: Dict[ContributorGroup, float] = {g: 0.0 for g in ContributorGroup}
        self.trajectory: List[DualTrajectoryPoint] = []

    def _update_lambda(self, maintainer_id: str) -> float:
        total_b = max(1e-6, self.total_budget_min[maintainer_id])
        rem = max(0.0, self.remaining_min[maintainer_id])
        utilization = 1.0 - (rem / total_b)
        lam = self.lambda_min * (math.exp(self.lambda_alpha * utilization) - 1.0)
        self.lambda_prices[maintainer_id] = lam
        self.tracker.maintainers[maintainer_id].remaining_hours = rem / 60.0
        self.tracker.maintainers[maintainer_id].dual_price_lambda = lam
        return lam

    def _update_mu(self, now: datetime) -> Tuple[float, Dict[ContributorGroup, float]]:
        overall_miss, group_states = self.tracker.compute_group_states(now=now)
        if not self.enable_fairness or self.fairness_epsilon is None:
            return overall_miss, {g: gs.miss_rate for g, gs in group_states.items()}

        for g, gs in group_states.items():
            # Wait for minimal window evidence before applying strong fairness pressure
            if gs.window_total_actions < 5:
                continue
            gap = gs.miss_rate - overall_miss - self.fairness_epsilon
            # Also incorporate wrongful auto-close pressure for first-time / ESL groups
            wcr_gap = max(0.0, gs.wrongful_close_rate - self.fairness_epsilon)
            effective_violation = gap + 0.5 * wcr_gap
            new_mu = max(0.0, self.mu_prices[g] + self.mu_step_size * effective_violation)
            # Cap mu to keep numeric stability while remaining strong enough to lift escalations
            self.mu_prices[g] = min(250.0, new_mu)
            self.tracker.fairness_prices[g] = self.mu_prices[g]

        return overall_miss, {g: gs.miss_rate for g, gs in group_states.items()}

    def decide(self, proposal: AgentProposal, record_trajectory: bool = False) -> EscalationDecision:
        self.queue_model.advance_clock(proposal.created_at)
        self.tracker.record_arrival(proposal.created_at)

        h_i, s_i, w_g = self.harm_estimator.expected_harm(proposal)
        hard_rule = self.harm_estimator.is_hard_rule(proposal)
        mu_g = self.mu_prices[proposal.contributor_group] if self.enable_fairness else 0.0

        best_mid: Optional[str] = None
        best_score = -1e18
        best_t_ik = 0.0
        best_lambda = 0.0

        for mid, profile in self.maintainers.items():
            t_ik = self.harm_estimator.review_time_minutes(proposal, profile)
            e_ik = self.harm_estimator.catch_probability(
                proposal,
                profile,
                rubber_stamp_rate=self.rubber_stamp_rate,
                automation_bias_aware=self.automation_bias_aware,
            )
            lam_k = self._update_lambda(mid)

            has_budget = self.remaining_min[mid] >= t_ik
            within_sla = self.queue_model.within_sla(mid, t_ik)

            if not hard_rule and (not has_budget or not within_sla):
                continue

            score = h_i * e_ik - lam_k * t_ik + mu_g
            if hard_rule and not has_budget:
                # Penalize over-budget assignment during hard-rule fallback so least-overloaded is chosen
                score -= 1000.0 * abs(self.remaining_min[mid] - t_ik)

            if score > best_score:
                best_score = score
                best_mid = mid
                best_t_ik = t_ik
                best_lambda = lam_k

        escalate = False
        assigned_mid: Optional[str] = None
        alloc_min = 0.0
        delay_min = 0.0

        if best_mid is not None and (hard_rule or best_score > 0.0):
            escalate = True
            assigned_mid = best_mid
            alloc_min = best_t_ik
            self.remaining_min[assigned_mid] = max(0.0, self.remaining_min[assigned_mid] - alloc_min)
            delay_min = self.queue_model.enqueue(assigned_mid, alloc_min)
            self._update_lambda(assigned_mid)
            self.tracker.maintainers[assigned_mid].queue_length = self.queue_model.queue_counts[assigned_mid]
            self.tracker.maintainers[assigned_mid].expected_delay_minutes = delay_min

        # Update sliding-window fairness state & dual price mu_g
        self.tracker.record_decision_outcome(
            event_time=proposal.created_at,
            group=proposal.contributor_group,
            agent_was_wrong=proposal.ground_truth_is_agent_wrong,
            was_escalated=escalate,
            proposed_action=proposal.proposed_action,
            is_genuine_slop=proposal.ground_truth_is_genuine_slop,
        )
        overall_miss, miss_by_group = self._update_mu(proposal.created_at)

        if record_trajectory:
            mean_lam = sum(self.lambda_prices.values()) / max(1, len(self.lambda_prices))
            self.trajectory.append(
                DualTrajectoryPoint(
                    timestamp=proposal.created_at,
                    mean_lambda=mean_lam,
                    mu_by_group={g.value: self.mu_prices[g] for g in ContributorGroup},
                    miss_rate_by_group={g.value: miss_by_group[g] for g in ContributorGroup},
                    overall_miss_rate=overall_miss,
                )
            )

        reason = (
            f"Hard safety rule escalated to {assigned_mid}"
            if hard_rule
            else (
                f"Escalated to {assigned_mid} (score={best_score:.2f} > 0, lam={best_lambda:.2f}, mu={mu_g:.2f})"
                if escalate
                else f"Auto-executed in sandbox (best_score={best_score:.2f} <= 0, mu={mu_g:.2f})"
            )
        )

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
            escalated=escalate,
            assigned_maintainer=assigned_mid,
            net_benefit_score=float(best_score if best_mid is not None else 0.0),
            lambda_used=float(best_lambda),
            mu_used=float(mu_g),
            review_minutes_allocated=float(alloc_min),
            expected_queue_delay_minutes=float(delay_min),
            rationale=reason,
            ground_truth_is_agent_wrong=proposal.ground_truth_is_agent_wrong,
        )

    def run_stream(
        self, proposals: List[AgentProposal], record_trajectory: bool = False
    ) -> List[EscalationDecision]:
        return [self.decide(p, record_trajectory=record_trajectory) for p in proposals]
