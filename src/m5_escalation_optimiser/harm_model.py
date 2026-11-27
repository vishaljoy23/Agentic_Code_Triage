"""Expected harm estimator h_i = p_i * s_i * w_g(i), hard safety rules, and catch probability e_ik."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from src.common.config import load_settings
from src.common.schemas import ActionType, AgentProposal, MaintainerProfile


class HarmEstimator:
    """Computes action severity s_i, group weight w_g, expected harm h_i, and catch rate e_ik."""

    def __init__(self, settings: Optional[Dict[str, Any]] = None) -> None:
        self.settings = settings or load_settings()
        hm = self.settings["harm_model"]
        self.severities: Dict[str, float] = hm["severities"]
        self.security_multiplier: float = float(hm["security_path_multiplier"])
        self.group_weights: Dict[str, float] = hm["group_weights"]
        opt = self.settings["optimiser"]
        self.enforce_hard_rules: bool = bool(opt.get("enforce_hard_rules", True))
        self.hard_rule_first_timer_close: bool = bool(opt.get("hard_rule_first_timer_close", False))

    def severity(self, proposal: AgentProposal) -> float:
        base = float(self.severities.get(proposal.proposed_action.value, 5.0))
        if proposal.touches_security_path:
            base *= self.security_multiplier
        return base

    def group_weight(self, proposal: AgentProposal) -> float:
        return float(self.group_weights.get(proposal.contributor_group.value, 1.0))

    def expected_harm(self, proposal: AgentProposal) -> Tuple[float, float, float]:
        """Returns (h_i, s_i, w_g)."""
        s_i = self.severity(proposal)
        w_g = self.group_weight(proposal)
        h_i = proposal.calibrated_p_wrong * s_i * w_g
        return h_i, s_i, w_g

    def is_hard_rule(self, proposal: AgentProposal) -> bool:
        if not self.enforce_hard_rules:
            return False
        if proposal.proposed_action == ActionType.MERGE_PR:
            return True
        if proposal.touches_security_path:
            return True
        if (
            self.hard_rule_first_timer_close
            and proposal.is_first_time
            and proposal.proposed_action in {ActionType.CLOSE_SLOP, ActionType.CLOSE_DUPLICATE}
        ):
            return True
        return False

    def catch_probability(
        self,
        proposal: AgentProposal,
        maintainer: MaintainerProfile,
        rubber_stamp_rate: Optional[float] = None,
        automation_bias_aware: bool = True,
    ) -> float:
        """Compute e_ik: probability maintainer k catches an error on action i.

        Combines repository/action expertise overlap with automation bias (1 - r_rubber).
        """
        tags = {t.lower() for t in maintainer.expertise_tags}
        repo_short = proposal.repo.split("/")[-1].lower()
        matches = 0
        if repo_short in tags:
            matches += 1
        if proposal.assigned_label.lower() in tags:
            matches += 1
        if proposal.proposed_action.value.lower() in tags:
            matches += 1
        if proposal.touches_security_path and "security" in tags:
            matches += 2

        expertise_bonus = min(0.06, 0.025 * matches)
        base_e = min(0.99, maintainer.catch_probability_base + expertise_bonus)

        r_rubber = (
            maintainer.rubber_stamp_susceptibility
            if rubber_stamp_rate is None
            else rubber_stamp_rate
        )
        if automation_bias_aware:
            return max(0.05, base_e * (1.0 - r_rubber))
        return base_e

    def review_time_minutes(self, proposal: AgentProposal, maintainer: MaintainerProfile) -> float:
        """Estimate t_ik: review duration in minutes adjusted by maintainer expertise."""
        tags = {t.lower() for t in maintainer.expertise_tags}
        repo_short = proposal.repo.split("/")[-1].lower()
        speed_factor = 0.85 if (repo_short in tags or proposal.assigned_label.lower() in tags) else 1.05
        return max(1.0, proposal.estimated_review_minutes * speed_factor)
