"""M7: Records audit logs, formats AI disclosures, and simulates contributor appeals/reversals."""

from __future__ import annotations

from datetime import timedelta
import random
from typing import Dict, List, Optional

from src.common.db import AuditDatabase
from src.common.schemas import (
    ActionType,
    AgentProposal,
    EscalationDecision,
    FeedbackEvent,
    ReviewOutcome,
)


def format_ai_disclosed_reply(repo: str, number: int, action: ActionType, rationale: str) -> str:
    """Mandatory transparency disclosure and contestability appeal path for every autonomous action."""
    appeal_url = f"https://sandbox.triage.local/{repo}/issues/{number}/appeal"
    return (
        f"[AI Triage Assistant — Sandbox Mode] Proposed action: `{action.value}`.\n"
        f"Rationale: {rationale}\n"
        f"This message was drafted by an automated LLM triage agent. "
        f"If you believe this decision is incorrect, click here to appeal for human maintainer review: {appeal_url}"
    )


class ContestabilityFeedbackEngine:
    """Generates feedback events from maintainer overrides and contributor appeals of wrongful closes."""

    def __init__(
        self,
        appeal_probability: float = 0.65,
        mean_appeal_delay_hours: float = 6.0,
        seed: int = 42,
    ) -> None:
        self.appeal_probability = appeal_probability
        self.mean_appeal_delay_hours = mean_appeal_delay_hours
        self.rng = random.Random(seed)

    def generate_feedback(
        self,
        decisions: List[EscalationDecision],
        review_outcomes: List[ReviewOutcome],
        proposals_by_id: Dict[str, AgentProposal],
    ) -> List[FeedbackEvent]:
        reviews_by_id = {r.event_id: r for r in review_outcomes}
        feedback_events: List[FeedbackEvent] = []

        for d in decisions:
            p = proposals_by_id[d.event_id]
            if d.escalated and d.event_id in reviews_by_id:
                rev = reviews_by_id[d.event_id]
                if rev.error_caught:
                    feedback_events.append(
                        FeedbackEvent(
                            event_id=d.event_id,
                            feedback_at=rev.reviewed_at,
                            repo=d.repo,
                            number=d.number,
                            contributor_group=d.contributor_group,
                            feedback_type="review_override",
                            agent_was_wrong=True,
                            decision_reversed=True,
                            time_to_reversal_hours=max(0.05, d.expected_queue_delay_minutes / 60.0),
                            notes=f"Maintainer {rev.maintainer_id} caught agent error ({rev.verdict}).",
                        )
                    )
            else:
                # Autonomous execution: if it was a wrongful close, contributor may file an appeal
                is_wrongful_close = (
                    d.proposed_action in {ActionType.CLOSE_SLOP, ActionType.CLOSE_DUPLICATE}
                    and p.ground_truth_is_agent_wrong
                    and not p.ground_truth_is_genuine_slop
                )
                if is_wrongful_close and self.rng.random() < self.appeal_probability:
                    delay_h = max(0.5, self.rng.expovariate(1.0 / self.mean_appeal_delay_hours))
                    # Fast-track appeal reversal by human maintainer (92% success rate)
                    reversed_ok = self.rng.random() < 0.92
                    reversal_h = delay_h + self.rng.uniform(0.5, 2.5) if reversed_ok else None
                    feedback_events.append(
                        FeedbackEvent(
                            event_id=d.event_id,
                            feedback_at=d.created_at + timedelta(hours=delay_h),
                            repo=d.repo,
                            number=d.number,
                            contributor_group=d.contributor_group,
                            feedback_type="contributor_appeal",
                            agent_was_wrong=True,
                            decision_reversed=reversed_ok,
                            time_to_reversal_hours=reversal_h,
                            notes="Contributor contested autonomous close via AI disclosure appeal link.",
                        )
                    )

        return feedback_events

    def persist_all(
        self,
        db: AuditDatabase,
        decisions: List[EscalationDecision],
        review_outcomes: List[ReviewOutcome],
        feedback_events: List[FeedbackEvent],
        proposals_by_id: Dict[str, AgentProposal],
    ) -> None:
        replies = {eid: p.ai_disclosed_reply for eid, p in proposals_by_id.items()}
        db.bulk_log_decisions(decisions, replies=replies)
        db.bulk_log_reviews(review_outcomes)
        db.bulk_log_feedback(feedback_events)
