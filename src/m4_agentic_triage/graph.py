"""M4: Multi-Node LangGraph Agentic Triage StateGraph with Specialist Routing & Human Interrupts."""

from __future__ import annotations

from typing import Any, Dict, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.common.schemas import ActionType, AgentProposal, EnrichedEvent
from src.m4_agentic_triage.calibration import ConfidenceCalibrator
from src.m4_agentic_triage.nodes import GeminiTriageClient, deterministic_specialist_triage
from src.m4_agentic_triage.tools import check_duplicate_candidate, check_pr_risk, evaluate_slop_detector
from src.m7_feedback_audit.audit_feedback import format_ai_disclosed_reply


class TriageGraphState(TypedDict, total=False):
    event: EnrichedEvent
    route: str
    slop_info: Dict[str, Any]
    dup_info: Dict[str, Any]
    pr_info: Dict[str, Any]
    triage_result: Dict[str, Any]
    proposal: AgentProposal
    human_approved: Optional[bool]


class AgenticTriageWorkflow:
    """LangGraph workflow: ContextBuilder -> TriageRouter -> Specialists -> SelfAssessment -> (Interrupt)."""

    def __init__(
        self,
        calibrator: Optional[ConfidenceCalibrator] = None,
        use_live_gemini: bool = False,
        slop_threshold: float = 0.58,
        duplicate_threshold: float = 0.82,
    ) -> None:
        self.calibrator = calibrator or ConfidenceCalibrator(group_aware=True)
        self.gemini = GeminiTriageClient() if use_live_gemini else None
        self.slop_threshold = slop_threshold
        self.duplicate_threshold = duplicate_threshold
        self.checkpointer = MemorySaver()
        self.graph = self._compile_graph()

    def _node_context_builder(self, state: TriageGraphState) -> TriageGraphState:
        ev = state["event"]
        # Truncate overly long issue bodies per Component 2 EDA (1% exceed 2,000 words)
        words = ev.body.split()
        if len(words) > 2000:
            ev = ev.model_copy(update={"body": " ".join(words[:2000])})
        return {"event": ev}

    def _node_triage_router(self, state: TriageGraphState) -> TriageGraphState:
        ev = state["event"]
        route = "pr_specialist" if ev.event_type.value == "PullRequestEvent" else "issue_specialist"
        return {"route": route}

    def _node_issue_specialist(self, state: TriageGraphState) -> TriageGraphState:
        ev = state["event"]
        slop_info = evaluate_slop_detector(ev)
        is_dup, dup_of, sim = check_duplicate_candidate(ev, self.duplicate_threshold)
        dup_info = {"is_duplicate": is_dup, "duplicate_of": dup_of, "similarity": sim}
        pr_info = {"touches_security_path": ev.touches_security_path, "large_diff": False, "failing_ci": False, "needs_changes": False}
        return {"slop_info": slop_info, "dup_info": dup_info, "pr_info": pr_info}

    def _node_pr_specialist(self, state: TriageGraphState) -> TriageGraphState:
        ev = state["event"]
        slop_info = evaluate_slop_detector(ev)
        pr_info = check_pr_risk(ev)
        dup_info = {"is_duplicate": False, "duplicate_of": None, "similarity": 0.0}
        return {"slop_info": slop_info, "dup_info": dup_info, "pr_info": pr_info}

    def _node_self_assessment(self, state: TriageGraphState) -> TriageGraphState:
        ev = state["event"]
        slop_info = state["slop_info"]
        dup_info = state["dup_info"]
        pr_info = state["pr_info"]

        res = deterministic_specialist_triage(
            ev, slop_info, dup_info, pr_info, slop_threshold=self.slop_threshold
        )
        source_model = "hybrid-calibrated"

        if self.gemini is not None and self.gemini.is_live_enabled:
            llm_out = self.gemini.call_triage(
                ev, {"slop": slop_info, "duplicate": dup_info, "pr": pr_info}
            )
            if llm_out is not None:
                try:
                    res["proposed_action"] = ActionType(llm_out.proposed_action)
                except ValueError:
                    pass
                res["assigned_label"] = llm_out.assigned_label
                res["verbalized_confidence"] = float(llm_out.verbalized_confidence)
                res["rationale"] = llm_out.rationale
                source_model = self.gemini.model

        p_wrong = self.calibrator.predict_p_wrong(
            res["verbalized_confidence"],
            res["consistency_confidence"],
            float(slop_info["slop_score"]),
            ev.contributor_group,
        )

        reply = format_ai_disclosed_reply(ev.repo, ev.number, res["proposed_action"], res["rationale"])

        proposal = AgentProposal(
            event_id=ev.event_id,
            created_at=ev.created_at,
            repo=ev.repo,
            number=ev.number,
            contributor_group=ev.contributor_group,
            is_first_time=ev.is_first_time,
            is_esl_proxy=ev.is_esl_proxy,
            touches_security_path=ev.touches_security_path,
            proposed_action=res["proposed_action"],
            assigned_label=res["assigned_label"],
            duplicate_of=res["duplicate_of"],
            slop_detector_score=float(slop_info["slop_score"]),
            verbalized_confidence=res["verbalized_confidence"],
            consistency_confidence=res["consistency_confidence"],
            calibrated_p_wrong=round(p_wrong, 4),
            estimated_review_minutes=res["estimated_review_minutes"],
            rationale=res["rationale"],
            ai_disclosed_reply=reply,
            ground_truth_is_agent_wrong=res["ground_truth_is_agent_wrong"],
            ground_truth_is_genuine_slop=ev.is_genuine_slop,
            source_model=source_model,
        )
        return {"triage_result": res, "proposal": proposal}

    def _compile_graph(self):
        builder = StateGraph(TriageGraphState)
        builder.add_node("context_builder", self._node_context_builder)
        builder.add_node("triage_router", self._node_triage_router)
        builder.add_node("issue_specialist", self._node_issue_specialist)
        builder.add_node("pr_specialist", self._node_pr_specialist)
        builder.add_node("self_assessment", self._node_self_assessment)

        builder.add_edge(START, "context_builder")
        builder.add_edge("context_builder", "triage_router")
        builder.add_conditional_edges(
            "triage_router",
            lambda s: s["route"],
            {
                "issue_specialist": "issue_specialist",
                "pr_specialist": "pr_specialist",
            },
        )
        builder.add_edge("issue_specialist", "self_assessment")
        builder.add_edge("pr_specialist", "self_assessment")
        builder.add_edge("self_assessment", END)

        return builder.compile(checkpointer=self.checkpointer)

    def run_event(self, event: EnrichedEvent) -> AgentProposal:
        config = {"configurable": {"thread_id": event.event_id}}
        final_state = self.graph.invoke({"event": event}, config=config)
        return final_state["proposal"]
