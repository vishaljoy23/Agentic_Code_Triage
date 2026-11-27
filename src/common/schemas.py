"""Canonical Pydantic v2 schemas for all Kafka topics, stream state, and audit records."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class EventType(str, Enum):
    ISSUES = "IssuesEvent"
    PULL_REQUEST = "PullRequestEvent"
    ISSUE_COMMENT = "IssueCommentEvent"
    PR_REVIEW = "PullRequestReviewEvent"


class ContributorGroup(str, Enum):
    FIRST_TIME_NATIVE = "first_time_native"
    FIRST_TIME_ESL = "first_time_esl"
    RETURNING_NATIVE = "returning_native"
    RETURNING_ESL = "returning_esl"


class ActionType(str, Enum):
    MERGE_PR = "merge_pr"                  # Severity s_i = 100.0 (Hard rule: always escalate)
    CLOSE_SLOP = "close_slop"              # Severity s_i = 50.0
    CLOSE_DUPLICATE = "close_duplicate"    # Severity s_i = 35.0
    REQUEST_CHANGES = "request_changes"    # Severity s_i = 20.0
    LABEL_ONLY = "label_only"              # Severity s_i = 5.0
    REPLY_ONLY = "reply_only"              # Severity s_i = 3.0


class GHEvent(BaseModel):
    event_id: str
    event_type: EventType
    created_at: datetime
    repo: str
    number: int
    actor_login: str
    action: str = "opened"
    title: str
    body: str
    labels: List[str] = Field(default_factory=list)
    author_association: str = "NONE"
    changed_files: List[str] = Field(default_factory=list)
    diff_size_lines: int = 0
    ground_truth_label: Optional[str] = None      # bug, feature, question, slop, duplicate
    ground_truth_outcome: Optional[str] = None    # kept_open, closed_duplicate, closed_slop, merged
    is_genuine_slop: bool = False
    is_esl_proxy: bool = False                    # Used strictly for fairness auditing / RQ2 evaluation


class EnrichedEvent(GHEvent):
    is_first_time: bool
    contributor_group: ContributorGroup
    touches_security_path: bool = False
    ci_status: str = "passing"
    author_prior_commits: int = 0
    similar_issues: List[Dict[str, Any]] = Field(default_factory=list)


class AgentProposal(BaseModel):
    event_id: str
    created_at: datetime
    repo: str
    number: int
    contributor_group: ContributorGroup
    is_first_time: bool
    is_esl_proxy: bool
    touches_security_path: bool
    proposed_action: ActionType
    assigned_label: str
    duplicate_of: Optional[int] = None
    slop_detector_score: float = Field(ge=0.0, le=1.0, default=0.0)
    verbalized_confidence: float = Field(ge=0.0, le=1.0)
    consistency_confidence: float = Field(ge=0.0, le=1.0)
    calibrated_p_wrong: float = Field(ge=0.0, le=1.0)
    estimated_review_minutes: float = Field(gt=0.0)
    rationale: str
    ai_disclosed_reply: str
    ground_truth_is_agent_wrong: bool
    ground_truth_is_genuine_slop: bool = False
    source_model: str = "hybrid-calibrated"


class MaintainerProfile(BaseModel):
    maintainer_id: str
    name: str
    weekly_budget_hours: float
    service_rate_per_hour: float
    expertise_tags: List[str] = Field(default_factory=list)
    catch_probability_base: float = Field(ge=0.0, le=1.0, default=0.90)
    rubber_stamp_susceptibility: float = Field(ge=0.0, le=1.0, default=0.10)


class MaintainerLiveState(BaseModel):
    maintainer_id: str
    weekly_budget_hours: float
    remaining_hours: float
    dual_price_lambda: float = 0.0
    queue_length: int = 0
    expected_delay_minutes: float = 0.0
    expertise_tags: List[str] = Field(default_factory=list)
    catch_probability_base: float = 0.90


class GroupFairnessState(BaseModel):
    group: ContributorGroup
    window_total_actions: int = 0
    window_wrong_total: int = 0
    window_wrong_unreviewed: int = 0
    window_genuine_submissions: int = 0
    window_wrongful_auto_closes: int = 0
    miss_rate: float = 0.0
    wrongful_close_rate: float = 0.0
    fairness_price_mu: float = 0.0


class StreamStateSnapshot(BaseModel):
    timestamp: datetime
    repo: str = "ALL"
    overall_miss_rate: float = 0.0
    burst_detected: bool = False
    burst_z_score: float = 0.0
    drift_detected: bool = False
    drift_statistic: float = 0.0
    maintainers: Dict[str, MaintainerLiveState] = Field(default_factory=dict)
    groups: Dict[ContributorGroup, GroupFairnessState] = Field(default_factory=dict)


class EscalationDecision(BaseModel):
    event_id: str
    created_at: datetime
    repo: str
    number: int
    policy_name: str
    proposed_action: ActionType
    contributor_group: ContributorGroup
    p_wrong: float
    severity: float
    group_weight: float
    expected_harm: float
    hard_rule_triggered: bool = False
    escalated: bool
    assigned_maintainer: Optional[str] = None
    net_benefit_score: float = 0.0
    lambda_used: float = 0.0
    mu_used: float = 0.0
    review_minutes_allocated: float = 0.0
    expected_queue_delay_minutes: float = 0.0
    rationale: str = ""
    ground_truth_is_agent_wrong: bool = False


class ReviewOutcome(BaseModel):
    event_id: str
    reviewed_at: datetime
    repo: str
    number: int
    maintainer_id: str
    policy_name: str
    verdict: str                           # approved, edited, rejected
    error_caught: bool
    rubber_stamped: bool = False
    actual_review_minutes: float


class FeedbackEvent(BaseModel):
    event_id: str
    feedback_at: datetime
    repo: str
    number: int
    contributor_group: ContributorGroup
    feedback_type: str                     # review_override, contributor_appeal, issue_reopen
    agent_was_wrong: bool
    decision_reversed: bool = False
    time_to_reversal_hours: Optional[float] = None
    notes: str = ""
