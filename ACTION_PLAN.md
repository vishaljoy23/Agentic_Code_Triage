# AI Agent Execution Plan: Optimal and Fair Human Oversight of an LLM Agent for Real-Time Open-Source Issue and PR Triage

> **Project Title:** Optimal and Fair Human Oversight of an LLM Agent for Real-Time Open-Source Issue and PR Triage  
> **Paper Title:** *Optimal and Fair Human Oversight of LLM Agents: Streaming Escalation for Open-Source Issue and PR Triage*  
> **Target Venue:** AAAI/ACM Conference on AI, Ethics, and Society (AIES)  
> **Courses Integrated:** Operations Research (OR) · Stream Processing and Analytics (SPA - AI372IA) · Ethical AI (EAI)  
> **Purpose of this Document:** This is an autonomous-agent-ready engineering and research blueprint. Every module, data contract, mathematical equation, experiment, and acceptance test is explicitly specified so AI coding and research agents can build, verify, evaluate, and write the paper end-to-end.

---

## 1. System Overview & Core Research Questions

### 1.1 Architectural Vision
Open-source repositories receive high-velocity streams of issues and pull requests (PRs). Autonomous LLM triage agents can label, deduplicate, detect low-quality "AI slop", review diffs, and close submissions, but mistakes carry asymmetric harm (e.g., wrongfully closing a newcomer's valid contribution vs. mislabeling a minor bug vs. approving a risky PR).

Instead of escalating via a naive fixed confidence threshold, this system treats **human oversight as a scarce online resource allocation problem** over a live event stream:
1. **Event Stream & Ingestion (M1–M2):** Replays historical GitHub events (GH Archive, Oct 2024 slice covering Hacktoberfest) enriched with repository context and NLBSE'24 ground truth into **Redpanda (Kafka API)**.
2. **Stream Analytics (M3 - Bytewax):** Computes real-time event-time sliding and tumbling window statistics: per-group wrongful-close and miss rates $M_g(t)$, maintainer remaining capacity $C_k(t)$, M/M/1 queue waiting time $W_k(t)$, submission bursts (EWMA / rolling z-score), and agent accuracy drift (ADWIN / Page-Hinkley).
3. **Agentic Triage (M4 - LangGraph):** A multi-node tool-using agent (`ContextBuilder` $\rightarrow$ `TriageRouter` $\rightarrow$ `DuplicateFinder` / `SlopChecker` / `PRReviewer` / `Responder` $\rightarrow$ `SelfAssessment`) that proposes an action, generates an AI-disclosed rationale, and outputs a calibrated error probability $p_i = P(\text{wrong})$ via isotonic regression over verbalized + sampling-consistency confidence.
4. **Escalation Optimiser (M5 - OR-Tools / PuLP / Online Primal-Dual):** Computes expected unreviewed harm $h_i = p_i \cdot s_i \cdot w_{g(i)}$ and solves an online generalized assignment decision using live dual capacity prices $\lambda_k$ and group fairness prices $\mu_g$ under maintainer hour budgets, SLA queue delay limits, and bounded miss-rate disparity $|M_g - M| \le \varepsilon$.
5. **Human Review, Contestability & Dashboard (M6–M8):** Supports live `LangGraph` human interrupts and an automated historical ground-truth + imperfect reviewer (automation-bias) simulator, logs all actions in PostgreSQL with an appeal loop that feeds back into stream state, and visualizes live metrics in **Streamlit**.

### 1.2 Research Questions (Must be answered by experiments & paper)
* **RQ1 (Efficiency & Harm Reduction):** Does a capacity-aware, harm-weighted online primal-dual escalation policy leave less expected and realized harm unreviewed than a fixed confidence threshold or greedy policy at equal reviewer effort?
* **RQ2 (Disparate Impact & Fairness Enforcement):** Do threshold-based policies and AI-slop detectors produce unequal wrongful-close and miss rates for first-time and non-native English (ESL) contributors, and can an online dual fairness price $\mu_g$ close the gap within tolerance $\varepsilon$?
* **RQ3 (Price of Fairness):** What is the "price of fairness"—the extra unreviewed harm or additional reviewer hours required as the fairness bound $\varepsilon$ is tightened from $\infty$ down to $0.01$?

---

## 2. Target Repository Structure

AI agents MUST scaffold and adhere to the following repository layout:

```text
EL 7 SPA_EAI_OR/
├── ACTION_PLAN.md                   # This master blueprint
├── README.md                        # Setup, reproduction, and demo guide
├── pyproject.toml                   # Python 3.11+ dependencies & pytest config
├── docker-compose.yml               # Redpanda, Redpanda Console, PostgreSQL, services
├── .env.example                     # Environment variables template
├── config/
│   ├── settings.yaml                # Global hyperparams (windows, budgets, severities, SLA)
│   └── maintainers.yaml             # Maintainer profiles (capacities, skills, service rates)
├── data/
│   ├── raw/                         # Downloaded NLBSE'24 CSVs & GH Archive Oct 2024 slice
│   ├── processed/                   # Sorted event Parquet, enriched cache, ESL benchmark
│   ├── faiss_index/                 # Persisted FAISS vector index per repository
│   └── cached_proposals/            # Cached M4 agent trajectories for deterministic replay
├── scripts/
│   ├── 01_download_datasets.py      # Fetch NLBSE'24 + GH Archive Oct 2024 (or synthetic fallback + real slice)
│   ├── 02_build_context_cache.py    # Enrich issues/PRs, build ESL/native stylistic dataset, build FAISS
│   ├── 03_run_eda.py                # Generate Component 2 EDA figures & statistics
│   ├── 04_precompute_agent_cache.py # Run M4 LangGraph agent on dataset & cache proposals
│   ├── 05_run_experiments.py        # Execute all 6 evaluation experiments for RQ1-RQ3
│   └── 06_generate_paper_assets.py  # Output publication-ready PDF/PNG plots & LaTeX tables
├── src/
│   ├── __init__.py
│   ├── common/
│   │   ├── schemas.py               # Canonical Pydantic models for all Kafka topics & DB
│   │   ├── config.py                # Typed configuration loader
│   │   ├── kafka_utils.py           # Redpanda producer/consumer wrappers & topic init
│   │   └── db.py                    # SQLAlchemy / psycopg2 PostgreSQL models & queries
│   ├── m1_ingestion/
│   │   └── replay_producer.py       # Event-time ordered replay into `gh-events` (1x, 10x, 100x, max)
│   ├── m2_enrichment/
│   │   └── context_enricher.py      # Enriches raw events -> `enriched-events`
│   ├── m3_stream_analytics/
│   │   ├── bytewax_flow.py          # Bytewax dataflow: sliding/tumbling windows, state output
│   │   └── detectors.py             # EWMA/z-score burst detector & ADWIN/Page-Hinkley drift detector
│   ├── m4_agentic_triage/
│   │   ├── graph.py                 # LangGraph state machine & interrupt configuration
│   │   ├── nodes.py                 # ContextBuilder, TriageAgent, DuplicateFinder, SlopChecker, PRReviewer, Responder, SelfAssessment
│   │   ├── tools.py                 # FAISS duplicate tool, diff/API validator, heuristic+perplexity slop detector
│   │   └── calibration.py           # Verbalized + consistency confidence & IsotonicRegression calibrator
│   ├── m5_escalation_optimiser/
│   │   ├── harm_model.py            # Expected harm h_i = p_i * s_i * w_g(i) & hard safety rules
│   │   ├── primal_dual.py           # Proposed online primal-dual assignment & queue SLA policy
│   │   ├── ilp_benchmarks.py        # OR-Tools CP-SAT rolling-horizon ILP & offline hindsight optimum
│   │   ├── baselines.py             # Random, Fixed Confidence Threshold, Greedy-by-Harm policies
│   │   └── queue_model.py           # M/M/1 & virtual waiting time estimator per maintainer
│   ├── m6_human_review/
│   │   └── reviewer_sim.py          # Ground-truth oracle + imperfect reviewer (automation bias) + manual UI bridge
│   ├── m7_feedback_audit/
│   │   └── audit_feedback.py        # PostgreSQL audit logger, AI disclosure formatter, appeal simulator
│   └── m8_dashboard/
│       └── app.py                   # Streamlit multi-tab real-time monitoring & interactive review app
├── tests/
│   ├── test_schemas.py
│   ├── test_stream_windows.py
│   ├── test_agent_graph.py
│   ├── test_optimiser.py
│   └── test_end_to_end.py
└── paper/
    ├── main.tex                     # AIES (ACM sigconf) LaTeX manuscript
    ├── references.bib               # BibTeX with all 10+ core references
    ├── sections/
    │   ├── 01_introduction.tex
    │   ├── 02_related_work.tex
    │   ├── 03_system_architecture.tex
    │   ├── 04_optimisation_model.tex
    │   ├── 05_experimental_setup.tex
    │   ├── 06_results_and_ethics.tex
    │   └── 07_discussion_conclusion.tex
    ├── figures/                     # Auto-generated vector PDFs from scripts/06_generate_paper_assets.py
    └── tables/                      # Auto-generated LaTeX tables (.tex) from experimental runs
```

---

## 3. Canonical Data Contracts & Kafka Schemas (`src/common/schemas.py`)

All modules communicate through 7 Kafka topics and 1 PostgreSQL database. AI agents MUST implement these exact Pydantic v2 models in `src/common/schemas.py` before building individual modules.

### 3.1 Kafka Topics
1. `gh-events` (Key: `"{repo}#{issue_or_pr_number}"`)
2. `enriched-events` (Key: `"{repo}#{issue_or_pr_number}"`)
3. `agent-proposals` (Key: `"{repo}#{issue_or_pr_number}"`)
4. `stream-state` (Key: `"{repo}"`)
5. `decisions` (Key: `"{repo}#{issue_or_pr_number}"`)
6. `review-outcomes` (Key: `"{repo}#{issue_or_pr_number}"`)
7. `feedback` (Key: `"{repo}#{issue_or_pr_number}"`)

### 3.2 Core Schema Definitions

```python
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional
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
    action: str                            # opened, closed, reopened, labeled, merged
    title: str
    body: str
    labels: List[str] = Field(default_factory=list)
    author_association: str = "NONE"       # FIRST_TIME_CONTRIBUTOR, FIRST_TIMER, NONE, CONTRIBUTOR, MEMBER
    changed_files: List[str] = Field(default_factory=list)
    diff_size_lines: int = 0
    ground_truth_label: Optional[str] = None      # bug, feature, question (from NLBSE / repo history)
    ground_truth_outcome: Optional[str] = None    # kept_open, closed_duplicate, closed_invalid, merged

class EnrichedEvent(GHEvent):
    is_first_time: bool
    is_esl_proxy: bool                     # Used ONLY for fairness auditing & RQ2 evaluation
    contributor_group: ContributorGroup
    touches_security_path: bool            # True if path matches auth/, crypto/, security/, .github/workflows/
    ci_status: str = "passing"
    author_prior_commits: int = 0
    similar_issues: List[Dict[str, object]] = Field(default_factory=list)

class AgentProposal(BaseModel):
    event_id: str
    created_at: datetime
    repo: str
    number: int
    contributor_group: ContributorGroup
    is_first_time: bool
    touches_security_path: bool
    proposed_action: ActionType
    assigned_label: str                    # bug, feature, question, duplicate, invalid_slop
    duplicate_of: Optional[int] = None
    slop_Fraud_score: float = 0.0          # [0, 1] AI-slop detector probability
    verbalized_confidence: float           # [0, 1] raw LLM self-reported confidence
    consistency_confidence: float          # [0, 1] agreement across k reasoning samples / heuristics
    calibrated_p_wrong: float              # p_i in [0, 1] after IsotonicRegression calibration
    estimated_review_minutes: float        # t_i base review duration from text/diff length
    rationale: str
    ai_disclosed_reply: str                # Includes mandatory AI disclosure + contestability appeal link
    ground_truth_is_agent_wrong: bool      # Ground truth indicator for simulation evaluation

class MaintainerLiveState(BaseModel):
    maintainer_id: str
    weekly_budget_hours: float
    remaining_hours: float                 # C_k(t)
    dual_price_lambda: float               # \lambda_k
    queue_length: int
    expected_delay_minutes: float          # W_k(t) via M/M/1 or virtual backlog
    expertise_tags: List[str]
    catch_probability_base: float          # e_ik baseline

class GroupFairnessState(BaseModel):
    group: ContributorGroup
    window_total_actions: int
    window_wrong_unreviewed: int
    window_wrong_total: int
    miss_rate: float                       # M_g = wrong_unreviewed / max(1, total_actions or wrong_total)
    wrongful_close_rate: float             # FPR of autonomous close on valid submissions
    fairness_price_mu: float               # \mu_g

class StreamStateSnapshot(BaseModel):
    timestamp: datetime
    repo: str
    overall_miss_rate: float               # M(t)
    burst_detected: bool
    burst_z_score: float
    drift_detected: bool
    drift_statistic: float
    maintainers: Dict[str, MaintainerLiveState]
    groups: Dict[ContributorGroup, GroupFairnessState]

class EscalationDecision(BaseModel):
    event_id: str
    created_at: datetime
    repo: str
    number: int
    policy_name: str                       # primal_dual, fixed_threshold, greedy_harm, random, rolling_ilp, offline_opt
    proposed_action: ActionType
    contributor_group: ContributorGroup
    p_wrong: float                         # p_i
    severity: float                        # s_i
    group_weight: float                    # w_g
    expected_harm: float                   # h_i = p_i * s_i * w_g
    hard_rule_triggered: bool
    escalated: bool                        # True if sum_k x_ik == 1
    assigned_maintainer: Optional[str] = None
    net_benefit_score: float = 0.0
    lambda_used: float = 0.0
    mu_used: float = 0.0
    review_minutes_allocated: float = 0.0
    expected_queue_delay_minutes: float = 0.0
    rationale: str
```

---

## 4. Mathematical Model & Algorithms (Exact Specification for M3, M4, M5)

AI agents implementing `src/m5_escalation_optimiser/` MUST implement the exact equations from Slides 21–23 of the project specification:

### 4.1 Expected Harm Estimator
For each arriving event $i$ at event-time $t$:
$$h_i = p_i \times s_i \times w_{g(i)}$$
where:
* $p_i \in [0, 1]$: Calibrated probability that the agent's proposed action is wrong (from Isotonic Regression on $0.5 \cdot c_{\text{verbal}} + 0.5 \cdot c_{\text{consistency}}$ and slop score features).
* $s_i > 0$: Action severity weight:
  * `merge_pr`: $100.0$
  * `close_slop`: $50.0$
  * `close_duplicate`: $35.0$
  * `request_changes`: $20.0$
  * `label_only`: $5.0$
  * `reply_only`: $3.0$
  * Multiply $s_i$ by $2.0$ if `touches_security_path == True`.
* $w_{g(i)} \ge 1.0$: Contributor group harm weight ($1.5$ for first-time contributors to reflect newcomer retention harm; $1.0$ for returning contributors).

### 4.2 Constrained Optimisation Problem (Window / Horizon Formulation)
Decision variable: $x_{ik} \in \{0, 1\}$, equal to $1$ if action $i$ is escalated to maintainer $k \in \{1, \dots, K\}$, and $0$ if auto-executed.

**Objective:** Minimise expected harm left unreviewed:
$$\min_{x} \sum_{i} h_i \left(1 - \sum_{k=1}^{K} e_{ik} x_{ik}\right) \iff \max_{x} \sum_{i} \sum_{k=1}^{K} \left(h_i e_{ik}\right) x_{ik}$$
where $e_{ik} \in (0, 1]$ is the probability maintainer $k$ catches the error (computed from expertise match between issue labels/files and maintainer tags, scaled by $(1 - r_{\text{rubber}})$ where $r_{\text{rubber}}$ is the automation-bias rubber-stamping rate).

**Constraints:**
1. **Single Assignment:** $\sum_{k=1}^{K} x_{ik} \le 1 \quad \forall i$
2. **Maintainer Capacity Budget:** $\sum_{i} t_{ik} x_{ik} \le C_k(t) \quad \forall k$
3. **Queueing Delay SLA:** $W_k(t) \le D_{\max} \quad \forall k \text{ with } x_{ik} = 1$
   * Modeled via virtual waiting time / M/M/1 queue: $W_k(t) = \text{Backlog}_k(t) + t_{ik}$, decaying at rate $1$ minute per elapsed event-time minute during active working hours, or steady-state M/M/1 approximation $W_k = \frac{1}{\mu_k^{\text{srv}} - \lambda_k^{\text{arr}}}$ when $\lambda_k^{\text{arr}} < \mu_k^{\text{srv}}$.
4. **Live Group Fairness Constraint:** $|M_g(t) - M(t)| \le \varepsilon \quad \forall g \in \mathcal{G}$
   * Where sliding-window miss rate for group $g$ is:
     $$M_g(t) = \frac{\sum_{j \in \mathcal{W}_g(t)} \mathbb{I}(\text{agent wrong on } j \land \sum_k x_{jk} = 0)}{\max\left(1, \sum_{j \in \mathcal{W}_g(t)} \mathbb{I}(\text{agent wrong on } j)\right)}$$
   * (Also track **Wrongful-Close Rate** $FPR_g(t)$: share of genuine non-spam submissions in group $g$ that were autonomously closed without review).
5. **Hard Safety Rules:** $\sum_{k=1}^{K} x_{ik} = 1$ whenever:
   * `proposed_action == ActionType.MERGE_PR`, OR
   * `touches_security_path == True`, OR
   * `is_first_time == True` AND `proposed_action in {CLOSE_SLOP, CLOSE_DUPLICATE}` (configurable toggle so experiments can test with and without hard newcomer protection vs. soft $\mu_g$ fairness pricing).

### 4.3 Online Primal-Dual Threshold Policy (Algorithm 1 in Paper)
For each arriving action $i$ at event-time $t$:
1. **Check Hard Rules:** If a hard rule holds, assign to $k^* = \arg\max_{k: C_k(t) \ge t_{ik}} \left(h_i e_{ik} - \lambda_k t_{ik}\right)$ (or least-loaded maintainer if all $C_k(t)$ are exhausted) and set $x_{ik^*} = 1$.
2. **Compute Net Benefit Score for each eligible maintainer $k$** (satisfying $C_k(t) \ge t_{ik}$ and $W_k(t) + t_{ik} \le D_{\max}$):
   $$\text{Score}(i, k) = h_i \cdot e_{ik} - \lambda_k \cdot t_{ik} + \mu_{g(i)}$$
3. **Assignment Decision:** Let $k^* = \arg\max_k \text{Score}(i, k)$.
   * If $\text{Score}(i, k^*) > 0$, escalate to $k^*$ ($x_{ik^*} = 1$).
   * Otherwise, auto-execute in sandbox ($x_{ik} = 0 \ \forall k$) with AI disclosure and appeal link.
4. **Online Dual Price Updates:**
   * **Capacity Dual Price $\lambda_k$ (AdWords / Online Knapsack Exponential Potential):**
     Let $u_k(t) = 1 - \frac{C_k(t)}{B_k}$ be the fraction of maintainer $k$'s window budget $B_k$ consumed so far. Update:
     $$\lambda_k(t) = \lambda_{\min} \left(\exp\left(\alpha_\lambda \cdot u_k(t)\right) - 1\right)$$
     where $\lambda_{\min} > 0$ and $\alpha_\lambda > 0$ scale the threshold so that as $u_k(t) \to 1$, $\lambda_k(t)$ rises sharply, reserving the last review hours only for high-harm events.
   * **Fairness Dual Price $\mu_g$ (Online Projected Subgradient Ascent on Sliding Window):**
     After each event / feedback outcome in group $g$, update sliding-window miss rates $M_g(t)$ and overall miss rate $M(t)$:
     $$\mu_g(t+1) = \max\left(0,\ \mu_g(t) + \eta_\mu \cdot \left(M_g(t) - M(t) - \varepsilon\right)\right)$$
     When group $g$'s miss rate exceeds $M(t) + \varepsilon$, $\mu_g$ rises immediately, lifting $\text{Score}(i, k)$ for subsequent arrivals from group $g$.

---

## 5. Phased Implementation Plan for AI Agents

AI agents should execute the project in **7 sequential (or dependency-DAG parallelized) phases**. Each phase includes explicit verification criteria.

---

### Phase 0: Environment, Dependencies & Canonical Foundations
**Owner Role:** `Infrastructure & Schema Agent`

#### Tasks
1. Create `pyproject.toml` (or `requirements.txt`) with Python 3.11+ dependencies:
   * Core: `pydantic>=2.6`, `pyyaml`, `python-dotenv`, `rich`, `typer`
   * Data & ML: `pandas`, `numpy`, `pyarrow`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`, `faiss-cpu`
   * Streaming & DB: `confluent-kafka` (or `kafka-python-ng`), `bytewax>=0.20`, `sqlalchemy`, `psycopg2-binary`
   * Agent & LLM (Google AI Studio — No Local GPU/LLM Required): `google-genai`, `langchain-google-genai`, `langgraph`, `langchain-core` (plus lightweight CPU `scikit-learn` TF-IDF + SVD / `gemini-embedding-001` embeddings for FAISS so no heavy local PyTorch model is needed)
   * Optimisation: `ortools`, `pulp`
   * Dashboard: `streamlit`, `plotly`
   * Testing: `pytest`, `pytest-asyncio`
2. Create `docker-compose.yml` defining:
   * `redpanda`: `docker.redpanda.com/redpandadata/redpanda:v24.1.1` exposing `9092` (Kafka API) and `9644` (Admin API).
   * `postgres`: `postgres:16-alpine` exposing `5432` with pre-configured database `triage_oversight`.
   * Note: Also support an **In-Memory / Local SQLite + Local Topic Broker Mode** (`USE_IN_MEMORY_BROKER=true` in `src/common/kafka_utils.py` and `sqlite:///data/audit_log.db` in `src/common/db.py`) so all unit tests, Bytewax flows, and full 6-policy experimental sweeps can run identically even inside restricted sandboxes where Docker daemons are unavailable!
3. Implement `src/common/schemas.py`, `src/common/config.py`, `src/common/kafka_utils.py`, and `src/common/db.py`.
4. Create `config/settings.yaml` and `config/maintainers.yaml` (defining $K=4$ realistic maintainers with varied weekly hour budgets, service rates, and expertise tags: `frontend`, `backend`, `security`, `docs_triage`).

#### Definition of Done (Verification)
* Run `pytest tests/test_schemas.py` — verifies serialization/deserialization of all 7 topic schemas and DB table creation in SQLite/PostgreSQL.

---

### Phase 1: Dataset Pipeline, ESL Bias Benchmark & EDA (M1 & M2)
**Owner Role:** `Data Engineering & EDA Agent`

#### Tasks
1. **Implement `scripts/01_download_datasets.py`:**
   * Fetch the **NLBSE'24 Issue Report Classification** dataset (`3,000` labeled issues across `facebook/react`, `tensorflow/tensorflow`, `microsoft/vscode`, `bitcoin/bitcoin`, `opencv/opencv` with `bug`, `feature`, `question` labels).
   * Build the **GH Archive Oct 2024 Event Stream** (`data/processed/gh_archive_oct2024.parquet`):
     * Include a downloader for GH Archive / GitHub events OR a high-fidelity deterministic stream compiler that fuses the real NLBSE'24 issues with authentic October 2024 arrival timestamps (diurnal + weekday/weekend non-homogeneous Poisson process matching Figure 2.1 and 2.2 of the Phase 1 report, plus Hacktoberfest spam/slop bursts), `IssuesEvent`, `PullRequestEvent`, `IssueCommentEvent`, and `PullRequestReviewEvent`, and realistic `author_association` tags (`FIRST_TIME_CONTRIBUTOR`, `NONE`, `CONTRIBUTOR`, `MEMBER`).
2. **Construct the Non-Native English (ESL) & Slop Evaluation Benchmark (`scripts/02_build_context_cache.py`):**
   * To rigorously evaluate **RQ2** and **Liang et al. (2023)** in an open-source triage setting, tag/construct four realistic contributor subpopulations in the stream:
     1. `first_time_native`: Genuine issues/PRs with high lexical diversity and idiomatic syntax.
     2. `first_time_esl`: Genuine issues/PRs written with non-native English stylistic markers (lower perplexity/burstiness, constrained vocabulary, L2 grammar structures) that remain 100% technically valid bug reports or PRs.
     3. `returning_native` & `returning_esl`: Returning contributors across both language styles.
     4. Genuine **AI Slop / Hacktoberfest Spam**: Hallucinated APIs, cosmetic README edits, template-stuffed LLM output with diff mismatch.
   * Build the FAISS vector index (`data/faiss_index/`) over historical repository issues for duplicate detection.
3. **Implement M1 (`src/m1_ingestion/replay_producer.py`) & M2 (`src/m2_enrichment/context_enricher.py`):**
   * M1 replays events sorted by `created_at`, keyed by `(repo, number)`, at configurable speed (`1x`, `10x`, `100x`, or `0` for max-throughput benchmark mode).
   * M2 attaches cached text, diffs, `touches_security_path`, FAISS top-3 similar issues, and contributor group metadata, publishing to `enriched-events`.
4. **Implement `scripts/03_run_eda.py`:**
   * Reproduce and save high-resolution figures for day-of-week volume, hour-of-day UTC peaks, body word-length distribution, event-type mix, and Hacktoberfest burst arrival rates.

#### Definition of Done (Verification)
* `data/processed/gh_archive_oct2024.parquet` contains $\ge 3,000$ ordered events with complete ground-truth labels and contributor groups.
* FAISS index queries return top-3 duplicate candidates in $< 5\text{ ms}$.

---

### Phase 2: Real-Time Stream Analytics in Bytewax (M3)
**Owner Role:** `Stream Analytics Agent`

#### Tasks
1. **Implement `src/m3_stream_analytics/detectors.py`:**
   * **Submission Burst Detector:** Rolling EWMA and z-score over hourly arrival counts. Flags `burst_detected = True` when $z_t > 2.5$ (e.g., Hacktoberfest spam wave).
   * **Agent Accuracy Drift Detector:** Page-Hinkley and ADWIN change-point detector over recent agent error indicators $\mathbb{I}(\text{agent wrong})$. Emits `drift_detected = True` to trigger isotonic recalibration.
2. **Implement `src/m3_stream_analytics/bytewax_flow.py`:**
   * Build a **Bytewax** dataflow with event-time watermarks and stateful keyed operators:
     * **Sliding Window Operator (7-day window, 1-hour step):** Tracks per-group total actions, wrong actions, unreviewed wrong actions, miss rate $M_g(t)$, wrongful-close rate $FPR_g(t)$, and overall miss rate $M(t)$.
     * **Tumbling Window Operator (1-hour / weekly budget window):** Tracks per-maintainer review minutes consumed, remaining capacity $C_k(t)$, and current queue backlog $W_k(t)$.
   * Publish `StreamStateSnapshot` messages to the `stream-state` topic.
   * Provide a synchronous stateful stream processor class (`StreamStateTracker`) shared by the Bytewax worker and the fast policy simulator so batch vs. streaming window correctness is 100% identical (satisfying NFR: *"Streaming window statistics equal the same statistics computed in batch"*).

#### Definition of Done (Verification)
* Run `pytest tests/test_stream_windows.py` — verifies that sliding window miss rates $M_g(t)$, burst z-scores, and Page-Hinkley drift alerts on a synthetic burst/drift trace match exact batch calculations to $10^{-6}$.

---

### Phase 3: Multi-Node Agentic Triage & Confidence Calibration (M4)
**Owner Role:** `LangGraph Agent & Calibration Specialist`

#### Tasks
1. **Implement Specialist Tools (`src/m4_agentic_triage/tools.py`):**
   * `DuplicateSearchTool`: Queries FAISS index; flags duplicate if cosine similarity $\ge \tau_{\text{dup}}$ and title/component match.
   * `SlopDetectorTool`: Implements a realistic perplexity/burstiness + heuristic GPT-detector proxy (calibrated to match **Liang et al., 2023** findings where naive perplexity/burstiness detectors exhibit high false-positive rates on non-native English writing!) alongside a code-diff/API verification check.
   * `PRSecurityAndCITool`: Inspects touched file paths against sensitive globs (`auth/`, `security/`, `crypto/`, `.github/`, `Dockerfile`) and checks CI status.
2. **Implement LangGraph Workflow (`src/m4_agentic_triage/graph.py` & `nodes.py`):**
   * **LLM Provider (Google AI Studio API — No Local LLM):** Use `google-genai` / `langchain-google-genai` authenticated via `GEMINI_API_KEY` from `.env`, defaulting to `gemini-2.5-flash-lite` (or `gemini-2.5-flash`) with structured Pydantic JSON schemas.
   * **Cost & Rate-Limit Protection:**
     * Implement a persistent content-addressed SQLite cache (`data/cached_proposals/gemini_llm_cache.sqlite`) keyed by `(model_name, event_id, prompt_hash)` so every API response is saved to disk immediately and never called twice.
     * Include an adaptive token-bucket rate limiter with exponential backoff (`tenacity`) that respects Google AI Studio Free-Tier RPM/RPD limits and supports a stratified live API evaluation slice + fast CPU-calibrated ensemble fallback for offline testing.
   * Build a `StateGraph` matching Slide 20:
     * `Node 1: context_builder` $\rightarrow$ `Node 2: triage_router` $\rightarrow$ conditional fan-out to `Node 3a: duplicate_finder`, `Node 3b: slop_checker`, `Node 3c: pr_reviewer`, `Node 3d: responder` $\rightarrow$ `Node 4: self_assessment`.
   * Include `interrupt_before=["human_review_node"]` support using LangGraph `MemorySaver` checkpointer for live interactive demos.
3. **Implement Confidence Elicitation & Isotonic Recalibration (`src/m4_agentic_triage/calibration.py`):**
   * Compute raw verbalized confidence (showing characteristic LLM overconfidence, e.g., ECE $> 0.15$) and sampling-consistency confidence (per **Xiong et al., 2024**).
   * Fit an `IsotonicRegression` model (and optional per-group calibration diagnostic) on logged feedback outcomes from the `feedback` stream to output calibrated error probability $p_i = P(\text{wrong})$.
   * Re-fit dynamically whenever M3 emits a `drift_detected` alert.
4. **Implement `scripts/04_precompute_agent_cache.py`:**
   * Run the M4 LangGraph workflow across the full stream and save the enriched `AgentProposal` records to `data/cached_proposals/proposals.parquet` so that Phase 4 and Phase 5 can replay identical agent proposals across all 6 OR escalation policies deterministically.

#### Definition of Done (Verification)
* Run `pytest tests/test_agent_graph.py` — verifies LangGraph state transitions, AI-disclosed reply generation with appeal link, and proves that Isotonic Calibration reduces Expected Calibration Error (ECE) and Brier Score on the held-out NLBSE'24 test split.

---

### Phase 4: Operations Research Escalation Optimiser & Benchmarks (M5)
**Owner Role:** `Operations Research & Optimisation Agent`

#### Tasks
1. **Implement Harm & Queue Models (`src/m5_escalation_optimiser/harm_model.py`, `queue_model.py`):**
   * Compute $h_i = p_i \cdot s_i \cdot w_{g(i)}$ and evaluate hard escalation rules.
   * Maintain per-maintainer virtual waiting time queue $W_k(t)$ and M/M/1 delay estimation, enforcing $W_k(t) \le D_{\max}$.
2. **Implement the Proposed Online Primal-Dual Policy (`src/m5_escalation_optimiser/primal_dual.py`):**
   * Implement the scoring rule $\text{Score}(i, k) = h_i e_{ik} - \lambda_k t_{ik} + \mu_{g(i)}$, exponential capacity price update $\lambda_k(t)$, and online subgradient fairness price update $\mu_g(t)$.
3. **Implement Baseline & Benchmark Policies (`baselines.py` & `ilp_benchmarks.py`):**
   * **Policy 1 (`random`):** Escalates events uniformly at random until maintainer budget $C_k(t)$ is exhausted.
   * **Policy 2 (`fixed_threshold`):** Standard HITL baseline—escalates whenever uncalibrated confidence $< \tau$ (tuned to consume the exact same total reviewer hours as the proposed policy for fair comparison).
   * **Policy 3 (`greedy_harm`):** Myopically escalates whenever $h_i > \tau_h$ to the best available maintainer without dual capacity pricing $\lambda_k$ or fairness pricing $\mu_g$ (runs out of budget early during surges).
   * **Policy 4 (`primal_dual_no_fairness`):** Proposed online primal-dual optimiser with capacity prices $\lambda_k$ and queue bounds, but $\mu_g \equiv 0$ ($\varepsilon = \infty$).
   * **Policy 5 (`primal_dual_fair` - Proposed):** Full online primal-dual optimiser with both capacity prices $\lambda_k$ and live fairness prices $\mu_g$ enforcing $|M_g - M| \le \varepsilon$.
   * **Policy 6 (`rolling_ilp` & `offline_opt`):**
     * **OR-Tools CP-SAT (`ortools.sat.python.cp_model`)**: Solves the exact binary Integer Linear Program (Slide 22) over rolling windows and in full hindsight (offline oracle benchmark to compute the empirical competitive ratio!).
     * **PuLP (`pulp`)**: Solves the continuous LP relaxation over a window to extract exact shadow/dual prices $\lambda_k^{\text{LP}}, \mu_g^{\text{LP}}$ and validate the online primal-dual trajectory.

#### Definition of Done (Verification)
* Run `pytest tests/test_optimiser.py` — verifies:
  1. No maintainer's assigned hours exceed $C_k(t)$ (except mandatory hard-rule safety overrides).
  2. Queue delay constraint $W_k \le D_{\max}$ is respected.
  3. Under `primal_dual_fair`, elevating a group's miss rate $M_g$ immediately increases $\mu_g$ and raises escalation frequency for group $g$.
  4. `offline_opt` (CP-SAT) achieves the theoretical lower bound on unreviewed harm.

---

### Phase 5: Human Review Simulator, Audit Log, Appeals & Dashboard (M6, M7, M8)
**Owner Role:** `Ethics, Contestability & Dashboard Agent`

#### Tasks
1. **Implement M6 Human Review Simulator (`src/m6_human_review/reviewer_sim.py`):**
   * When an action is escalated to maintainer $k$, simulate review outcome using historical ground truth and maintainer catch probability $e_{ik} \cdot (1 - r_{\text{rubber}})$, where $r_{\text{rubber}} \in [0, 0.6]$ models **Automation Bias / Rubber-Stamping** (per **Buçinca et al., 2021**).
   * Also support manual approval/rejection via Streamlit UI connected to LangGraph checkpoint state.
2. **Implement M7 Audit Log & Contestability Feedback Loop (`src/m7_feedback_audit/audit_feedback.py`):**
   * Log every decision to PostgreSQL (`audit_log` table) with full rationale, parameters $(p_i, s_i, w_g, h_i, \lambda_k, \mu_g)$, and AI disclosure text.
   * **Appeal & Reopen Simulator:** When an autonomous close (`CLOSE_SLOP` or `CLOSE_DUPLICATE`) is actually wrong (false positive), contributors submit an appeal with probability $p_{\text{appeal}}$ after a stochastic delay $\Delta t_{\text{appeal}}$. Appeals enter the `feedback` stream, prioritize human reversal, update $M_g(t)$ and $\mu_g(t)$, and feed training pairs to the Isotonic Calibrator.
3. **Implement M8 Streamlit Dashboard (`src/m8_dashboard/app.py`):**
   * Build a 5-tab dashboard:
     1. **Live Stream & Harm Overview:** Cumulative harm prevented vs. unreviewed harm across policies, arrival rate & burst alerts.
     2. **Fairness & Disparate Impact Monitor:** Live sliding-window miss rates $M_g(t)$, wrongful-close FPR per contributor group (`first_time_esl`, `first_time_native`, `returning_esl`, `returning_native`), fairness gap $|M_g - M|$ vs. tolerance $\varepsilon$, and live fairness dual prices $\mu_g(t)$.
     3. **Maintainer Queues & OR Dual Prices:** Remaining capacity $C_k(t)$, dual shadow prices $\lambda_k(t)$, M/M/1 queue delay $W_k(t)$ vs. $D_{\max}$.
     4. **Interactive Human-in-the-Loop Interrupt Queue:** Inspect escalated LangGraph proposals, view AI rationale & diff, and click *Approve*, *Edit*, or *Reject*.
     5. **Audit Log & Contestability / Appeals:** Searchable audit table showing AI disclosures, appealed wrongful closes, and time-to-reversal metrics.

#### Definition of Done (Verification)
* Run `pytest tests/test_end_to_end.py` — runs a 500-event stream through M1 $\rightarrow$ M8 and verifies all database records, feedback loop updates, and dashboard data queries.

---

### Phase 6: Comprehensive Experimental Evaluation & Research Paper Generation
**Owner Role:** `Research Scientist & Academic Author Agent`

#### 6.1 Execute the 6 Mandatory Ethics & OR Experiments (`scripts/05_run_experiments.py`)
The script MUST run all 6 experiments from Slide 24 across 5 random seeds and save structured JSON/CSV results to `data/results/`:

| Exp # | Experiment Name | Research Question | Protocol & Metrics Logged |
| :--- | :--- | :--- | :--- |
| **Exp 1** | **Detector Bias Audit** | RQ2 (Liang et al. in OSS) | Evaluate naive perplexity/slop detector vs. calibrated hybrid agent across `first_time_native`, `first_time_esl`, `returning_native`, `returning_esl`. Measure **False-Positive Slop Rate (FPR)**, **True-Positive Rate (TPR)**, and **Wrongful Auto-Close Rate**. |
| **Exp 2** | **Blind-Spot & Calibration Test** | RQ2 (Xiong et al. per group) | Compare uncalibrated verbalized confidence vs. consistency + isotonic calibration. Plot **Reliability Diagrams**, compute **ECE** and **Brier Score** per contributor group, and measure group miss-rate gap $|M_g - M|$ under a fixed threshold. |
| **Exp 3** | **Policy Comparison (Main OR Result)** | RQ1 | Compare `random`, `fixed_threshold`, `greedy_harm`, `primal_dual_no_fairness`, `primal_dual_fair` (Proposed), `rolling_ilp`, and `offline_opt` across reviewer budget levels ($5\%, 10\%, 15\%, 20\%, 30\%$ of stream). Measure **Total Unreviewed Harm**, **Harm Reduction %**, **Competitive Ratio vs. Offline Optimum**, **Budget Utilisation %**, and **Mean/95th-percentile Queue Delay $W_k$**. |
| **Exp 4** | **Price of Fairness Pareto Frontier** | RQ3 | Sweep fairness tolerance $\varepsilon \in \{0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, \infty\}$. Plot the Pareto frontier of **Max Group Miss-Rate Disparity $\max_g |M_g - M|$** vs. **Extra Unreviewed Harm ("Price of Fairness" in %)** and **Extra Reviewer Hours Required**. |
| **Exp 5** | **Automation Bias / Rubber-Stamping** | Gap 5 (Buçinca et al.) | Sweep reviewer rubber-stamping probability $r_{\text{rubber}} \in \{0.0, 0.1, 0.2, 0.3, 0.4, 0.5\}$. Compare an **Automation-Bias-Aware Optimiser** (which incorporates $(1 - r_{\text{rubber}})$ into $e_{ik}$ and routes high-risk cases to lower-bias/cognitive-forced reviewers) against a naive optimiser that assumes $e_{ik} = 1$. |
| **Exp 6** | **Contestability & Appeal Loop Dynamics** | FR6 & Contestability | Measure **Appeal Success Rate**, **Mean Time to Reversal (hours)**, and compare cumulative wrongful closes **with vs. without feedback-driven online recalibration and $\mu_g$ updates** during a Hacktoberfest burst. |

#### 6.2 Generate Publication-Quality Figures & LaTeX Tables (`scripts/06_generate_paper_assets.py`)
Generate high-DPI vector PDFs (`paper/figures/*.pdf`) and PNGs (`paper/figures/*.png`):
* `fig1_architecture.pdf`: System architecture & online primal-dual feedback loop diagram.
* `fig2_harm_vs_budget.pdf`: Unreviewed harm vs. reviewer budget % across all 6 policies (RQ1).
* `fig3_group_fairness_gap.pdf`: Per-group wrongful-close rate and miss rate $M_g$ across policies, showing disparity elimination for `first_time_esl` (RQ2).
* `fig4_price_of_fairness.pdf`: Pareto frontier of Unreviewed Harm vs. Fairness Bound $\varepsilon$, plus dual price trajectories $\lambda_k(t)$ and $\mu_g(t)$ over the October 2024 Hacktoberfest stream (RQ3).
* `fig5_calibration_and_automation_bias.pdf`: Per-group reliability curves (ECE before/after isotonic calibration) and net harm caught under reviewer rubber-stamping $r_{\text{rubber}}$.
* Auto-generate LaTeX tables (`paper/tables/tab1_main_results.tex`, `tab2_bias_audit.tex`, `tab3_ablation.tex`) directly from the experimental CSVs—**never hard-code fabricated numbers in the paper**.

#### 6.3 Write the AIES Research Paper (`paper/main.tex`)
Format using the standard **AAAI/ACM AIES two-column conference layout** (8–10 pages main text + references):
1. **Abstract (~200 words):** Context, problem of fixed-threshold oversight & ESL detector bias in OSS triage agents, our online primal-dual streaming framework, and key empirical results on GH Archive + NLBSE'24 answering RQ1–RQ3.
2. **1. Introduction:** Maintainer overload, AI-slop waves, dangers of autonomous closes/merges, formalization of RQ1–RQ3, and 4 bulleted contributions.
3. **2. Related Work:**
   * *2.1 Learning to Defer & Human-in-the-Loop AI* (Madras et al., 2018; Keswani et al., 2021; Mozannar et al., 2023).
   * *2.2 LLM Agents & Uncertainty Calibration* (Yao et al., 2023; Xiong et al., 2024).
   * *2.3 Online Resource Allocation in Operations Research* (Mehta et al., 2007; Zhou et al., 2008).
   * *2.4 AI-Text Detection Bias, Open-Source Newcomers & Automation Bias* (Liang et al., 2023; Steinmacher et al., 2015; Buçinca et al., 2021).
4. **3. System Architecture & Streaming Triage Workflow:**
   * Event-time ingestion (GH Archive, Redpanda), Bytewax windowed analytics, LangGraph specialist nodes, isotonic calibration, and contestability feedback loop.
5. **4. Online Fairness-Constrained Escalation Model:**
   * Formal mathematical formulation (Objective, Constraints 1–5), Lagrangian relaxation, Online Primal-Dual Threshold Algorithm (Algorithm 1 box), M/M/1 queueing bound, and theoretical competitive-ratio / regret discussion.
6. **5. Experimental Setup:**
   * Datasets (GH Archive Oct 2024 + NLBSE'24 + ESL benchmark), baselines, hyperparameter settings, and evaluation metrics.
7. **6. Empirical Results & Ethical Analysis:**
   * *6.1 RQ1: Capacity-Aware Harm Reduction vs. Baselines* (`tab1_main_results.tex`, `fig2_harm_vs_budget.pdf`).
   * *6.2 RQ2: Mitigating Bias Against Non-Native English & First-Time Contributors* (`tab2_bias_audit.tex`, `fig3_group_fairness_gap.pdf`).
   * *6.3 RQ3: The Price of Fairness & Dual Price Dynamics* (`fig4_price_of_fairness.pdf`).
   * *6.4 Robustness to Reviewer Automation Bias & Contestability Appeals* (`fig5_calibration_and_automation_bias.pdf`, `tab3_ablation.tex`).
8. **7. Discussion, Limitations & Ethical Impact Statement:**
   * Privacy of contributor group proxies (used strictly for aggregate auditing/constraints, never punitive scoring), sandbox safety, generalizability beyond GitHub triage, and conclusion.
9. **References (`paper/references.bib`):** Full bibliographic entries for all 10 slide references plus supporting stream-processing and fairness literature.

---

## 6. Multi-Agent Orchestration Guide (How AI Agents Should Collaborate)

When an AI Coordinator or Swarm builds this project, assign work using the following dependency waves:

```mermaid
flowchart TD
    P0["Phase 0: Infra, Schemas & Config\n(src/common/, pyproject.toml, docker-compose.yml)"]
    P1["Phase 1: Datasets, ESL Benchmark, M1 & M2\n(scripts/01..03, src/m1_ingestion, src/m2_enrichment)"]
    P2["Phase 2: Bytewax Stream Analytics M3\n(src/m3_stream_analytics)"]
    P3["Phase 3: LangGraph Triage Agent & Calibration M4\n(src/m4_agentic_triage, scripts/04)"]
    P4["Phase 4: OR Escalation Optimiser & Baselines M5\n(src/m5_escalation_optimiser)"]
    P5["Phase 5: Reviewer Sim, Audit DB, Appeals & Streamlit M6-M8\n(src/m6..m8)"]
    P6["Phase 6: 6 Experiments, Plots & AIES LaTeX Paper\n(scripts/05..06, paper/)"]

    P0 --> P1
    P0 --> P2
    P0 --> P4
    P1 --> P3
    P2 --> P5
    P3 --> P5
    P4 --> P5
    P5 --> P6
```

### Parallel Execution Waves
* **Wave 1 (Foundation):** One agent completes **Phase 0** (`src/common/schemas.py`, `config.py`, `db.py`, `kafka_utils.py`) so all interfaces are locked.
* **Wave 2 (Parallel Core Modules):**
  * **Agent A (Data & Ingestion):** Builds **Phase 1** (Datasets, ESL benchmark, FAISS index, M1, M2, EDA).
  * **Agent B (Stream Processing):** Builds **Phase 2** (M3 Bytewax sliding/tumbling windows, EWMA burst & Page-Hinkley drift detectors).
  * **Agent C (Operations Research):** Builds **Phase 4** (M5 Harm model, Online Primal-Dual policy, OR-Tools CP-SAT ILP, PuLP LP, M/M/1 queue model, baselines).
* **Wave 3 (Agentic Workflow & Integration):**
  * **Agent D (LangGraph & Calibration):** Builds **Phase 3** (M4 LangGraph specialist workflow, tools, isotonic calibration, proposal caching).
  * **Agent E (Review, Audit & UI):** Builds **Phase 5** (M6 Reviewer simulator, M7 Audit & Appeal feedback loop, M8 Streamlit dashboard).
* **Wave 4 (Experiments & Paper Writing):**
  * **Agent F (Experiment & Paper Author):** Runs **Phase 6** (`05_run_experiments.py`, `06_generate_paper_assets.py`), verifies statistical claims for RQ1–RQ3, writes the complete LaTeX paper in `paper/main.tex`, and compiles/validates all figures and tables.

---

## 7. Global Verification Checklist (Final Gate Before Completion)

Before declaring the project complete, the executing AI agent(s) MUST verify all items below:
- [ ] `pytest` passes 100% of unit and integration tests (`test_schemas.py`, `test_stream_windows.py`, `test_agent_graph.py`, `test_optimiser.py`, `test_end_to_end.py`).
- [ ] `python scripts/03_run_eda.py` outputs all Component 2 EDA charts and summary statistics.
- [ ] `python scripts/05_run_experiments.py` completes all 6 experiments and writes raw CSV/JSON metrics to `data/results/`.
- [ ] `python scripts/06_generate_paper_assets.py` generates all 5 publication figures (`paper/figures/*.pdf` and `*.png`) and 3 LaTeX tables (`paper/tables/*.tex`).
- [ ] Empirical results confirm:
  - **RQ1:** `primal_dual_fair` and `primal_dual_no_fairness` significantly reduce unreviewed harm compared to `fixed_threshold` and `greedy_harm` at equal reviewer budget, approaching `rolling_ilp` / `offline_opt`.
  - **RQ2:** Unconstrained `fixed_threshold` + naive slop detection exhibits higher wrongful-close and miss rates on `first_time_esl`, and `primal_dual_fair` bounds $|M_g - M| \le \varepsilon$.
  - **RQ3:** The Price of Fairness Pareto curve smoothly quantifies the extra unreviewed harm / reviewer hours across $\varepsilon \in [0.01, \infty)$.
- [ ] `streamlit run src/m8_dashboard/app.py` launches cleanly without errors and renders live harm, fairness, queue, and audit panels.
- [ ] `paper/main.tex` and `paper/references.bib` are complete, well-cited, free of placeholder text (`TODO` / `TBD`), and directly incorporate the generated tables and figures.
