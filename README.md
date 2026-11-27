# Optimal and Fair Human Oversight of an LLM Agent for Real-Time Open-Source Issue and PR Triage

> **Courses:** Operations Research (OR) · Stream Processing and Analytics (AI372IA) · Ethical AI (EAI)  
> **Department of Computer Science & Engineering (Data Science), RV College of Engineering, Bengaluru**  
> **Target Venue:** AAAI/ACM Conference on AI, Ethics, and Society (AIES)

## Overview
This repository implements an end-to-end streaming human-oversight framework for an LLM-based GitHub triage agent:
- **M1 & M2 (`src/m1_ingestion`, `src/m2_enrichment`)**: Event-time replay of October 2024 GitHub events (`IssuesEvent`, `PullRequestEvent`) enriched with contributor groups, security path sensitivity, and duplicate vector search.
- **M3 (`src/m3_stream_analytics`)**: Event-time 7-day sliding windows and 1-hour tumbling windows (Bytewax-compatible `StreamStateTracker`), EWMA/z-score Hacktoberfest burst detection, and Page-Hinkley agent accuracy drift detection.
- **M4 (`src/m4_agentic_triage`)**: Multi-node **LangGraph** specialist workflow powered by **Google AI Studio (`google-genai` SDK, `gemini-3.5-flash-lite`)** with write-through SQLite caching and per-group **Isotonic Regression** confidence calibration.
- **M5 (`src/m5_escalation_optimiser`)**: Online Primal-Dual Generalized Assignment policy with exponential capacity shadow prices ($\lambda_k$), live fairness shadow prices ($\mu_g$), M/M/1 queue SLA bounds ($W_k \le D_{\max}$), and exact **OR-Tools CP-SAT** / **PuLP LP** benchmarks.
- **M6, M7 & M8 (`src/m6_human_review`, `src/m7_feedback_audit`, `src/m8_dashboard`)**: Imperfect reviewer (automation bias) simulator, PostgreSQL/SQLite sandbox audit log with mandatory AI disclosures and contestability appeals, and a 5-tab **Streamlit** live monitoring dashboard.

## Quickstart

```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. (Optional) Configure Google AI Studio API Key
copy .env.example .env
# Edit .env and set GEMINI_API_KEY=...

# 3. Run the full data, calibration, experiments, and paper-asset pipeline
python scripts/01_download_datasets.py
python scripts/02_build_context_cache.py
python scripts/03_run_eda.py
python scripts/04_precompute_agent_cache.py
python scripts/05_run_experiments.py
python scripts/06_generate_paper_assets.py

# 4. Run tests
pytest -v

# 5. Launch the live Streamlit dashboard
streamlit run src/m8_dashboard/app.py
```
