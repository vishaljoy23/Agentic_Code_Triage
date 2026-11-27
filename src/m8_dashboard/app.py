"""M8: Streamlit Multi-Tab Live Dashboard for Harm, Fairness, Maintainer Queues, HITL & Appeals."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import text

from src.common.config import DATA_DIR
from src.common.db import AuditDatabase


st.set_page_config(
    page_title="Optimal & Fair LLM Triage Oversight",
    page_icon="⚖️",
    layout="wide",
)

st.title("⚖️ Optimal & Fair Human Oversight for Real-Time Open-Source Triage")
st.caption("Operations Research (Primal-Dual / CP-SAT) · Stream Processing (Event-Time Windows) · Ethical AI (Live Fairness & Contestability)")

RESULTS_DIR = DATA_DIR / "results"


@st.cache_data(ttl=15)
def load_csv(name: str) -> pd.DataFrame:
    path = RESULTS_DIR / name
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_data(ttl=15)
def load_audit_table(limit: int = 1000) -> pd.DataFrame:
    db_file = DATA_DIR / "audit_log.db"
    if not db_file.exists():
        return pd.DataFrame()
    db = AuditDatabase()
    with db.engine.connect() as conn:
        return pd.read_sql(text(f"SELECT * FROM audit_log ORDER BY created_at DESC LIMIT {limit}"), conn)


@st.cache_data(ttl=15)
def load_appeals_table(limit: int = 500) -> pd.DataFrame:
    db_file = DATA_DIR / "audit_log.db"
    if not db_file.exists():
        return pd.DataFrame()
    db = AuditDatabase()
    with db.engine.connect() as conn:
        return pd.read_sql(text(f"SELECT * FROM appeals_feedback ORDER BY feedback_at DESC LIMIT {limit}"), conn)


tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📊 Policy Harm & Stream Overview",
        "⚖️ Live Fairness & Bias Audit",
        "⏱️ Dual Prices & Maintainer Queues",
        "🧑‍💻 Human-in-the-Loop Interrupt Queue",
        "📜 Audit Log & Contestability Appeals",
    ]
)

with tab1:
    st.subheader("RQ1: Capacity-Aware Harm Reduction Across Policies")
    df_pol = load_csv("exp3_policy_comparison.csv")
    if df_pol.empty:
        st.info("Run `python scripts/05_run_experiments.py` to populate live experimental results.")
    else:
        budgets = sorted(df_pol["budget_pct"].unique())
        sel_b = st.select_slider("Reviewer Effort Budget (% of stream review minutes)", options=budgets, value=budgets[len(budgets) // 2])
        sub = df_pol[df_pol["budget_pct"] == sel_b]

        cols = st.columns(4)
        pd_row = sub[sub["policy"] == "primal_dual_fair"]
        ft_row = sub[sub["policy"] == "fixed_threshold"]
        if not pd_row.empty and not ft_row.empty:
            pd_harm = float(pd_row["unreviewed_harm"].mean())
            ft_harm = float(ft_row["unreviewed_harm"].mean())
            reduction = 100.0 * (ft_harm - pd_harm) / max(1e-6, ft_harm)
            cols[0].metric("Proposed Unreviewed Harm", f"{pd_harm:,.1f}", f"-{reduction:.1f}% vs Fixed Threshold")
            cols[1].metric("Fixed Threshold Harm", f"{ft_harm:,.1f}")
            cols[2].metric("Max Group Miss Gap", f"{float(pd_row['max_miss_gap'].mean()):.3f}", "Bounded by ε")
            cols[3].metric("Mean Queue Delay (min)", f"{float(pd_row['mean_delay_min'].mean()):.1f}")

        agg = df_pol.groupby(["budget_pct", "policy"], as_index=False)["unreviewed_harm"].mean()
        fig = px.line(
            agg,
            x="budget_pct",
            y="unreviewed_harm",
            color="policy",
            markers=True,
            title="Realized Unreviewed Harm vs. Reviewer Budget (%)",
            labels={"budget_pct": "Reviewer Budget (%)", "unreviewed_harm": "Unreviewed Harm"},
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(sub.groupby("policy", as_index=False).mean(numeric_only=True), use_container_width=True)

with tab2:
    st.subheader("RQ2: Non-Native English (ESL) Slop Bias & Live Fairness Enforcement")
    df_bias = load_csv("exp1_detector_bias.csv")
    df_pof = load_csv("exp4_price_of_fairness.csv")
    col_a, col_b = st.columns(2)
    with col_a:
        if not df_bias.empty:
            fig_b = px.bar(
                df_bias,
                x="contributor_group",
                y=["naive_slop_fpr", "fixed_threshold_wrongful_close", "primal_dual_fair_wrongful_close"],
                barmode="group",
                title="Wrongful Auto-Close / False-Positive Slop Rate by Contributor Group",
            )
            st.plotly_chart(fig_b, use_container_width=True)
    with col_b:
        if not df_pof.empty:
            fig_p = px.line(
                df_pof,
                x="max_miss_gap",
                y="price_of_fairness_pct",
                markers=True,
                text="epsilon_label",
                title="RQ3: Price of Fairness Pareto Frontier (Extra Harm % vs. Max Group Disparity)",
            )
            fig_p.update_traces(textposition="top center")
            st.plotly_chart(fig_p, use_container_width=True)

with tab3:
    st.subheader("Live Online Dual Price Trajectories (λ_k & μ_g)")
    df_traj = load_csv("dual_trajectory.csv")
    if df_traj.empty:
        st.info("No dual trajectory data found yet.")
    else:
        fig_lam = px.line(df_traj, x="timestamp", y="mean_lambda", title="Capacity Shadow Price λ(t) Over October 2024 Stream")
        st.plotly_chart(fig_lam, use_container_width=True)
        mu_cols = [c for c in df_traj.columns if c.startswith("mu_")]
        if mu_cols:
            fig_mu = px.line(df_traj, x="timestamp", y=mu_cols, title="Per-Group Fairness Shadow Prices μ_g(t)")
            st.plotly_chart(fig_mu, use_container_width=True)

with tab4:
    st.subheader("Human-in-the-Loop Escalation Queue (LangGraph Interrupt Sandbox)")
    df_audit = load_audit_table(200)
    if df_audit.empty:
        st.info("No sandbox audit records found yet.")
    else:
        escalated = df_audit[df_audit["escalated"] == True].head(25)
        st.write(f"Showing top {len(escalated)} escalated proposals awaiting maintainer review:")
        for _, row in escalated.iterrows():
            with st.expander(f"[{row['repo']}#{row['number']}] {row['proposed_action']} | Harm={row['expected_harm']:.1f} | Assigned: {row['assigned_maintainer']}"):
                st.markdown(f"**Contributor Group:** `{row['contributor_group']}` | **Calibrated P(wrong):** `{row['p_wrong']:.2f}` | **λ:** `{row['lambda_used']:.2f}` | **μ:** `{row['mu_used']:.2f}`")
                st.markdown(f"**Decision Rationale:** {row['rationale']}")
                st.code(row["ai_disclosed_reply"], language="markdown")
                c1, c2, c3 = st.columns(3)
                c1.button("✅ Approve Action", key=f"app_{row['id']}")
                c2.button("✏️ Edit Label/Reply", key=f"edit_{row['id']}")
                c3.button("🚫 Reject & Keep Open", key=f"rej_{row['id']}")

with tab5:
    st.subheader("Accountability Audit Log & Contestability Appeals")
    df_app = load_appeals_table(300)
    if not df_app.empty:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Feedback / Appeal Events", len(df_app))
        rev_rate = 100.0 * df_app["decision_reversed"].mean()
        c2.metric("Appeal Reversal Success Rate", f"{rev_rate:.1f}%")
        mean_ttr = df_app["time_to_reversal_hours"].dropna().mean()
        c3.metric("Mean Time to Reversal (hours)", f"{mean_ttr:.2f} h")
        st.dataframe(df_app.head(100), use_container_width=True)
    else:
        st.info("No appeal/feedback records persisted yet.")
