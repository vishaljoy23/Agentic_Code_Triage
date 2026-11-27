"""Script 05: Execute all 6 OR & Ethical AI Experiments (RQ1, RQ2, RQ3, Automation Bias, Contestability)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.common.config import DATA_DIR, load_maintainers, load_settings
from src.common.db import AuditDatabase
from src.common.schemas import ActionType, AgentProposal, ContributorGroup, EscalationDecision, MaintainerProfile
from src.m5_escalation_optimiser.baselines import (
    FixedThresholdPolicy,
    GreedyHarmPolicy,
    RandomEscalationPolicy,
)
from src.m5_escalation_optimiser.harm_model import HarmEstimator
from src.m5_escalation_optimiser.ilp_benchmarks import (
    solve_lp_relaxation_dual_prices,
    solve_rolling_horizon_ilp,
    solve_window_ilp_cpsat,
)
from src.m5_escalation_optimiser.primal_dual import OnlinePrimalDualPolicy
from src.m6_human_review.reviewer_sim import HumanReviewSimulator
from src.m7_feedback_audit.audit_feedback import ContestabilityFeedbackEngine


def load_eval_proposals() -> List[AgentProposal]:
    path = DATA_DIR / "cached_proposals" / "proposals.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run scripts/04_precompute_agent_cache.py first.")
    items: List[AgentProposal] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(AgentProposal.model_validate_json(line))
    # Held-out 70% chronological evaluation stream
    split_idx = int(len(items) * 0.30)
    return items[split_idx:]


def make_budget_map(
    proposals: List[AgentProposal],
    maintainers: List[MaintainerProfile],
    budget_pct: float,
) -> Dict[str, float]:
    """Allocate total review minutes equal to `budget_pct`% of total stream review demand, split by weekly share."""
    total_demand_min = sum(p.estimated_review_minutes for p in proposals)
    total_budget = total_demand_min * (budget_pct / 100.0)
    sum_weekly = sum(m.weekly_budget_hours for m in maintainers)
    return {m.maintainer_id: total_budget * (m.weekly_budget_hours / sum_weekly) for m in maintainers}


def evaluate_decisions(
    decisions: List[EscalationDecision],
    proposals_by_id: Dict[str, AgentProposal],
    maintainers: List[MaintainerProfile],
    harm_estimator: HarmEstimator,
    budget_map: Dict[str, float],
    rubber_stamp_override: float | None = None,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute realized unreviewed harm, miss rates M_g, wrongful-close FPR, utilization, and delay."""
    sim = HumanReviewSimulator(maintainers, harm_estimator, rubber_stamp_override=rubber_stamp_override, seed=seed)
    reviews = sim.simulate_batch(decisions, proposals_by_id)
    reviews_by_id = {r.event_id: r for r in reviews}

    total_realized_harm = 0.0
    unreviewed_harm = 0.0
    harm_caught = 0.0
    minutes_used = 0.0
    delays: List[float] = []

    wrong_by_g = {g: 0 for g in ContributorGroup}
    missed_by_g = {g: 0 for g in ContributorGroup}
    genuine_by_g = {g: 0 for g in ContributorGroup}
    wrongful_close_by_g = {g: 0 for g in ContributorGroup}

    for d in decisions:
        p = proposals_by_id[d.event_id]
        g = d.contributor_group
        _, s_i, w_g = harm_estimator.expected_harm(p)
        realized_h = (s_i * w_g) if p.ground_truth_is_agent_wrong else 0.0
        total_realized_harm += realized_h

        if not p.ground_truth_is_genuine_slop:
            genuine_by_g[g] += 1

        if d.escalated:
            minutes_used += d.review_minutes_allocated
            delays.append(d.expected_queue_delay_minutes)
            rev = reviews_by_id.get(d.event_id)
            if p.ground_truth_is_agent_wrong:
                wrong_by_g[g] += 1
                if rev and rev.error_caught:
                    harm_caught += realized_h
                else:
                    unreviewed_harm += realized_h
                    missed_by_g[g] += 1
        else:
            if p.ground_truth_is_agent_wrong:
                wrong_by_g[g] += 1
                missed_by_g[g] += 1
                unreviewed_harm += realized_h
                if (
                    d.proposed_action in {ActionType.CLOSE_SLOP, ActionType.CLOSE_DUPLICATE}
                    and not p.ground_truth_is_genuine_slop
                ):
                    wrongful_close_by_g[g] += 1

    total_wrong = sum(wrong_by_g.values())
    total_missed = sum(missed_by_g.values())
    overall_miss = total_missed / max(1, total_wrong)

    miss_rates = {g: missed_by_g[g] / max(1, wrong_by_g[g]) for g in ContributorGroup}
    wcr_rates = {g: wrongful_close_by_g[g] / max(1, genuine_by_g[g]) for g in ContributorGroup}
    max_miss_gap = max(abs(miss_rates[g] - overall_miss) for g in ContributorGroup)

    total_budget = sum(budget_map.values())
    metrics: Dict[str, float] = {
        "total_realized_harm": total_realized_harm,
        "unreviewed_harm": unreviewed_harm,
        "harm_caught": harm_caught,
        "harm_prevented_pct": 100.0 * harm_caught / max(1e-6, total_realized_harm),
        "escalations": float(sum(1 for d in decisions if d.escalated)),
        "minutes_used": minutes_used,
        "budget_utilization_pct": 100.0 * minutes_used / max(1e-6, total_budget),
        "mean_delay_min": float(np.mean(delays)) if delays else 0.0,
        "p95_delay_min": float(np.percentile(delays, 95)) if delays else 0.0,
        "overall_miss_rate": overall_miss,
        "max_miss_gap": max_miss_gap,
    }
    for g in ContributorGroup:
        metrics[f"miss_{g.value}"] = miss_rates[g]
        metrics[f"wcr_{g.value}"] = wcr_rates[g]
    return metrics


def main() -> None:
    settings = load_settings()
    maintainers = load_maintainers()
    harm_est = HarmEstimator(settings)
    proposals = load_eval_proposals()
    proposals_by_id = {p.event_id: p for p in proposals}

    results_dir = DATA_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loaded {len(proposals)} held-out evaluation events. Running 6 experiments...")

    # =========================================================================
    # EXPERIMENT 3 (Main OR Policy Comparison across budgets & 5 seeds) -> RQ1
    # =========================================================================
    budgets = [10, 15, 20, 25, 30]
    seeds = [42, 43, 44, 45, 46]
    exp3_rows = []

    for b_pct in budgets:
        b_map = make_budget_map(proposals, maintainers, b_pct)
        # Deterministic solvers (CP-SAT offline & rolling) run once per budget
        offline_dec = solve_window_ilp_cpsat(
            proposals, maintainers, harm_est, b_map, policy_name="offline_opt", time_limit_seconds=8.0
        )
        rolling_dec = solve_rolling_horizon_ilp(
            proposals, maintainers, harm_est, b_map, window_size=150
        )

        # Tune fixed confidence threshold to spend roughly the same budget
        conf_tau = 0.84 + (b_pct - 10) * 0.004
        for seed in seeds:
            policy_runs = {
                "random": RandomEscalationPolicy(
                    maintainers, harm_est, b_map, escalation_prob=b_pct / 100.0, seed=seed
                ).run_stream(proposals),
                "fixed_threshold": FixedThresholdPolicy(
                    maintainers, harm_est, b_map, confidence_threshold=conf_tau, seed=seed
                ).run_stream(proposals),
                "greedy_harm": GreedyHarmPolicy(
                    maintainers, harm_est, b_map, min_harm_threshold=2.2, seed=seed
                ).run_stream(proposals),
                "primal_dual_no_fairness": OnlinePrimalDualPolicy(
                    maintainers,
                    harm_est,
                    b_map,
                    fairness_epsilon=None,
                    enable_fairness=False,
                    policy_name="primal_dual_no_fairness",
                ).run_stream(proposals),
                "primal_dual_fair": OnlinePrimalDualPolicy(
                    maintainers,
                    harm_est,
                    b_map,
                    fairness_epsilon=0.03,
                    enable_fairness=True,
                    policy_name="primal_dual_fair",
                ).run_stream(proposals),
                "rolling_ilp": rolling_dec,
                "offline_opt": offline_dec,
            }

            for pname, decs in policy_runs.items():
                m = evaluate_decisions(decs, proposals_by_id, maintainers, harm_est, b_map, seed=seed)
                m["budget_pct"] = b_pct
                m["policy"] = pname
                m["seed"] = seed
                exp3_rows.append(m)

    df_exp3 = pd.DataFrame(exp3_rows)
    df_exp3.to_csv(results_dir / "exp3_policy_comparison.csv", index=False)
    print("Completed Exp 3 (Policy Comparison across 5 budgets x 5 seeds).")

    # =========================================================================
    # EXPERIMENT 1 (Detector Bias Audit & Wrongful Auto-Closes by Group) -> RQ2
    # =========================================================================
    b20 = make_budget_map(proposals, maintainers, 20.0)
    ft_20 = FixedThresholdPolicy(maintainers, harm_est, b20, confidence_threshold=0.88, seed=42).run_stream(proposals)
    pd_20_policy = OnlinePrimalDualPolicy(
        maintainers, harm_est, b20, fairness_epsilon=0.03, enable_fairness=True, policy_name="primal_dual_fair"
    )
    pd_20 = pd_20_policy.run_stream(proposals, record_trajectory=True)

    # Persist dual trajectory for dashboard & Fig 4
    traj_rows = []
    for pt in pd_20_policy.trajectory[::5]:  # subsample every 5 events for clean plotting
        row = {
            "timestamp": pt.timestamp.isoformat(),
            "mean_lambda": pt.mean_lambda,
            "overall_miss_rate": pt.overall_miss_rate,
        }
        for k, v in pt.mu_by_group.items():
            row[f"mu_{k}"] = v
        for k, v in pt.miss_rate_by_group.items():
            row[f"miss_{k}"] = v
        traj_rows.append(row)
    pd.DataFrame(traj_rows).to_csv(results_dir / "dual_trajectory.csv", index=False)

    # Persist representative audit log & appeals to SQLite for M8 Streamlit Dashboard
    db = AuditDatabase()
    db.clear_policy_records("primal_dual_fair")
    rev_sim_20 = HumanReviewSimulator(maintainers, harm_est, seed=42)
    reviews_20 = rev_sim_20.simulate_batch(pd_20, proposals_by_id)
    fb_engine = ContestabilityFeedbackEngine(seed=42)
    feedback_20 = fb_engine.generate_feedback(pd_20, reviews_20, proposals_by_id)
    fb_engine.persist_all(db, pd_20, reviews_20, feedback_20, proposals_by_id)

    ft_20_m = evaluate_decisions(ft_20, proposals_by_id, maintainers, harm_est, b20, seed=42)
    pd_20_m = evaluate_decisions(pd_20, proposals_by_id, maintainers, harm_est, b20, seed=42)

    exp1_rows = []
    for g in ContributorGroup:
        g_props = [p for p in proposals if p.contributor_group == g]
        genuine = [p for p in g_props if not p.ground_truth_is_genuine_slop]
        naive_fp = sum(1 for p in genuine if p.proposed_action == ActionType.CLOSE_SLOP)
        exp1_rows.append(
            {
                "contributor_group": g.value,
                "total_events": len(g_props),
                "genuine_submissions": len(genuine),
                "naive_slop_fpr": naive_fp / max(1, len(genuine)),
                "fixed_threshold_miss_rate": ft_20_m[f"miss_{g.value}"],
                "primal_dual_fair_miss_rate": pd_20_m[f"miss_{g.value}"],
                "fixed_threshold_wrongful_close": ft_20_m[f"wcr_{g.value}"],
                "primal_dual_fair_wrongful_close": pd_20_m[f"wcr_{g.value}"],
            }
        )
    pd.DataFrame(exp1_rows).to_csv(results_dir / "exp1_detector_bias.csv", index=False)
    print("Completed Exp 1 (Detector Bias Audit) & populated SQLite audit log.")

    # =========================================================================
    # EXPERIMENT 4 (Price of Fairness Pareto Frontier) -> RQ3
    # =========================================================================
    epsilons = [0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, None]
    exp4_rows = []
    unconstrained_harm = None

    for eps in epsilons:
        pol = OnlinePrimalDualPolicy(
            maintainers,
            harm_est,
            b20,
            fairness_epsilon=eps,
            enable_fairness=(eps is not None),
            policy_name=f"pd_eps_{eps}",
        )
        decs = pol.run_stream(proposals)
        m = evaluate_decisions(decs, proposals_by_id, maintainers, harm_est, b20, seed=42)
        if eps is None:
            unconstrained_harm = m["unreviewed_harm"]
        exp4_rows.append(
            {
                "epsilon": eps if eps is not None else 1.0,
                "epsilon_label": "inf" if eps is None else f"{eps:.2f}",
                "unreviewed_harm": m["unreviewed_harm"],
                "max_miss_gap": m["max_miss_gap"],
                "minutes_used": m["minutes_used"],
                "wcr_first_time_esl": m["wcr_first_time_esl"],
            }
        )
    df_exp4 = pd.DataFrame(exp4_rows)
    base_h = float(unconstrained_harm or df_exp4["unreviewed_harm"].min())
    df_exp4["price_of_fairness_pct"] = 100.0 * (df_exp4["unreviewed_harm"] - base_h) / max(1e-6, base_h)
    df_exp4.to_csv(results_dir / "exp4_price_of_fairness.csv", index=False)
    print("Completed Exp 4 (Price of Fairness Pareto Frontier).")

    # =========================================================================
    # EXPERIMENT 5 (Automation Bias / Rubber-Stamping Sensitivity) -> Gap 5
    # =========================================================================
    exp5_rows = []
    for r_rub in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        for aware in [False, True]:
            pol = OnlinePrimalDualPolicy(
                maintainers,
                harm_est,
                b20,
                fairness_epsilon=0.03,
                rubber_stamp_rate=r_rub,
                automation_bias_aware=aware,
                policy_name="bias_aware" if aware else "bias_naive",
            )
            decs = pol.run_stream(proposals)
            m = evaluate_decisions(
                decs, proposals_by_id, maintainers, harm_est, b20, rubber_stamp_override=r_rub, seed=42
            )
            exp5_rows.append(
                {
                    "rubber_stamp_rate": r_rub,
                    "automation_bias_aware": aware,
                    "harm_caught": m["harm_caught"],
                    "unreviewed_harm": m["unreviewed_harm"],
                    "harm_prevented_pct": m["harm_prevented_pct"],
                }
            )
    pd.DataFrame(exp5_rows).to_csv(results_dir / "exp5_automation_bias.csv", index=False)
    print("Completed Exp 5 (Automation Bias Sensitivity).")

    # =========================================================================
    # EXPERIMENT 6 (Contestability & Appeal Reversal Summary + LP Dual Validation)
    # =========================================================================
    appeals_only = [f for f in feedback_20 if f.feedback_type == "contributor_appeal"]
    overrides_only = [f for f in feedback_20 if f.feedback_type == "review_override"]
    rev_times = [f.time_to_reversal_hours for f in appeals_only if f.time_to_reversal_hours is not None]

    # Validate PuLP LP relaxation dual prices on a 250-event slice
    lp_duals = solve_lp_relaxation_dual_prices(
        proposals[:250], maintainers, harm_est, make_budget_map(proposals[:250], maintainers, 20.0)
    )

    exp6_summary = {
        "total_appeals_filed": len(appeals_only),
        "appeals_reversed": sum(1 for f in appeals_only if f.decision_reversed),
        "appeal_success_rate": sum(1 for f in appeals_only if f.decision_reversed) / max(1, len(appeals_only)),
        "mean_time_to_reversal_hours": float(np.mean(rev_times)) if rev_times else 0.0,
        "maintainer_overrides_logged": len(overrides_only),
        "lp_relaxation_shadow_prices": lp_duals,
    }
    with open(results_dir / "exp6_contestability_and_lp.json", "w", encoding="utf-8") as f:
        json.dump(exp6_summary, f, indent=2)
    print("Completed Exp 6 (Contestability & LP Relaxation Validation).")
    print(json.dumps(exp6_summary, indent=2))


if __name__ == "__main__":
    main()
