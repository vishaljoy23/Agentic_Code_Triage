"""Exact OR-Tools CP-SAT ILP Benchmarks (Rolling-Horizon & Offline Hindsight) and PuLP LP Relaxation."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from ortools.sat.python import cp_model
import numpy as np
from scipy.optimize import linprog

from src.common.schemas import AgentProposal, EscalationDecision, MaintainerProfile
from src.m5_escalation_optimiser.harm_model import HarmEstimator


SCALE = 100  # Integer scaling factor for CP-SAT


def solve_window_ilp_cpsat(
    proposals: List[AgentProposal],
    maintainers: List[MaintainerProfile],
    harm_estimator: HarmEstimator,
    budget_minutes_by_maintainer: Dict[str, float],
    policy_name: str = "offline_opt",
    time_limit_seconds: float = 10.0,
    rubber_stamp_rate: Optional[float] = None,
) -> List[EscalationDecision]:
    """Solve the exact binary Generalized Assignment ILP via Google OR-Tools CP-SAT.

    Objective: max sum_{i, k} (h_i * e_ik) * x_ik
    Subject to:
      - sum_k x_ik <= 1 for all i
      - sum_i t_ik * x_ik <= C_k for all k
      - sum_k x_ik == 1 for hard safety rules (when budget permits)
    """
    model = cp_model.CpModel()
    n = len(proposals)
    k_list = maintainers
    m_count = len(k_list)

    x = {}
    harm_vals: List[Tuple[float, float, float]] = []
    hard_flags: List[bool] = []
    t_mat: List[List[float]] = []
    e_mat: List[List[float]] = []

    for i, p in enumerate(proposals):
        h_i, s_i, w_g = harm_estimator.expected_harm(p)
        harm_vals.append((h_i, s_i, w_g))
        hard_flags.append(harm_estimator.is_hard_rule(p))
        t_row: List[float] = []
        e_row: List[float] = []
        for k_idx, prof in enumerate(k_list):
            x[(i, k_idx)] = model.NewBoolVar(f"x_{i}_{k_idx}")
            t_row.append(harm_estimator.review_time_minutes(p, prof))
            e_row.append(
                harm_estimator.catch_probability(p, prof, rubber_stamp_rate=rubber_stamp_rate)
            )
        t_mat.append(t_row)
        e_mat.append(e_row)

    # Constraint 1: Each action reviewed by at most one maintainer
    for i in range(n):
        model.Add(sum(x[(i, k)] for k in range(m_count)) <= 1)

    # Constraint 2: Maintainer review hour budgets
    for k_idx, prof in enumerate(k_list):
        cap_scaled = int(round(budget_minutes_by_maintainer[prof.maintainer_id] * SCALE))
        model.Add(
            sum(int(round(t_mat[i][k_idx] * SCALE)) * x[(i, k_idx)] for i in range(n)) <= cap_scaled
        )

    # Objective: Maximize expected harm prevented + strong bonus for hard safety rules
    obj_terms = []
    for i in range(n):
        h_i = harm_vals[i][0]
        hard_bonus = 10000.0 if hard_flags[i] else 0.0
        for k_idx in range(m_count):
            coeff = int(round((h_i * e_mat[i][k_idx] + hard_bonus) * SCALE))
            obj_terms.append(coeff * x[(i, k_idx)])
    model.Maximize(sum(obj_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_seconds
    solver.parameters.num_search_workers = 4
    status = solver.Solve(model)

    decisions: List[EscalationDecision] = []
    solved = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)

    for i, p in enumerate(proposals):
        h_i, s_i, w_g = harm_vals[i]
        assigned_mid: Optional[str] = None
        alloc_min = 0.0
        if solved:
            for k_idx, prof in enumerate(k_list):
                if solver.Value(x[(i, k_idx)]) == 1:
                    assigned_mid = prof.maintainer_id
                    alloc_min = t_mat[i][k_idx]
                    break

        decisions.append(
            EscalationDecision(
                event_id=p.event_id,
                created_at=p.created_at,
                repo=p.repo,
                number=p.number,
                policy_name=policy_name,
                proposed_action=p.proposed_action,
                contributor_group=p.contributor_group,
                p_wrong=p.calibrated_p_wrong,
                severity=s_i,
                group_weight=w_g,
                expected_harm=h_i,
                hard_rule_triggered=hard_flags[i],
                escalated=assigned_mid is not None,
                assigned_maintainer=assigned_mid,
                review_minutes_allocated=alloc_min,
                rationale=f"CP-SAT {policy_name} optimal assignment",
                ground_truth_is_agent_wrong=p.ground_truth_is_agent_wrong,
            )
        )
    return decisions


def solve_rolling_horizon_ilp(
    proposals: List[AgentProposal],
    maintainers: List[MaintainerProfile],
    harm_estimator: HarmEstimator,
    total_budget_minutes: Dict[str, float],
    window_size: int = 120,
    rubber_stamp_rate: Optional[float] = None,
) -> List[EscalationDecision]:
    """Solve exact CP-SAT ILP sequentially over rolling windows with proportional budget allocation."""
    if not proposals:
        return []
    all_decisions: List[EscalationDecision] = []
    n = len(proposals)
    remaining = dict(total_budget_minutes)

    for start in range(0, n, window_size):
        chunk = proposals[start : start + window_size]
        frac = len(chunk) / max(1, n - start)
        chunk_budget = {mid: remaining[mid] * frac for mid in remaining}
        chunk_decisions = solve_window_ilp_cpsat(
            proposals=chunk,
            maintainers=maintainers,
            harm_estimator=harm_estimator,
            budget_minutes_by_maintainer=chunk_budget,
            policy_name="rolling_ilp",
            time_limit_seconds=5.0,
            rubber_stamp_rate=rubber_stamp_rate,
        )
        for d in chunk_decisions:
            if d.escalated and d.assigned_maintainer is not None:
                remaining[d.assigned_maintainer] = max(
                    0.0, remaining[d.assigned_maintainer] - d.review_minutes_allocated
                )
        all_decisions.extend(chunk_decisions)
    return all_decisions


def solve_lp_relaxation_dual_prices(
    proposals: List[AgentProposal],
    maintainers: List[MaintainerProfile],
    harm_estimator: HarmEstimator,
    budget_minutes_by_maintainer: Dict[str, float],
) -> Dict[str, float]:
    """Solve the continuous LP relaxation via HiGHS (SciPy) to extract exact shadow dual prices lambda_k."""
    n = len(proposals)
    m_count = len(maintainers)
    num_vars = n * m_count

    # Minimize -sum_{i,k} (h_i * e_ik) * x_ik
    c = np.zeros(num_vars, dtype=float)
    for i, p in enumerate(proposals):
        h_i, _, _ = harm_estimator.expected_harm(p)
        for k, prof in enumerate(maintainers):
            e_ik = harm_estimator.catch_probability(p, prof)
            c[i * m_count + k] = -(h_i * e_ik)

    # Inequality constraints A_ub x <= b_ub:
    # First n rows: sum_k x_ik <= 1
    # Next m_count rows: sum_i t_ik x_ik <= C_k
    a_ub = np.zeros((n + m_count, num_vars), dtype=float)
    b_ub = np.zeros(n + m_count, dtype=float)

    for i in range(n):
        a_ub[i, i * m_count : (i + 1) * m_count] = 1.0
        b_ub[i] = 1.0

    for k, prof in enumerate(maintainers):
        row_idx = n + k
        for i, p in enumerate(proposals):
            a_ub[row_idx, i * m_count + k] = harm_estimator.review_time_minutes(p, prof)
        b_ub[row_idx] = budget_minutes_by_maintainer[prof.maintainer_id]

    res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=(0.0, 1.0), method="highs")

    duals: Dict[str, float] = {}
    if res.success and res.ineqlin is not None and res.ineqlin.marginals is not None:
        for k, prof in enumerate(maintainers):
            # In minimization, marginal <= 0; negate to obtain positive shadow price of review minute
            duals[prof.maintainer_id] = max(0.0, float(-res.ineqlin.marginals[n + k]))
    else:
        for prof in maintainers:
            duals[prof.maintainer_id] = 0.0
    return duals
