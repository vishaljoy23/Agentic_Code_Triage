"""Script 06: Generate Publication-Ready Vector Figures (PDF/PNG) and LaTeX Tables for the AIES Paper."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.config import DATA_DIR, PROJECT_ROOT


RESULTS_DIR = DATA_DIR / "results"
FIG_DIR = PROJECT_ROOT / "paper" / "figures"
TAB_DIR = PROJECT_ROOT / "paper" / "tables"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

POLICY_LABELS = {
    "random": "Random",
    "fixed_threshold": "Fixed Threshold (HITL)",
    "greedy_harm": "Greedy-by-Harm",
    "primal_dual_no_fairness": "Primal-Dual (No Fairness)",
    "primal_dual_fair": "Primal-Dual Fair (Ours)",
    "rolling_ilp": "Rolling ILP (CP-SAT)",
    "offline_opt": "Offline Optimum (Oracle)",
}

POLICY_COLORS = {
    "random": "#9ca3af",
    "fixed_threshold": "#ef4444",
    "greedy_harm": "#f59e0b",
    "primal_dual_no_fairness": "#3b82f6",
    "primal_dual_fair": "#059669",
    "rolling_ilp": "#7c3aed",
    "offline_opt": "#111827",
}


def save_fig(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def generate_figures() -> None:
    df_exp3 = pd.read_csv(RESULTS_DIR / "exp3_policy_comparison.csv")
    df_exp1 = pd.read_csv(RESULTS_DIR / "exp1_detector_bias.csv")
    df_exp4 = pd.read_csv(RESULTS_DIR / "exp4_price_of_fairness.csv")
    df_exp5 = pd.read_csv(RESULTS_DIR / "exp5_automation_bias.csv")
    df_traj = pd.read_csv(RESULTS_DIR / "dual_trajectory.csv")
    with open(RESULTS_DIR / "exp2_calibration_report.json", "r", encoding="utf-8") as f:
        calib = json.load(f)

    # ------------------------------------------------------------------
    # Fig 2: Unreviewed Harm vs. Reviewer Budget % (RQ1)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    order = [
        "random",
        "fixed_threshold",
        "greedy_harm",
        "primal_dual_no_fairness",
        "primal_dual_fair",
        "rolling_ilp",
        "offline_opt",
    ]
    for pol in order:
        sub = df_exp3[df_exp3["policy"] == pol].groupby("budget_pct")["unreviewed_harm"].agg(["mean", "std"]).reset_index()
        ls = "--" if pol in ("offline_opt", "rolling_ilp") else "-"
        lw = 2.4 if pol == "primal_dual_fair" else 1.7
        ax.plot(
            sub["budget_pct"],
            sub["mean"],
            label=POLICY_LABELS[pol],
            color=POLICY_COLORS[pol],
            linestyle=ls,
            linewidth=lw,
            marker="o",
            markersize=4.5,
        )
        if sub["std"].fillna(0).max() > 0:
            ax.fill_between(
                sub["budget_pct"],
                sub["mean"] - sub["std"].fillna(0),
                sub["mean"] + sub["std"].fillna(0),
                color=POLICY_COLORS[pol],
                alpha=0.12,
            )
    ax.set_xlabel("Maintainer Review Budget (% of Total Stream Review Demand)")
    ax.set_ylabel("Realized Unreviewed Harm (Lower is Better)")
    ax.set_title("RQ1: Capacity-Aware Escalation Substantially Reduces Unreviewed Harm")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    save_fig(fig, "fig2_harm_vs_budget")

    # ------------------------------------------------------------------
    # Fig 3: Group Fairness & Wrongful Auto-Close Audit (RQ2)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5))
    groups = df_exp1["contributor_group"].tolist()
    short_labels = ["First-Time\nNative", "First-Time\nESL", "Returning\nNative", "Returning\nESL"]
    x = np.arange(len(groups))
    w = 0.26

    axes[0].bar(x - w, df_exp1["naive_slop_fpr"] * 100, width=w, label="Naive Slop Detector", color="#9ca3af")
    axes[0].bar(x, df_exp1["fixed_threshold_wrongful_close"] * 100, width=w, label="Fixed Threshold", color="#ef4444")
    axes[0].bar(x + w, df_exp1["primal_dual_fair_wrongful_close"] * 100, width=w, label="Primal-Dual Fair (Ours)", color="#059669")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels)
    axes[0].set_ylabel("Wrongful Auto-Close Rate (%)")
    axes[0].set_title("(a) Wrongful Closes on Genuine Submissions")
    axes[0].legend(frameon=False, fontsize=7.5)

    w2 = 0.34
    axes[1].bar(x - w2 / 2, df_exp1["fixed_threshold_miss_rate"] * 100, width=w2, label="Fixed Threshold", color="#ef4444")
    axes[1].bar(x + w2 / 2, df_exp1["primal_dual_fair_miss_rate"] * 100, width=w2, label="Primal-Dual Fair (Ours)", color="#059669")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_labels)
    axes[1].set_ylabel("Unreviewed Error Miss Rate $M_g$ (%)")
    axes[1].set_title("(b) Per-Group Miss Rates (20% Budget)")
    axes[1].legend(frameon=False, fontsize=7.5)

    plt.tight_layout()
    save_fig(fig, "fig3_group_fairness_gap")

    # ------------------------------------------------------------------
    # Fig 4: Price of Fairness Pareto Curve & Dual Price Dynamics (RQ3)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5))
    df_pof = df_exp4.sort_values("max_miss_gap")
    axes[0].plot(
        df_pof["max_miss_gap"] * 100,
        df_pof["price_of_fairness_pct"],
        color="#059669",
        marker="o",
        linewidth=2.0,
    )
    for _, row in df_pof.iterrows():
        axes[0].annotate(
            f"$\\varepsilon$={row['epsilon_label']}",
            (row["max_miss_gap"] * 100, row["price_of_fairness_pct"]),
            textcoords="offset points",
            xytext=(4, 5),
            fontsize=7.2,
        )
    axes[0].set_xlabel("Max Group Miss-Rate Disparity $\\max_g |M_g - M|$ (%)")
    axes[0].set_ylabel("Price of Fairness: Extra Harm (%)")
    axes[0].set_title("(a) Price of Fairness Pareto Frontier")

    t_idx = np.arange(len(df_traj))
    axes[1].plot(t_idx, df_traj["mean_lambda"], label="Capacity Price $\\bar{\\lambda}(t)$", color="#1d4ed8", linewidth=1.8)
    if "mu_first_time_esl" in df_traj.columns:
        axes[1].plot(t_idx, df_traj["mu_first_time_esl"], label="Fairness Price $\\mu_{\\text{FT-ESL}}(t)$", color="#dc2626", linewidth=1.8)
    if "mu_returning_native" in df_traj.columns:
        axes[1].plot(t_idx, df_traj["mu_returning_native"], label="Fairness Price $\\mu_{\\text{Ret-Nat}}(t)$", color="#6b7280", linestyle="--", linewidth=1.4)
    axes[1].set_xlabel("Streaming Timeline (Sampled Events, Oct 2024)")
    axes[1].set_ylabel("Shadow Dual Price")
    axes[1].set_title("(b) Live Online Dual Price Trajectories")
    axes[1].legend(frameon=False, fontsize=7.5)

    plt.tight_layout()
    save_fig(fig, "fig4_price_of_fairness")

    # ------------------------------------------------------------------
    # Fig 5: Calibration (ECE Before/After) & Automation Bias Sensitivity
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5))
    cal_keys = ["ALL", "first_time_native", "first_time_esl", "returning_native", "returning_esl"]
    cal_labels = ["Overall", "FT-Nat", "FT-ESL", "Ret-Nat", "Ret-ESL"]
    ece_raw = [calib[k]["ece_raw"] for k in cal_keys]
    ece_cal = [calib[k]["ece_cal"] for k in cal_keys]
    xc = np.arange(len(cal_keys))
    wc = 0.35
    axes[0].bar(xc - wc / 2, ece_raw, width=wc, label="Raw Verbalized Conf.", color="#f59e0b")
    axes[0].bar(xc + wc / 2, ece_cal, width=wc, label="Isotonic Calibrated", color="#2563eb")
    axes[0].set_xticks(xc)
    axes[0].set_xticklabels(cal_labels)
    axes[0].set_ylabel("Expected Calibration Error (ECE)")
    axes[0].set_title("(a) Per-Group Confidence Recalibration")
    axes[0].legend(frameon=False, fontsize=7.5)

    for aware, lbl, col in [(False, "Naive (Assumes Perfect Review)", "#ef4444"), (True, "Automation-Bias-Aware", "#059669")]:
        sub = df_exp5[df_exp5["automation_bias_aware"] == aware]
        axes[1].plot(sub["rubber_stamp_rate"] * 100, sub["harm_prevented_pct"], label=lbl, color=col, marker="s", linewidth=2.0)
    axes[1].set_xlabel("Reviewer Rubber-Stamping Rate $r_{\\text{rubber}}$ (%)")
    axes[1].set_ylabel("Realized Harm Prevented (%)")
    axes[1].set_title("(b) Robustness to Automation Bias")
    axes[1].legend(frameon=False, fontsize=7.5)

    plt.tight_layout()
    save_fig(fig, "fig5_calibration_and_automation_bias")
    print(f"Saved all publication figures to {FIG_DIR}")


def generate_latex_tables() -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    df_exp3 = pd.read_csv(RESULTS_DIR / "exp3_policy_comparison.csv")
    df_exp1 = pd.read_csv(RESULTS_DIR / "exp1_detector_bias.csv")

    # Table 1: Main Policy Comparison at 20% Reviewer Budget
    sub20 = df_exp3[df_exp3["budget_pct"] == 20]
    order = [
        "random",
        "fixed_threshold",
        "greedy_harm",
        "primal_dual_no_fairness",
        "primal_dual_fair",
        "rolling_ilp",
        "offline_opt",
    ]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Policy Comparison at 20\% Maintainer Review Budget (Mean across 5 Seeds, Oct 2024 Evaluation Stream).}",
        r"\label{tab:main_results}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"\textbf{Policy} & \textbf{Unrev. Harm} $\downarrow$ & \textbf{Prevented (\%)} $\uparrow$ & \textbf{Max Gap} $\downarrow$ & \textbf{Util. (\%)} & \textbf{Delay (m)} \\",
        r"\midrule",
    ]
    for pol in order:
        p = sub20[sub20["policy"] == pol]
        name = POLICY_LABELS[pol]
        if pol == "primal_dual_fair":
            name = r"\textbf{" + name + "}"
        lines.append(
            f"{name} & {p['unreviewed_harm'].mean():,.1f} & {p['harm_prevented_pct'].mean():.1f}\\% & "
            f"{p['max_miss_gap'].mean():.3f} & {p['budget_utilization_pct'].mean():.1f}\\% & {p['mean_delay_min'].mean():.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    (TAB_DIR / "tab1_main_results.tex").write_text("\n".join(lines), encoding="utf-8")

    # Table 2: Detector Bias Audit & Group Fairness
    lines2 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Group-Level Slop Detector Bias Audit and Wrongful Auto-Close Rates at 20\% Budget.}",
        r"\label{tab:bias_audit}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"\textbf{Contributor Group} & \textbf{Naive Slop FPR} & \textbf{Fixed Thresh. WCR} & \textbf{Ours WCR} & \textbf{Ours Miss $M_g$} \\",
        r"\midrule",
    ]
    pretty_g = {
        "first_time_native": "First-Time Native",
        "first_time_esl": "First-Time ESL",
        "returning_native": "Returning Native",
        "returning_esl": "Returning ESL",
    }
    for _, r in df_exp1.iterrows():
        lines2.append(
            f"{pretty_g[r['contributor_group']]} & {r['naive_slop_fpr']*100:.1f}\\% & "
            f"{r['fixed_threshold_wrongful_close']*100:.1f}\\% & {r['primal_dual_fair_wrongful_close']*100:.1f}\\% & "
            f"{r['primal_dual_fair_miss_rate']*100:.1f}\\% \\\\"
        )
    lines2.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    (TAB_DIR / "tab2_bias_audit.tex").write_text("\n".join(lines2), encoding="utf-8")
    print(f"Saved LaTeX tables to {TAB_DIR}")


if __name__ == "__main__":
    generate_figures()
    generate_latex_tables()
