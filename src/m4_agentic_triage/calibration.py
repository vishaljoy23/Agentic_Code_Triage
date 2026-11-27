"""Confidence Elicitation, Isotonic Recalibration, and Per-Group Calibration Diagnostics (ECE / Brier)."""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

from src.common.schemas import AgentProposal, ContributorGroup


def compute_ece(y_true_wrong: np.ndarray, p_wrong: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over probability of error."""
    if len(y_true_wrong) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_wrong)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (p_wrong >= lo) & (p_wrong <= hi)
        else:
            mask = (p_wrong >= lo) & (p_wrong < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        avg_pred = float(np.mean(p_wrong[mask]))
        avg_true = float(np.mean(y_true_wrong[mask]))
        ece += (count / n) * abs(avg_pred - avg_true)
    return float(ece)


def compute_calibration_report(
    proposals: List[AgentProposal],
) -> Dict[str, Dict[str, float]]:
    """Compute overall and per-group ECE and Brier scores before vs. after isotonic calibration."""
    report: Dict[str, Dict[str, float]] = {}

    def _eval_subset(subset: List[AgentProposal]) -> Dict[str, float]:
        if not subset:
            return {"n": 0, "ece_raw": 0.0, "ece_cal": 0.0, "brier_raw": 0.0, "brier_cal": 0.0}
        y_wrong = np.array([1.0 if p.ground_truth_is_agent_wrong else 0.0 for p in subset])
        p_raw = np.clip(np.array([1.0 - p.verbalized_confidence for p in subset]), 0.0, 1.0)
        p_cal = np.clip(np.array([p.calibrated_p_wrong for p in subset]), 0.0, 1.0)
        return {
            "n": len(subset),
            "error_rate": float(np.mean(y_wrong)),
            "mean_p_raw": float(np.mean(p_raw)),
            "mean_p_cal": float(np.mean(p_cal)),
            "ece_raw": compute_ece(y_wrong, p_raw),
            "ece_cal": compute_ece(y_wrong, p_cal),
            "brier_raw": float(brier_score_loss(y_wrong, p_raw)),
            "brier_cal": float(brier_score_loss(y_wrong, p_cal)),
        }

    report["ALL"] = _eval_subset(proposals)
    for g in ContributorGroup:
        sub = [p for p in proposals if p.contributor_group == g]
        report[g.value] = _eval_subset(sub)
    return report


class ConfidenceCalibrator:
    """Recalibrates raw verbalized + sampling-consistency confidence into calibrated P(wrong) via Isotonic Regression."""

    def __init__(self, group_aware: bool = True) -> None:
        self.group_aware = group_aware
        self.global_iso = IsotonicRegression(y_min=0.01, y_max=0.98, out_of_bounds="clip")
        self.group_isos: Dict[ContributorGroup, IsotonicRegression] = {}
        self.is_fitted = False

    @staticmethod
    def _hybrid_uncertainty(verbalized_conf: float, consistency_conf: float, slop_score: float) -> float:
        """Combine verbalized confidence and sampling consistency (Xiong et al., 2024)."""
        hybrid_conf = 0.45 * verbalized_conf + 0.55 * consistency_conf
        # Elevated slop scores near decision boundary carry higher error uncertainty
        boundary_uncertainty = 0.12 * (1.0 - abs(slop_score - 0.55) * 2.0)
        return float(np.clip((1.0 - hybrid_conf) + max(0.0, boundary_uncertainty), 0.01, 0.99))

    def fit(self, proposals: Iterable[AgentProposal]) -> "ConfidenceCalibrator":
        items = list(proposals)
        if len(items) < 20:
            return self

        x_all = np.array(
            [
                self._hybrid_uncertainty(p.verbalized_confidence, p.consistency_confidence, p.slop_detector_score)
                for p in items
            ]
        )
        y_all = np.array([1.0 if p.ground_truth_is_agent_wrong else 0.0 for p in items])
        self.global_iso.fit(x_all, y_all)

        if self.group_aware:
            for g in ContributorGroup:
                sub = [p for p in items if p.contributor_group == g]
                if len(sub) >= 25:
                    xg = np.array(
                        [
                            self._hybrid_uncertainty(
                                p.verbalized_confidence, p.consistency_confidence, p.slop_detector_score
                            )
                            for p in sub
                        ]
                    )
                    yg = np.array([1.0 if p.ground_truth_is_agent_wrong else 0.0 for p in sub])
                    iso_g = IsotonicRegression(y_min=0.01, y_max=0.98, out_of_bounds="clip")
                    iso_g.fit(xg, yg)
                    self.group_isos[g] = iso_g

        self.is_fitted = True
        return self

    def predict_p_wrong(
        self,
        verbalized_conf: float,
        consistency_conf: float,
        slop_score: float,
        group: ContributorGroup,
    ) -> float:
        raw_u = self._hybrid_uncertainty(verbalized_conf, consistency_conf, slop_score)
        if not self.is_fitted:
            return raw_u
        if self.group_aware and group in self.group_isos:
            return float(self.group_isos[group].predict([raw_u])[0])
        return float(self.global_iso.predict([raw_u])[0])

    def recalibrate_proposals(self, proposals: List[AgentProposal]) -> List[AgentProposal]:
        out: List[AgentProposal] = []
        for p in proposals:
            p_cal = self.predict_p_wrong(
                p.verbalized_confidence,
                p.consistency_confidence,
                p.slop_detector_score,
                p.contributor_group,
            )
            out.append(p.model_copy(update={"calibrated_p_wrong": round(p_cal, 4)}))
        return out
