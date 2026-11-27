"""Script 04: Run M4 LangGraph Agentic Triage over enriched events, fit Isotonic Calibrator, and cache proposals."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import pandas as pd

from src.common.config import DATA_DIR, get_env, load_settings
from src.common.schemas import AgentProposal, EnrichedEvent
from src.m4_agentic_triage.calibration import ConfidenceCalibrator, compute_calibration_report
from src.m4_agentic_triage.graph import AgenticTriageWorkflow


def main() -> None:
    settings = load_settings()
    enriched_path = DATA_DIR / "processed" / "enriched_events.jsonl"
    if not enriched_path.exists():
        raise FileNotFoundError(f"Missing {enriched_path}. Run scripts/02_build_context_cache.py first.")

    events: List[EnrichedEvent] = []
    with open(enriched_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                events.append(EnrichedEvent.model_validate_json(line))

    # Enable live Gemini API if GEMINI_API_KEY is configured and user opts in via LIVE_GEMINI=1
    use_live = get_env("LIVE_GEMINI", "0") == "1"
    workflow = AgenticTriageWorkflow(
        use_live_gemini=use_live,
        slop_threshold=float(settings["agent"]["slop_score_threshold"]),
        duplicate_threshold=float(settings["agent"]["duplicate_similarity_threshold"]),
    )

    print(f"Running M4 LangGraph workflow on {len(events)} events (use_live_gemini={use_live})...")
    raw_proposals: List[AgentProposal] = [workflow.run_event(ev) for ev in events]

    # Split 30% chronologically as initial historical calibration set, 70% as evaluation stream
    split_idx = int(len(raw_proposals) * 0.30)
    cal_train = raw_proposals[:split_idx]
    eval_stream = raw_proposals[split_idx:]

    calibrator = ConfidenceCalibrator(group_aware=True).fit(cal_train)
    calibrated_all = calibrator.recalibrate_proposals(raw_proposals)
    calibrated_eval = calibrated_all[split_idx:]

    calib_report = compute_calibration_report(calibrated_eval)
    print("Held-out Calibration Report (ECE & Brier before vs. after Isotonic Calibration):")
    print(json.dumps(calib_report, indent=2))

    cache_dir = DATA_DIR / "cached_proposals"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = cache_dir / "proposals.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for p in calibrated_all:
            f.write(p.model_dump_json() + "\n")

    results_dir = DATA_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "exp2_calibration_report.json", "w", encoding="utf-8") as f:
        json.dump(calib_report, f, indent=2)

    print(f"Cached {len(calibrated_all)} calibrated AgentProposals to {out_jsonl}")


if __name__ == "__main__":
    main()
