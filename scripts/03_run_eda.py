"""Script 03: Generate Component 2 Exploratory Data Analysis (EDA) figures and summary statistics."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.common.config import DATA_DIR


def main() -> None:
    parquet_path = DATA_DIR / "processed" / "gh_archive_oct2024.parquet"
    df = pd.read_parquet(parquet_path)
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    df["dow"] = df["created_at"].dt.day_name()
    df["hour"] = df["created_at"].dt.hour
    df["date"] = df["created_at"].dt.date
    df["body_words"] = df["body"].fillna("").apply(lambda s: len(str(s).split()))

    out_dir = DATA_DIR / "results" / "eda"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Day of week & Hour of day arrival patterns
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_counts = df["dow"].value_counts().reindex(dow_order, fill_value=0)
    colors_dow = ["#9ca3af"] * 5 + ["#2563eb", "#2563eb"]
    axes[0].bar([d[:3] for d in dow_order], dow_counts.values, color=colors_dow)
    axes[0].set_title("Events by Day of Week (UTC)")
    axes[0].set_ylabel("Event Count")

    hour_counts = df["hour"].value_counts().reindex(range(24), fill_value=0)
    colors_hr = ["#2563eb" if h in (13, 14, 15) else "#9ca3af" for h in range(24)]
    axes[1].bar(range(24), hour_counts.values, color=colors_hr)
    axes[1].set_title("Hourly Arrival Pattern (UTC Peak 13-15)")
    axes[1].set_xlabel("Hour (UTC)")

    daily_total = df.groupby("date").size()
    daily_slop = df[df["is_genuine_slop"]].groupby("date").size().reindex(daily_total.index, fill_value=0)
    axes[2].plot(range(len(daily_total)), daily_total.values, label="All Events", color="#1f2937", linewidth=2)
    axes[2].bar(range(len(daily_slop)), daily_slop.values, label="Hacktoberfest Slop Bursts", color="#dc2626", alpha=0.65)
    axes[2].set_title("Oct 2024 Daily Stream & Slop Bursts")
    axes[2].set_xlabel("Day of October 2024")
    axes[2].legend(frameon=False, fontsize=8)

    plt.tight_layout()
    fig.savefig(out_dir / "eda_stream_patterns.png", dpi=200)
    plt.close(fig)

    summary = {
        "total_events": int(len(df)),
        "issues_count": int((df["event_type"] == "IssuesEvent").sum()),
        "pr_count": int((df["event_type"] == "PullRequestEvent").sum()),
        "genuine_slop_count": int(df["is_genuine_slop"].sum()),
        "esl_proxy_share": float(df["is_esl_proxy"].mean()),
        "median_body_words": float(df["body_words"].median()),
        "p90_body_words": float(df["body_words"].quantile(0.90)),
        "p99_body_words": float(df["body_words"].quantile(0.99)),
    }
    with open(out_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("EDA Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
