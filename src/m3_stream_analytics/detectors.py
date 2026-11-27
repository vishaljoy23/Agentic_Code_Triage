"""Streaming Burst (EWMA + Rolling Z-Score) and Agent Drift (Page-Hinkley) Detectors."""

from __future__ import annotations

from collections import deque
import math
from typing import Deque, Tuple


class EWMABurstDetector:
    """Detects arrival rate surges (e.g., Hacktoberfest spam waves) using EWMA & rolling z-score."""

    def __init__(
        self,
        alpha: float = 0.25,
        z_threshold: float = 2.5,
        window_size: int = 24,
        min_samples: int = 6,
    ) -> None:
        self.alpha = alpha
        self.z_threshold = z_threshold
        self.window_size = window_size
        self.min_samples = min_samples
        self.history: Deque[float] = deque(maxlen=window_size)
        self.ewma: float | None = None

    def update(self, hourly_count: float) -> Tuple[bool, float]:
        """Update with a new hourly arrival count; returns (burst_detected, z_score)."""
        if self.ewma is None:
            self.ewma = float(hourly_count)
        else:
            self.ewma = self.alpha * float(hourly_count) + (1.0 - self.alpha) * self.ewma

        if len(self.history) < self.min_samples:
            self.history.append(float(hourly_count))
            return False, 0.0

        mean = sum(self.history) / len(self.history)
        var = sum((x - mean) ** 2 for x in self.history) / max(1, len(self.history) - 1)
        std = math.sqrt(var)
        z_score = (float(hourly_count) - mean) / max(std, 1e-6)
        self.history.append(float(hourly_count))
        return z_score > self.z_threshold, float(z_score)


class PageHinkleyDriftDetector:
    """Detects upward drift in agent error rate, triggering online confidence recalibration."""

    def __init__(
        self,
        delta: float = 0.005,
        threshold_lambda: float = 15.0,
        min_instances: int = 30,
    ) -> None:
        self.delta = delta
        self.threshold_lambda = threshold_lambda
        self.min_instances = min_instances
        self.n = 0
        self.mean = 0.0
        self.cum_sum = 0.0
        self.min_cum_sum = 0.0

    def reset(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.cum_sum = 0.0
        self.min_cum_sum = 0.0

    def update(self, error_value: float) -> Tuple[bool, float]:
        """Update with error indicator (0.0 or 1.0); returns (drift_detected, statistic)."""
        self.n += 1
        self.mean += (error_value - self.mean) / self.n
        self.cum_sum += error_value - self.mean - self.delta
        self.min_cum_sum = min(self.min_cum_sum, self.cum_sum)
        stat = self.cum_sum - self.min_cum_sum

        if self.n >= self.min_instances and stat > self.threshold_lambda:
            self.reset()
            return True, float(stat)
        return False, float(stat)
