"""Configurable demonstration thresholds."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd

from .zscore import Baseline


@dataclass
class SensorLimits:
    warning_low: Optional[float] = None
    warning_high: Optional[float] = None
    critical_low: Optional[float] = None
    critical_high: Optional[float] = None

    def validate(self) -> None:
        lows = [v for v in (self.critical_low, self.warning_low) if v is not None]
        highs = [v for v in (self.warning_high, self.critical_high) if v is not None]
        if lows != sorted(lows):
            raise ValueError("critical_low must be <= warning_low")
        if highs != sorted(highs):
            raise ValueError("warning_high must be <= critical_high")
        if lows and highs and max(lows) >= min(highs):
            raise ValueError("low limits must be below high limits")

    @property
    def is_empty(self) -> bool:
        return all(v is None for v in (
            self.warning_low, self.warning_high,
            self.critical_low, self.critical_high,
        ))


@dataclass
class FaultConfig:
    z_threshold: float = 3.0
    z_critical: float = 4.5
    sudden_change_z: float = 4.0
    contamination: float = 0.05
    train_fraction: float = 0.7
    min_samples: int = 10
    critical_sensor_count: int = 2
    baseline: str = "train"
    limits: Dict[str, SensorLimits] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.z_threshold > 0:
            raise ValueError("z_threshold must be > 0")
        if self.z_critical < self.z_threshold:
            raise ValueError("z_critical must be >= z_threshold")
        if not self.sudden_change_z > 0:
            raise ValueError("sudden_change_z must be > 0")
        if not (0 < self.contamination <= 0.5):
            raise ValueError("contamination must be in (0, 0.5]")
        if not (0 < self.train_fraction < 1):
            raise ValueError("train_fraction must be strictly between 0 and 1")
        if self.min_samples < 2:
            raise ValueError("min_samples must be >= 2")
        if self.critical_sensor_count < 1:
            raise ValueError("critical_sensor_count must be >= 1")
        if self.baseline not in ("train", "all"):
            raise ValueError("baseline must be 'train' or 'all'")
        for limits in self.limits.values():
            limits.validate()


def derive_demo_limits(
    baseline: Baseline,
    columns: Iterable[str],
    z_warning: float = 3.0,
    z_critical: float = 4.5,
) -> Dict[str, SensorLimits]:
    out: Dict[str, SensorLimits] = {}
    for col in columns:
        mu, sd = baseline.mean[col], baseline.std[col]
        if not (np.isfinite(mu) and np.isfinite(sd)) or sd <= 1e-12:
            out[col] = SensorLimits()
        else:
            out[col] = SensorLimits(
                mu - z_warning * sd,
                mu + z_warning * sd,
                mu - z_critical * sd,
                mu + z_critical * sd,
            )
    return out


def limit_levels(values: pd.Series, limits: SensorLimits) -> Tuple[pd.Series, pd.Series]:
    v = pd.to_numeric(values, errors="coerce")
    level = pd.Series(0, index=v.index, dtype=int)
    direction = pd.Series("", index=v.index, dtype=object)

    def mark(mask: pd.Series, lvl: int, direction_value: str) -> None:
        level[mask] = lvl
        direction[mask] = direction_value

    if limits.warning_high is not None:
        mark(v > limits.warning_high, 1, "high")
    if limits.warning_low is not None:
        mark(v < limits.warning_low, 1, "low")
    if limits.critical_high is not None:
        mark(v > limits.critical_high, 2, "high")
    if limits.critical_low is not None:
        mark(v < limits.critical_low, 2, "low")
    return level, direction
