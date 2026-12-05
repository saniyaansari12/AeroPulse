"""NORMAL / WARNING / CRITICAL classification for the demonstration."""
from __future__ import annotations

from enum import IntEnum

import numpy as np

from .thresholds import FaultConfig

DISCLAIMER = (
    "Educational prototype using SIMULATED data and DEMONSTRATION thresholds. "
    "Statistical anomalies are not confirmed mechanical faults, and these "
    "classifications are not an airworthiness or maintenance-release assessment."
)


class Severity(IntEnum):
    NORMAL = 0
    WARNING = 1
    CRITICAL = 2


def classify(max_abs_z: float, limit_level: int, n_flagged: int,
             config: FaultConfig, sudden: bool = False,
             if_flag: bool = False) -> Severity:
    z = 0.0 if max_abs_z is None or not np.isfinite(max_abs_z) else float(max_abs_z)
    if z >= config.z_critical or limit_level >= 2 or n_flagged >= config.critical_sensor_count:
        return Severity.CRITICAL
    if z >= config.z_threshold or limit_level >= 1 or sudden or if_flag:
        return Severity.WARNING
    return Severity.NORMAL


def describe_rules(config: FaultConfig) -> str:
    return (
        f"CRITICAL: |Z| >= {config.z_critical:g}, OR an absolute critical demonstration limit "
        f"is exceeded, OR {config.critical_sensor_count}+ sensors are abnormal at the same time.\n"
        f"WARNING: |Z| >= {config.z_threshold:g}, OR a warning-level limit is exceeded, OR a sudden "
        f"change (|Z of step| >= {config.sudden_change_z:g}) occurs, OR Isolation Forest flags the "
        f"observation.\nNORMAL: none of the above.\n{DISCLAIMER}"
    )
