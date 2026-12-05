"""Deterministic sensor-fault injections for the synthetic simulator demo."""
from __future__ import annotations

from typing import Literal

import pandas as pd

FaultMode = Literal["overheating", "excessive_vibration", "abnormal_pressure"]


def inject_demo_fault(
    frame: pd.DataFrame,
    mode: FaultMode,
    start_cycle: int,
    ramp_cycles: int = 12,
) -> pd.DataFrame:
    """Apply a ramped deviation to a simulated sensor trajectory.

    This is an explicit educational injection, not a physical engine model. The
    source guard prevents it from modifying NASA or other non-simulator data.
    """
    if "source" not in frame or not frame["source"].eq("simulated").all():
        raise ValueError("Demo fault injection is limited to simulated trajectories")
    if "cycle" not in frame or ramp_cycles < 1:
        raise ValueError("A cycle column and positive ramp_cycles are required")

    sensor, fractional_change = {
        "overheating": ("egt_c", 0.26),
        "excessive_vibration": ("vib_mms", 6.0),
        "abnormal_pressure": ("p3_kpa", -0.25),
    }.get(mode, (None, None))
    if sensor is None:
        raise ValueError(f"Unsupported demo fault mode: {mode}")
    if sensor not in frame:
        raise ValueError(f"Simulated trajectory is missing required sensor: {sensor}")

    out = frame.copy()
    progress = ((out["cycle"] - start_cycle + 1) / ramp_cycles).clip(0.0, 1.0)
    out[sensor] = out[sensor] * (1.0 + fractional_change * progress)
    return out