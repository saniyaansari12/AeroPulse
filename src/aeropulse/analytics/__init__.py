"""AeroPulse signal processing utilities."""

from .processing import (
    apply_power_correction,
    baseline_deviation,
    ewma,
    fit_power_exponents,
    process_engine_frame,
    rolling_mean,
)

__all__ = [
    "apply_power_correction",
    "baseline_deviation",
    "ewma",
    "fit_power_exponents",
    "process_engine_frame",
    "rolling_mean",
]
