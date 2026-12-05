"""AeroPulse Phase 4: intelligent engine fault detection (educational prototype)."""

from .detector import FaultReport, run_fault_detection
from .history import FaultHistory
from .isolation import run_isolation_forest
from .schema import ChannelSpec, find_time_column, resolve_channels
from .severity import DISCLAIMER, Severity, classify
from .thresholds import FaultConfig, SensorLimits
from .zscore import detect_zscore_anomalies, explain_zscore

__all__ = [
    "FaultReport", "run_fault_detection", "FaultHistory", "run_isolation_forest",
    "ChannelSpec", "find_time_column", "resolve_channels", "DISCLAIMER", "Severity",
    "classify", "FaultConfig", "SensorLimits", "detect_zscore_anomalies", "explain_zscore",
]
