"""Live-simulation helpers for the AeroPulse Streamlit page."""
from __future__ import annotations

from dataclasses import replace

import pandas as pd

from aeropulse.analytics.processing import process_engine_frame
from aeropulse.maintenance import FaultConfig, Severity, run_fault_detection
from aeropulse.simulator.engine import EngineConfig, simulate_engine
from aeropulse.simulator.sensors import DEFAULT_SENSORS


SCENARIOS = (
    "Healthy operation",
    "Gradual degradation",
    "Abnormal vibration",
    "Elevated temperature",
    "Changing power",
)


def build_engine_trajectory(engine_id: int, scenario: str, nominal_power: float,
                            power_variation: float, life_cycles: int = 180,
                            seed: int = 42) -> pd.DataFrame:
    """Create a page trajectory exclusively from the existing engine simulator."""
    sensors = DEFAULT_SENSORS
    degradation_shape = 2.5
    initial_wear = 0.0

    if scenario == "Gradual degradation":
        degradation_shape = 3.8
        initial_wear = 0.04
    elif scenario == "Abnormal vibration":
        vibration = next(sensor for sensor in DEFAULT_SENSORS if sensor.name == "vib_mms")
        sensors = tuple(
            replace(vibration, degradation_gain=3.2, noise_frac=0.10, degradation_shape=4.0)
            if sensor.name == "vib_mms" else sensor
            for sensor in DEFAULT_SENSORS
        )
        degradation_shape = 3.8
    elif scenario == "Elevated temperature":
        egt = next(sensor for sensor in DEFAULT_SENSORS if sensor.name == "egt_c")
        sensors = tuple(
            replace(egt, degradation_gain=0.28, noise_frac=0.008)
            if sensor.name == "egt_c" else sensor
            for sensor in DEFAULT_SENSORS
        )
        degradation_shape = 3.5
    elif scenario == "Changing power":
        power_variation = max(power_variation, 0.10)

    config = EngineConfig(
        engine_id=engine_id,
        life_cycles=life_cycles,
        nominal_power=nominal_power,
        degradation_shape=degradation_shape,
        initial_wear=initial_wear,
        power_variation=power_variation,
        noise_scale=1.0,
        seed=seed + engine_id * 100,
    )
    return simulate_engine(config, sensors=sensors)


def process_elapsed_prefix(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Apply Phase 3 processing once at least 30 elapsed cycles are available."""
    sensor_names = [sensor.name for sensor in DEFAULT_SENSORS]
    if len(frame) < 30:
        return frame.copy(), {}
    return process_engine_frame(
        frame,
        sensor_names,
        baseline_cycles=30,
        window=10,
    )


def classify_elapsed_prefix(frame: pd.DataFrame):
    """Run the existing Phase 4 detector on elapsed simulation rows."""
    if len(frame) < 30:
        return None
    report = run_fault_detection(
        frame,
        config=FaultConfig(baseline="all", min_samples=10),
        run_isolation=False,
    )
    if report.severities.empty:
        return Severity.NORMAL
    return Severity(int(report.severities.iloc[-1]))
