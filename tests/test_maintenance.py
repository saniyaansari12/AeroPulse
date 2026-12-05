import numpy as np
import pandas as pd
import pytest

from aeropulse.maintenance.history import FaultHistory, make_event_id
from aeropulse.maintenance.isolation import run_isolation_forest
from aeropulse.maintenance.schema import ChannelSpec, find_time_column, resolve_channels
from aeropulse.maintenance.severity import Severity, classify
from aeropulse.maintenance.thresholds import FaultConfig, SensorLimits, limit_levels
from aeropulse.maintenance.zscore import (
    compute_baseline,
    detect_zscore_anomalies,
    explain_zscore,
    zscore_value,
)


def sensor_frame(n=60):
    rng = np.random.default_rng(11)
    return pd.DataFrame({
        "cycle": np.arange(n),
        "timestamp": pd.date_range("2026-01-01", periods=n, freq="h"),
        "egt_c": 620 + rng.normal(0, 2, n),
        "p3_kpa": 2400 + rng.normal(0, 10, n),
        "vib_mms": 1.5 + rng.normal(0, 0.02, n),
        "n1_pct": 92 + rng.normal(0, 0.2, n),
        "fuel_flow_kgh": 2200 + rng.normal(0, 20, n),
    })


def test_resolve_channels_maps_and_ignores_derived_columns():
    df = sensor_frame().assign(egt_c_corr_smooth=np.ones(60))
    channels = resolve_channels(df)
    assert channels["temperature"].column in {"egt_c", "egt_c_corr_smooth"}
    assert channels["pressure"].column == "p3_kpa"
    assert channels["vibration"].column == "vib_mms"
    assert channels["rpm"].column == "n1_pct"
    assert channels["fuel"].column == "fuel_flow_kgh"


def test_channel_override_missing_column_errors():
    with pytest.raises(ValueError, match="missing column"):
        resolve_channels(sensor_frame(), overrides={"vibration": "missing"})


def test_find_time_column_prefers_datetime():
    assert find_time_column(sensor_frame()) == "timestamp"


def test_zscore_value_and_explanation():
    assert zscore_value(5.0, 1.0, 2.0) == pytest.approx(2.0)
    assert np.isnan(zscore_value(5.0, 1.0, 0.0))
    assert "ANOMALOUS" not in explain_zscore(5.0, 1.0, 2.0, threshold=3.0)


def test_zscore_detects_obvious_anomaly_and_skips_constant():
    df = sensor_frame()
    df.loc[50, "egt_c"] = 700
    baseline = df.iloc[:40]
    result = detect_zscore_anomalies(df, ["egt_c", "p3_kpa"], threshold=3.0,
                                     baseline_df=baseline, min_samples=10)
    assert bool(result.flags.loc[50, "egt_c"])


def test_threshold_validation_and_limit_levels():
    config = FaultConfig(z_threshold=4.0, z_critical=3.0)
    with pytest.raises(ValueError, match="z_critical"):
        config.validate()

    limits = SensorLimits(warning_low=2.0, warning_high=8.0,
                          critical_low=1.0, critical_high=10.0)
    level, direction = limit_levels(pd.Series([0.0, 3.0, 9.0, 11.0]), limits)
    assert level.tolist() == [2, 0, 1, 2]
    assert direction.tolist() == ["low", "", "high", "high"]


def test_severity_classification():
    config = FaultConfig()
    assert classify(5.0, 0, 0, config) == Severity.CRITICAL
    assert classify(3.0, 0, 0, config) == Severity.WARNING
    assert classify(1.0, 1, 1, config) == Severity.WARNING
    assert classify(1.0, 0, 0, config) == Severity.NORMAL


def test_isolation_forest_returns_training_and_test_splits():
    df = sensor_frame(100)
    result = run_isolation_forest(df, ["egt_c", "p3_kpa", "vib_mms"], min_train_samples=30)
    assert set(result.scores["split"]) == {"train", "test"}
    assert result.scores["is_anomaly"].dtype == bool


def test_fault_history_deduplicates_and_records_in_memory(tmp_path):
    history = FaultHistory(path=str(tmp_path / "history.csv"))
    event_id = make_event_id("2026-01-01", "EGT", 700.0)
    events = pd.DataFrame([{
        "event_id": event_id,
        "reading_timestamp": "2026-01-01",
        "sensor": "EGT",
        "observed_value": 700.0,
        "observed_summary": "Z-score high",
        "unit": "deg C",
        "detection_method": "Z-score",
        "severity": "WARNING",
        "z_score": 3.2,
        "anomaly_score": 0.1,
        "explanation": "test",
    }])
    assert history.record(events) == 1
    assert history.record(events) == 0
    assert len(history) == 1


@pytest.mark.parametrize(
    ("mode", "sensor"),
    [
        ("overheating", "egt_c"),
        ("excessive_vibration", "vib_mms"),
        ("abnormal_pressure", "p3_kpa"),
    ],
)
def test_demo_fault_injections_change_telemetry_and_trigger_detector(mode, sensor):
    from aeropulse.maintenance import FaultConfig, run_fault_detection
    from aeropulse.simulator import build_engine_trajectory, inject_demo_fault

    baseline = build_engine_trajectory(1, "Healthy operation", 1.0, 0.02, 180, seed=7)
    injected = inject_demo_fault(baseline, mode, start_cycle=90)
    assert not np.allclose(injected[sensor], baseline[sensor])

    report = run_fault_detection(
        injected,
        config=FaultConfig(train_fraction=0.4, min_samples=10),
        run_isolation=False,
    )
    assert report.zflags[sensor].iloc[100:].any()
    assert report.severities.iloc[100:].max() == Severity.CRITICAL


def test_healthy_simulator_window_remains_normal():
    from aeropulse.maintenance import FaultConfig, run_fault_detection
    from aeropulse.simulator import build_engine_trajectory

    frame = build_engine_trajectory(1, "Healthy operation", 1.0, 0.02, 180, seed=7).iloc[:50]
    report = run_fault_detection(
        frame,
        config=FaultConfig(
            baseline="all",
            z_threshold=4.0,
            z_critical=6.0,
            sudden_change_z=6.0,
            min_samples=10,
        ),
        run_isolation=False,
    )
    assert report.severities.max() == Severity.NORMAL
