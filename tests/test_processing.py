import numpy as np
import pandas as pd
import pytest

from aeropulse.analytics.processing import (
    baseline_deviation,
    ewma,
    fit_power_exponents,
    process_engine_frame,
    rolling_mean,
)
from aeropulse.data.schema import validate_engine_frame
from aeropulse.simulator import DEFAULT_SENSORS, EngineConfig, simulate_engine, simulate_fleet

SENSOR_NAMES = [s.name for s in DEFAULT_SENSORS]


def make_series(values, engine_id=1):
    return pd.DataFrame({"engine_id": engine_id, "cycle": range(1, len(values) + 1), "x": values})


# ---------- schema ----------

def test_valid_simulated_frame_passes_schema():
    validate_engine_frame(simulate_engine(EngineConfig(seed=1)), SENSOR_NAMES)


def test_schema_rejects_missing_column():
    df = simulate_engine(EngineConfig(seed=1)).drop(columns=["egt_c"])
    with pytest.raises(ValueError, match="Missing"):
        validate_engine_frame(df, SENSOR_NAMES)


def test_schema_rejects_unknown_source_label():
    df = simulate_engine(EngineConfig(seed=1))
    df["source"] = "somewhere_else"
    with pytest.raises(ValueError, match="source"):
        validate_engine_frame(df, SENSOR_NAMES)


def test_schema_rejects_nan_and_gaps_in_cycles():
    df = simulate_engine(EngineConfig(seed=1))
    with_nan = df.copy()
    with_nan.loc[3, "egt_c"] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate_engine_frame(with_nan, SENSOR_NAMES)
    with pytest.raises(ValueError, match="consecutive"):
        validate_engine_frame(df.drop(index=[5]), SENSOR_NAMES)


# ---------- smoothing: hand calculations ----------

def test_rolling_mean_hand_example():
    # window 3: [1], [1,2], [1,2,3], [2,3,4], [3,4,5]
    result = rolling_mean(make_series([1, 2, 3, 4, 5]), "x", window=3)
    assert result.tolist() == pytest.approx([1.0, 1.5, 2.0, 3.0, 4.0])


def test_rolling_mean_only_looks_at_the_past():
    values = np.arange(30, dtype=float)
    changed = values.copy()
    changed[20:] = 999.0                      # change the "future"
    a = rolling_mean(make_series(values), "x", window=5)
    b = rolling_mean(make_series(changed), "x", window=5)
    assert a.iloc[:20].tolist() == b.iloc[:20].tolist()


def test_ewma_hand_example():
    # alpha = 0.5: s0 = 10, s1 = 0.5*0 + 0.5*10 = 5, s2 = 0.5*0 + 0.5*5 = 2.5
    result = ewma(make_series([10.0, 0.0, 0.0]), "x", alpha=0.5)
    assert result.tolist() == pytest.approx([10.0, 5.0, 2.5])


def test_engines_are_smoothed_separately():
    df = pd.concat([make_series([1.0, 1.0, 1.0], engine_id=1),
                    make_series([100.0, 100.0, 100.0], engine_id=2)], ignore_index=True)
    result = rolling_mean(df, "x", window=3)
    assert result.iloc[3] == pytest.approx(100.0)   # first row of engine 2 ignores engine 1


# ---------- smoothing: the sigma / sqrt(w) rule ----------

def test_rolling_mean_reduces_noise_by_sqrt_of_window():
    noise = np.random.default_rng(0).normal(0.0, 1.0, 20000)
    smoothed = rolling_mean(make_series(noise), "x", window=10).iloc[10:]
    assert smoothed.std() == pytest.approx(1 / np.sqrt(10), rel=0.1)    # 0.316


def test_ewma_noise_matches_theory():
    noise = np.random.default_rng(1).normal(0.0, 1.0, 20000)
    smoothed = ewma(make_series(noise), "x", alpha=0.2).iloc[50:]
    assert smoothed.std() == pytest.approx(np.sqrt(0.2 / (2 - 0.2)), rel=0.1)   # 0.333


def test_ewma_rejects_bad_alpha():
    with pytest.raises(ValueError):
        ewma(make_series([1.0, 2.0]), "x", alpha=0.0)


# ---------- power correction ----------

def test_exponents_are_recovered_from_noise_free_data():
    df = simulate_engine(EngineConfig(life_cycles=200, noise_scale=0.0, power_variation=0.02, seed=5))
    exponents = fit_power_exponents(df, SENSOR_NAMES, baseline_cycles=30)
    for sensor in DEFAULT_SENSORS:
        assert exponents[sensor.name] == pytest.approx(sensor.power_exponent, abs=0.05)


def test_power_correction_removes_most_of_the_scatter():
    fleet = simulate_fleet(5, seed=2)
    processed, _ = process_engine_frame(fleet, SENSOR_NAMES, baseline_cycles=30)
    healthy = processed[processed["cycle"] <= 30]
    # EGT scatter should drop several-fold once the shared power wobble is removed.
    assert healthy["egt_c_corr"].std() < healthy["egt_c"].std() / 3


def test_baseline_deviation_is_zero_on_average_during_baseline():
    df = make_series([5.0, 5.0, 5.0, 8.0, 9.0])
    dev = baseline_deviation(df, "x", "x", baseline_cycles=3)
    assert dev.tolist() == pytest.approx([0.0, 0.0, 0.0, 3.0, 4.0])


# ---------- the whole pipeline ----------

def test_pipeline_adds_expected_columns_and_shows_wear_trend():
    fleet = simulate_fleet(3, seed=3)
    processed, _ = process_engine_frame(fleet, SENSOR_NAMES)
    for name in SENSOR_NAMES:
        assert {f"{name}_corr", f"{name}_corr_smooth", f"{name}_dev"} <= set(processed.columns)
    last = processed.groupby("engine_id").tail(1)
    assert (last["egt_c_dev"] > 30).all()        # EGT well above baseline at end of life
    assert (last["p3_kpa_dev"] < 0).all()        # pressure below baseline at end of life


def test_pipeline_never_uses_ground_truth_columns():
    fleet = simulate_fleet(3, seed=4)
    with_truth, _ = process_engine_frame(fleet, SENSOR_NAMES)
    without_truth, _ = process_engine_frame(fleet.drop(columns=["degradation_true", "rul_true"]), SENSOR_NAMES)
    new_columns = [c for c in with_truth.columns if c.endswith(("_corr", "_corr_smooth", "_dev"))]
    pd.testing.assert_frame_equal(with_truth[new_columns], without_truth[new_columns])
