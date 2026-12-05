import numpy as np
import pytest

from aeropulse.simulator import EngineConfig, degradation_curve, simulate_engine, simulate_fleet


def test_degradation_curve_starts_at_zero_and_ends_at_one():
    d = degradation_curve(100, shape=3.0)
    assert d[0] == pytest.approx(0.0)
    assert d[-1] == pytest.approx(1.0)


def test_degradation_curve_respects_initial_wear_and_never_decreases():
    d = degradation_curve(100, shape=3.0, initial_wear=0.05)
    assert d[0] == pytest.approx(0.05)
    assert d[-1] == pytest.approx(1.0)
    assert np.all(np.diff(d) > 0)


def test_degradation_curve_rejects_bad_inputs():
    with pytest.raises(ValueError):
        degradation_curve(1)
    with pytest.raises(ValueError):
        degradation_curve(10, initial_wear=1.0)
    with pytest.raises(ValueError):
        degradation_curve(10, shape=-1.0)


def test_rul_counts_down_to_zero():
    df = simulate_engine(EngineConfig(life_cycles=150, seed=1))
    assert len(df) == 150
    assert df["rul_true"].iloc[0] == 149
    assert df["rul_true"].iloc[-1] == 0


def test_same_seed_gives_identical_data():
    a = simulate_engine(EngineConfig(seed=7))
    b = simulate_engine(EngineConfig(seed=7))
    assert a.equals(b)


def test_different_seeds_give_different_data():
    a = simulate_engine(EngineConfig(seed=7))
    b = simulate_engine(EngineConfig(seed=8))
    assert not a["egt_c"].equals(b["egt_c"])


def test_noise_free_values_match_hand_calculation():
    # No noise and no power variation, so EGT = 620 * (1 + 0.12 * d).
    df = simulate_engine(EngineConfig(life_cycles=100, noise_scale=0.0, power_variation=0.0, seed=0))
    assert df["egt_c"].iloc[0] == pytest.approx(620.0)           # new engine
    assert df["egt_c"].iloc[-1] == pytest.approx(620.0 * 1.12)   # 694.4 deg C at end of life
    assert df["p3_kpa"].iloc[-1] == pytest.approx(2400.0 * 0.94)  # pressure falls 6 %
    assert df["vib_mms"].iloc[-1] == pytest.approx(1.5 * 2.5)    # 3.75 mm/s


def test_sensor_follows_power_law():
    # y = y0 * p**a * (1 + c*d), with a = 1.5, c = 0.12 for EGT.
    df = simulate_engine(EngineConfig(life_cycles=50, noise_scale=0.0, power_variation=0.02, seed=3))
    expected = 620.0 * df["power_setting"] ** 1.5 * (1 + 0.12 * df["degradation_true"])
    assert np.allclose(df["egt_c"], expected)


def test_fleet_contains_every_engine_and_is_labelled_simulated():
    fleet = simulate_fleet(5, seed=1)
    assert fleet["engine_id"].nunique() == 5
    assert set(fleet["source"]) == {"simulated"}
    assert (fleet.groupby("engine_id")["rul_true"].min() == 0).all()


def test_nominal_power_is_reflected_in_sensor_values():
    low = simulate_engine(EngineConfig(life_cycles=20, nominal_power=0.8,
                                       power_variation=0.0, noise_scale=0.0, seed=1))
    high = simulate_engine(EngineConfig(life_cycles=20, nominal_power=1.1,
                                        power_variation=0.0, noise_scale=0.0, seed=1))
    assert (high["egt_c"] > low["egt_c"]).all()


def test_invalid_config_is_rejected():
    with pytest.raises(ValueError):
        EngineConfig(power_variation=0.5)
    with pytest.raises(ValueError):
        EngineConfig(noise_scale=-1.0)
