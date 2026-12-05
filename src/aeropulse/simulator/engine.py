"""Simulated turbofan engine: one row of sensor readings per flight cycle.

All output is SYNTHETIC. Every row carries source="simulated" so it can never
be confused with NASA C-MAPSS data later on.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .degradation import degradation_curve
from .sensors import DEFAULT_SENSORS, SensorSpec


@dataclass(frozen=True)
class EngineConfig:
    engine_id: int = 1
    life_cycles: int = 200          # N: cycles until end of life
    nominal_power: float = 1.0      # nominal operating power, 1.0 = nominal cruise
    degradation_shape: float = 3.0  # b in the degradation curve
    initial_wear: float = 0.0       # d0
    power_variation: float = 0.02   # std of the power setting around 1.0
    noise_scale: float = 1.0        # multiplies every sensor's noise (0 = noise-free)
    seed: int | None = None         # same seed -> identical data

    def __post_init__(self):
        if not 0.5 <= self.nominal_power <= 1.2:
            raise ValueError("nominal_power must be in [0.5, 1.2]")
        if not 0.0 <= self.power_variation < 0.2:
            raise ValueError("power_variation must be in [0, 0.2)")
        if self.noise_scale < 0:
            raise ValueError("noise_scale must be >= 0")


def simulate_engine(config: EngineConfig = EngineConfig(),
                    sensors: tuple[SensorSpec, ...] = DEFAULT_SENSORS) -> pd.DataFrame:
    """Simulate one engine from new (cycle 1) to end of life (cycle N)."""
    rng = np.random.default_rng(config.seed)
    n = config.life_cycles

    d = degradation_curve(n, config.degradation_shape, config.initial_wear)
    power = config.nominal_power + config.power_variation * rng.standard_normal(n)

    data = {
        "engine_id": config.engine_id,
        "cycle": np.arange(1, n + 1),
        "power_setting": power,
    }
    for s in sensors:
        clean = s.baseline * power ** s.power_exponent * (1.0 + s.degradation_gain * d ** s.degradation_shape)
        noise = rng.normal(0.0, s.noise_frac * s.baseline * config.noise_scale, size=n)
        data[s.name] = clean + noise

    # Ground truth. A real fleet does not have these columns; they exist so we
    # can later check our methods. Never use them as model inputs (that would be cheating).
    data["degradation_true"] = d
    data["rul_true"] = n - data["cycle"]
    data["source"] = "simulated"
    return pd.DataFrame(data)


def simulate_fleet(n_engines: int = 10, seed: int = 0, life_range: tuple[int, int] = (150, 300),
                   sensors: tuple[SensorSpec, ...] = DEFAULT_SENSORS) -> pd.DataFrame:
    """Simulate several engines with different lifetimes and initial wear."""
    rng = np.random.default_rng(seed)
    frames = []
    for engine_id in range(1, n_engines + 1):
        config = EngineConfig(
            engine_id=engine_id,
            life_cycles=int(rng.integers(life_range[0], life_range[1] + 1)),
            degradation_shape=float(rng.uniform(2.0, 4.0)),
            initial_wear=float(rng.uniform(0.0, 0.08)),
            seed=int(rng.integers(0, 2**31 - 1)),
        )
        frames.append(simulate_engine(config, sensors))
    return pd.concat(frames, ignore_index=True)
