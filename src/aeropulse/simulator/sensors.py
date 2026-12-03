"""Sensor definitions for the AeroPulse engine simulator.

IMPORTANT: every number in this file is an illustrative DEMONSTRATION value,
chosen so that the trends look physically sensible. None of them describe a
real engine from Boeing, Airbus, GE, Rolls-Royce, Pratt & Whitney or anyone
else, and none are maintenance limits.

Each sensor follows one simple, checkable equation:

    y = y0 * p**a * (1 + c * d**k) + noise

    y0  baseline value of a healthy engine at nominal power   (sensor units)
    p   power setting, 1.0 = nominal cruise                   (dimensionless)
    a   power exponent: how strongly the sensor follows power (dimensionless)
    d   degradation index, 0 = new, 1 = end of life           (dimensionless)
    c   fractional change at end of life (d = 1)              (dimensionless)
    k   shape of the degradation effect: 1 = steady, 3 = late surge
    noise  Gaussian measurement noise, std = noise_frac * y0  (sensor units)
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class SensorSpec:
    name: str                # column name in the DataFrame
    label: str               # human-readable name for charts
    unit: str
    baseline: float          # y0
    power_exponent: float    # a
    degradation_gain: float  # c
    degradation_shape: float  # k
    noise_frac: float        # noise std as a fraction of y0


DEFAULT_SENSORS = (
    SensorSpec("n1_pct", "Fan speed N1", "% of ref", 92.0, 1.0, 0.020, 1.0, 0.002),
    SensorSpec("n2_pct", "Core speed N2", "% of ref", 95.0, 0.6, 0.030, 1.0, 0.002),
    SensorSpec("egt_c", "Exhaust gas temperature", "deg C", 620.0, 1.5, 0.120, 1.0, 0.004),
    SensorSpec("p3_kpa", "Compressor discharge pressure", "kPa", 2400.0, 2.0, -0.060, 1.0, 0.004),
    SensorSpec("fuel_flow_kgh", "Fuel flow", "kg/h", 2200.0, 1.3, 0.080, 1.0, 0.005),
    SensorSpec("vib_mms", "Vibration (RMS velocity)", "mm/s", 1.5, 1.0, 1.500, 3.0, 0.050),
)
