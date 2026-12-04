"""Phase 3 processing: power correction, smoothing and baseline deviation.

1. POWER CORRECTION (log-log regression)
   Healthy-engine model:   y = y0 * p**a
   Take logs:              ln y = ln y0 + a * ln p        (a straight line, slope = a)
   Least squares slope:    a = Cov(ln p, ln y) / Var(ln p)
   Corrected value:        y_corr = y / p**a              (what the sensor would read at p = 1)
   `a` is estimated from the first `baseline_cycles` cycles only, while the
   engines are nearly healthy, so wear does not contaminate the estimate.

2. ROLLING MEAN (trailing window of w cycles)
   mean[t] = (x[t] + x[t-1] + ... + x[t-w+1]) / w
   For independent noise with standard deviation sigma, the mean has
   standard deviation sigma / sqrt(w).  "Trailing" means it only looks at
   the past, which is the only thing a live monitor can do.

3. EWMA (exponentially weighted moving average)
   s[t] = alpha * x[t] + (1 - alpha) * s[t-1]
   Steady-state noise standard deviation = sigma * sqrt(alpha / (2 - alpha)).
   Roughly equivalent to a rolling window of (2 - alpha) / alpha cycles.

4. BASELINE DEVIATION
   dev[t] = smoothed[t] - mean(corrected values over this engine's own
   first `baseline_cycles` cycles)

Nothing here ever reads the ground-truth columns (degradation_true, rul_true).
"""
from collections.abc import Sequence

import numpy as np
import pandas as pd

from aeropulse.data.schema import validate_engine_frame


def fit_power_exponents(df: pd.DataFrame, sensor_names: Sequence[str],
                        baseline_cycles: int = 30) -> dict[str, float]:
    """Estimate each sensor's power exponent `a` from the healthy baseline cycles."""
    base = df[df["cycle"] <= baseline_cycles]
    if (base["power_setting"] <= 0).any() or (base[list(sensor_names)] <= 0).any().any():
        raise ValueError("Logarithms need strictly positive power settings and sensor values")

    ln_p = np.log(base["power_setting"].to_numpy())
    exponents = {}
    for name in sensor_names:
        ln_y = np.log(base[name].to_numpy())
        exponents[name] = float(np.cov(ln_p, ln_y, ddof=1)[0, 1] / np.var(ln_p, ddof=1))
    return exponents


def apply_power_correction(df: pd.DataFrame, exponents: dict[str, float]) -> pd.DataFrame:
    """Add a `<sensor>_corr` column for every sensor in `exponents`."""
    out = df.copy()
    for name, a in exponents.items():
        out[f"{name}_corr"] = out[name] / out["power_setting"] ** a
    return out


def rolling_mean(df: pd.DataFrame, column: str, window: int = 10) -> pd.Series:
    """Trailing rolling mean, computed separately for each engine.

    The first few cycles average whatever exists so far (min_periods=1),
    so they are less smooth than later ones.
    """
    return df.groupby("engine_id")[column].transform(
        lambda s: s.rolling(window, min_periods=1).mean())


def ewma(df: pd.DataFrame, column: str, alpha: float = 0.2) -> pd.Series:
    """Exponentially weighted moving average, computed separately for each engine."""
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    return df.groupby("engine_id")[column].transform(
        lambda s: s.ewm(alpha=alpha, adjust=False).mean())


def baseline_deviation(df: pd.DataFrame, column: str, reference_column: str,
                       baseline_cycles: int = 30) -> pd.Series:
    """`column` minus each engine's own healthy-baseline mean of `reference_column`."""
    base_mean = df[df["cycle"] <= baseline_cycles].groupby("engine_id")[reference_column].mean()
    return df[column] - df["engine_id"].map(base_mean)


def process_engine_frame(df: pd.DataFrame, sensor_names: Sequence[str],
                         exponents: dict[str, float] | None = None,
                         baseline_cycles: int = 30,
                         window: int = 10) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run the whole Phase 3 pipeline.

    Adds three columns per sensor:
        <name>_corr         power-corrected value
        <name>_corr_smooth  rolling mean of the corrected value
        <name>_dev          smoothed value minus this engine's healthy baseline
    Returns the new table and the power exponents that were used.
    """
    validate_engine_frame(df, sensor_names)
    if exponents is None:
        exponents = fit_power_exponents(df, sensor_names, baseline_cycles)

    out = apply_power_correction(df, exponents)
    for name in sensor_names:
        out[f"{name}_corr_smooth"] = rolling_mean(out, f"{name}_corr", window)
        out[f"{name}_dev"] = baseline_deviation(
            out, f"{name}_corr_smooth", f"{name}_corr", baseline_cycles)
    return out, exponents
