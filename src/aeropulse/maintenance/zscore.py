"""Statistical Z-score anomaly detection."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd


class InsufficientDataError(ValueError):
    """Raised when there is not enough valid data to fit a method."""


@dataclass(frozen=True)
class Baseline:
    mean: pd.Series
    std: pd.Series
    count: pd.Series


@dataclass
class ZScoreResult:
    z: pd.DataFrame
    flags: pd.DataFrame
    baseline: Baseline
    threshold: float
    skipped: Dict[str, str] = field(default_factory=dict)

    def expected_range(self, column: str, k: Optional[float] = None) -> Tuple[float, float]:
        k = self.threshold if k is None else k
        if column in self.skipped:
            return (float("nan"), float("nan"))
        mu, sd = self.baseline.mean[column], self.baseline.std[column]
        return (float(mu - k * sd), float(mu + k * sd))


def two_sided_tail_probability(threshold: float) -> float:
    return math.erfc(threshold / math.sqrt(2.0))


def zscore_value(x: float, mu: float, sigma: float) -> float:
    if x is None or not np.isfinite(x) or not np.isfinite(mu) or not np.isfinite(sigma) or sigma <= 1e-12:
        return float("nan")
    return float((x - mu) / sigma)


def explain_zscore(x: float, mu: float, sigma: float, threshold: float = 3.0, unit: str = "") -> str:
    u = f" {unit}" if unit else ""
    z = zscore_value(x, mu, sigma)
    if not np.isfinite(z):
        return "Z-score is undefined (missing value, or baseline standard deviation is zero)."
    p = two_sided_tail_probability(threshold)
    verdict = "ANOMALOUS" if abs(z) >= threshold else "within the expected range"
    direction = "above" if z > 0 else "below"
    return (f"Z = (x - mu) / sigma = ({x:.4g} - {mu:.4g}) / {sigma:.4g} = {z:.2f}\n"
            f"The reading is {abs(z):.2f} standard deviations {direction} the baseline mean{u}.\n"
            f"|Z| = {abs(z):.2f} vs threshold {threshold:g} -> {verdict}.\n"
            f"If the baseline were Gaussian, a threshold of {threshold:g} would flag about "
            f"{p * 100:.3g}% of normal readings by chance (false positives).")


def compute_baseline(df: pd.DataFrame, columns: Iterable[str], ddof: int = 1) -> Baseline:
    data = df[list(columns)].apply(pd.to_numeric, errors="coerce")
    return Baseline(mean=data.mean(), std=data.std(ddof=ddof), count=data.count())


def detect_zscore_anomalies(
    df: pd.DataFrame,
    columns: Iterable[str],
    threshold: float = 3.0,
    baseline_df: Optional[pd.DataFrame] = None,
    min_samples: int = 10,
    ddof: int = 1,
) -> ZScoreResult:
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be a positive finite number")
    if min_samples < 2:
        raise ValueError("min_samples must be >= 2 (a standard deviation needs two points)")
    columns = list(columns)
    data = df[columns].apply(pd.to_numeric, errors="coerce")
    base = compute_baseline(baseline_df if baseline_df is not None else df, columns, ddof)

    z = pd.DataFrame(np.nan, index=df.index, columns=columns)
    skipped: Dict[str, str] = {}
    for col in columns:
        n, sd, mu = int(base.count[col]), base.std[col], base.mean[col]
        if n < min_samples:
            skipped[col] = f"insufficient data ({n} valid baseline points < {min_samples})"
        elif not np.isfinite(sd) or sd <= 1e-12:
            skipped[col] = "zero standard deviation (sensor constant in baseline)"
        else:
            z[col] = (data[col] - mu) / sd
    return ZScoreResult(z=z, flags=z.abs() >= threshold, baseline=base,
                        threshold=threshold, skipped=skipped)


def compute_diff_zscores(
    df: pd.DataFrame,
    columns: Iterable[str],
    threshold: float = 4.0,
    baseline_df: Optional[pd.DataFrame] = None,
    min_samples: int = 10,
) -> ZScoreResult:
    columns = list(columns)
    data = df[columns].apply(pd.to_numeric, errors="coerce").diff()
    base = None
    if baseline_df is not None:
        base = baseline_df[columns].apply(pd.to_numeric, errors="coerce").diff()
    return detect_zscore_anomalies(data, columns, threshold, base, min_samples)
