"""Reproducible engine-window feature engineering."""
from __future__ import annotations

import numpy as np
import pandas as pd


def rolling_window_features(df: pd.DataFrame, sensor_columns: list[str],
                            window: int = 30) -> pd.DataFrame:
    """Add trailing mean, std, min, max, and trend features per engine."""
    if window < 2:
        raise ValueError("window must be at least 2")
    missing = [column for column in ("cycle", *sensor_columns)
               if column not in df.columns]
    if missing:
        raise ValueError(f"Missing rolling-feature columns: {missing}")

    out = df.copy()
    if "unit_id" not in out.columns:
        if "engine_id" not in out.columns:
            raise ValueError("Missing engine identifier: expected unit_id or engine_id")
        out["unit_id"] = out["engine_id"]
    if not np.isfinite(out[[*sensor_columns]].to_numpy(dtype=float)).all():
        out[[*sensor_columns]] = out[[*sensor_columns]].replace(
            [np.inf, -np.inf], np.nan
        )
    out = out.sort_values(["unit_id", "cycle"], kind="stable")

    def trend(series: pd.Series) -> float:
        values = series.to_numpy(dtype=float)
        valid = np.isfinite(values)
        if valid.sum() < 2:
            return float("nan")
        positions = np.arange(len(values))[valid]
        return float(np.polyfit(positions, values[valid], 1)[0])

    for column in sensor_columns:
        grouped = out.groupby("unit_id", sort=False)[column]
        out[f"{column}_mean_{window}"] = grouped.transform(
            lambda values: values.rolling(window, min_periods=1).mean()
        )
        out[f"{column}_std_{window}"] = grouped.transform(
            lambda values: values.rolling(window, min_periods=2).std(ddof=0)
        )
        out[f"{column}_min_{window}"] = grouped.transform(
            lambda values: values.rolling(window, min_periods=1).min()
        )
        out[f"{column}_max_{window}"] = grouped.transform(
            lambda values: values.rolling(window, min_periods=1).max()
        )
        out[f"{column}_trend_{window}"] = grouped.transform(
            lambda values: values.rolling(window, min_periods=2).apply(trend, raw=False)
        )

    return out.reset_index(drop=True)


def engine_level_split(df: pd.DataFrame, validation_fraction: float = 0.2,
                       random_state: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split engines, never observations, into reproducible train and validation sets."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be strictly between 0 and 1")
    if "unit_id" not in df.columns:
        raise ValueError("Missing unit_id column")

    engine_ids = np.array(sorted(df["unit_id"].unique()), dtype=int)
    if len(engine_ids) < 2:
        raise ValueError("At least two engines are required for an engine-level split")

    rng = np.random.default_rng(random_state)
    rng.shuffle(engine_ids)
    validation_count = max(1, int(round(len(engine_ids) * validation_fraction)))
    validation_ids = set(engine_ids[:validation_count].tolist())

    train = df.loc[~df["unit_id"].isin(validation_ids)].copy()
    validation = df.loc[df["unit_id"].isin(validation_ids)].copy()
    if train.empty or validation.empty:
        raise ValueError("Engine-level split produced an empty partition")
    return train, validation
