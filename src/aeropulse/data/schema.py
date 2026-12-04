"""Data schema checks for engine tables.

Later phases mix SIMULATED data and NASA C-MAPSS data. One strict, shared
schema (including a mandatory `source` label) keeps the two from being
confused, and catches broken tables before they produce silent nonsense.
"""
from collections.abc import Sequence

import pandas as pd

ID_COLUMNS = ("engine_id", "cycle")
VALID_SOURCES = ("simulated", "nasa_cmapss")


def validate_engine_frame(df: pd.DataFrame, sensor_names: Sequence[str]) -> None:
    """Raise ValueError with a clear message if `df` is not a usable engine table."""
    required = [*ID_COLUMNS, "power_setting", *sensor_names, "source"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df.empty:
        raise ValueError("The table has no rows")

    unknown = set(df["source"].unique()) - set(VALID_SOURCES)
    if unknown:
        raise ValueError(f"Unknown data source label(s): {sorted(unknown)}")

    if df[list(sensor_names)].isna().any().any():
        raise ValueError("Sensor columns contain missing values (NaN)")

    # Cycles must count up by exactly 1 within each engine, so that a
    # "10-cycle window" really means 10 consecutive flights.
    for engine_id, group in df.groupby("engine_id"):
        steps = group["cycle"].diff().dropna()
        if not (steps == 1).all():
            raise ValueError(f"Engine {engine_id}: cycles are not consecutive and sorted")
