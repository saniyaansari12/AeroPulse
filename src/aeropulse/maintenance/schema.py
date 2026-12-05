"""Sensor-channel resolution for Phase 4.

Maps logical channels onto DataFrame columns without hard-coding sensor names.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional

import pandas as pd
from pandas.api.types import is_datetime64_any_dtype, is_numeric_dtype

CHANNEL_KEYWORDS: Dict[str, tuple[str, ...]] = {
    "temperature": ("temp", "egt", "itt"),
    "pressure": ("press", "p3", "p4"),
    "vibration": ("vib",),
    "rpm": ("rpm", "rotational", "n1", "n2"),
    "fuel": ("fuel",),
}

CHANNEL_LABELS: Dict[str, str] = {
    "temperature": "Engine temperature",
    "pressure": "Pressure",
    "vibration": "Vibration",
    "rpm": "Rotational speed",
    "fuel": "Fuel consumption",
}

_DERIVED_TOKENS = {
    "smooth", "smoothed", "filtered", "corrected", "correction", "ma",
    "rolling", "ewm", "lag", "diff", "zscore", "flag", "anomaly", "norm",
    "normalized", "normalised",
}

_UNIT_HINTS = {
    "c": "°C", "degc": "°C", "f": "°F", "degf": "°F", "k": "K",
    "psi": "psi", "kpa": "kPa", "pa": "Pa", "bar": "bar", "rpm": "RPM",
    "pct": "%", "percent": "%", "ips": "in/s", "mms": "mm/s",
    "lbh": "lb/h", "kgh": "kg/h", "kgs": "kg/s", "gph": "gal/h", "lph": "L/h",
}


@dataclass(frozen=True)
class ChannelSpec:
    key: str
    column: str
    label: str
    unit: str

    @property
    def axis_label(self) -> str:
        return f"{self.label} ({self.unit})" if self.unit else self.label


def _tokens(name: str) -> List[str]:
    return [t for t in re.split(r"[^a-z0-9]+", str(name).lower()) if t]


def _infer_unit(column: str) -> str:
    toks = _tokens(column)
    if len(toks) >= 2 and (toks[-2] + toks[-1]) in _UNIT_HINTS:
        return _UNIT_HINTS[toks[-2] + toks[-1]]
    return _UNIT_HINTS.get(toks[-1], "") if toks else ""


def _best_match(df: pd.DataFrame, keywords: tuple[str, ...], used: set[str]) -> Optional[str]:
    candidates = []
    for col in df.columns:
        if col in used or not is_numeric_dtype(df[col]):
            continue
        toks = _tokens(col)
        if any(t.startswith(k) for t in toks for k in keywords):
            derived = any(t in _DERIVED_TOKENS for t in toks)
            candidates.append((derived, len(str(col)), str(col), col))
    return min(candidates)[3] if candidates else None


def resolve_channels(
    df: pd.DataFrame,
    overrides: Optional[Mapping[str, str]] = None,
    units: Optional[Mapping[str, str]] = None,
    labels: Optional[Mapping[str, str]] = None,
) -> Dict[str, ChannelSpec]:
    overrides = dict(overrides or {})
    units = dict(units or {})
    labels = dict(labels or {})
    channels: Dict[str, ChannelSpec] = {}
    used: set[str] = set()
    for key, keywords in CHANNEL_KEYWORDS.items():
        col = overrides.get(key)
        if col is not None:
            if col not in df.columns:
                raise ValueError(f"Override for '{key}' names missing column '{col}'. Available columns: {list(df.columns)}")
        else:
            col = _best_match(df, keywords, used)
        if col is None:
            continue
        used.add(col)
        channels[key] = ChannelSpec(
            key=key,
            column=col,
            label=labels.get(key, CHANNEL_LABELS[key]),
            unit=units.get(key, _infer_unit(col)),
        )
    if not channels:
        raise ValueError("No sensor channels could be resolved from the DataFrame. "
                         f"Available columns: {list(df.columns)}. Pass overrides={{...}}.")
    return channels


def find_time_column(df: pd.DataFrame) -> Optional[str]:
    for col in df.columns:
        if is_datetime64_any_dtype(df[col]):
            return col
    for col in df.columns:
        if any(t in ("time", "timestamp", "date", "datetime", "t") for t in _tokens(col)):
            return col
    return None
