"""Append-only fault history backed by CSV."""
from __future__ import annotations

import hashlib
import os
import tempfile
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

DEFAULT_HISTORY_PATH = os.path.join("output", "fault_history.csv")
NOTE = "Demonstration classification on simulated data; not an airworthiness assessment."

HISTORY_COLUMNS = [
    "event_id", "detected_at", "reading_timestamp", "sensor", "observed_value",
    "observed_summary", "unit", "detection_method", "severity", "z_score",
    "anomaly_score", "explanation",
]


def make_event_id(reading_timestamp, sensor: str, observed_value) -> str:
    if observed_value is None or (isinstance(observed_value, float) and np.isnan(observed_value)):
        value = ""
    else:
        value = f"{float(observed_value):.8g}"
    raw = f"{reading_timestamp}|{sensor}|{value}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


class FaultHistory:
    def __init__(self, path: Optional[str] = DEFAULT_HISTORY_PATH):
        self.path = path
        self._df = self._load()

    def _load(self) -> pd.DataFrame:
        if self.path and os.path.exists(self.path):
            try:
                df = pd.read_csv(self.path, dtype={"event_id": str})
                for column in HISTORY_COLUMNS:
                    if column not in df.columns:
                        df[column] = np.nan
                return df[HISTORY_COLUMNS]
            except (pd.errors.EmptyDataError, pd.errors.ParserError):
                pass
        return pd.DataFrame(columns=HISTORY_COLUMNS)

    def _save(self) -> None:
        if not self.path:
            return
        folder = os.path.dirname(self.path) or "."
        os.makedirs(folder, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
        os.close(fd)
        self._df.to_csv(tmp, index=False)
        os.replace(tmp, self.path)

    def record(self, events: pd.DataFrame, detected_at: Optional[datetime] = None) -> int:
        if events is None or events.empty:
            return 0
        stamp = (detected_at or datetime.now(timezone.utc)).strftime("%Y-%m-%d %H:%M:%S UTC")
        known = set(self._df["event_id"].astype(str))
        rows = events[~events["event_id"].astype(str).isin(known)].drop_duplicates("event_id")
        if rows.empty:
            return 0
        new = pd.DataFrame({
            column: rows[column].to_numpy() if column in rows.columns else np.nan
            for column in HISTORY_COLUMNS if column != "detected_at"
        })
        new["reading_timestamp"] = new["reading_timestamp"].astype(str)
        new.insert(1, "detected_at", stamp)
        self._df = (pd.concat([self._df, new[HISTORY_COLUMNS]], ignore_index=True)
                    if not self._df.empty else new[HISTORY_COLUMNS].reset_index(drop=True))
        self._save()
        return len(new)

    def load(self) -> pd.DataFrame:
        return self._df.copy()

    def clear(self) -> None:
        self._df = pd.DataFrame(columns=HISTORY_COLUMNS)
        self._save()

    def to_csv_bytes(self) -> bytes:
        out = self._df.copy()
        out["classification_note"] = NOTE
        return out.to_csv(index=False).encode("utf-8")

    def __len__(self) -> int:
        return len(self._df)
