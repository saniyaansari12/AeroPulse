"""Isolation Forest anomaly detection."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from .zscore import InsufficientDataError

COMPARISON_TEXT = (
    "Z-score detection evaluates each sensor independently. Isolation Forest evaluates "
    "the joint sensor space and can flag unusual combinations, but it is harder to explain."
)


def split_point(n_rows: int, train_fraction: float) -> int:
    return int(n_rows * train_fraction)


@dataclass
class IsolationForestResult:
    scores: pd.DataFrame
    model: IsolationForest
    scaler: StandardScaler
    columns: list[str]
    contamination: float
    train_rows: int

    @property
    def flagged(self) -> pd.Series:
        return self.scores["is_anomaly"]


def run_isolation_forest(
    df: pd.DataFrame,
    columns: Iterable[str],
    contamination: float = 0.05,
    train_fraction: float = 0.7,
    n_estimators: int = 200,
    random_state: int = 42,
    min_train_samples: int = 30,
) -> IsolationForestResult:
    columns = list(columns)
    if not columns:
        raise ValueError("At least one sensor column is required")
    if not (0 < contamination <= 0.5):
        raise ValueError("contamination must be in (0, 0.5]")
    if not (0 < train_fraction < 1):
        raise ValueError("train_fraction must be strictly between 0 and 1")

    matrix = df[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    n_rows = len(df)
    valid = np.isfinite(matrix).all(axis=1)
    positions = np.arange(n_rows)
    train_rows = split_point(n_rows, train_fraction)
    train_mask = valid & (positions < train_rows)
    if int(train_mask.sum()) < min_train_samples:
        raise InsufficientDataError(
            f"only {int(train_mask.sum())} complete training rows (< {min_train_samples})"
        )

    scaler = StandardScaler().fit(matrix[train_mask])
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
    )
    model.fit(scaler.transform(matrix[train_mask]))

    anomaly = np.full(n_rows, np.nan)
    flagged = np.zeros(n_rows, dtype=bool)
    anomaly[valid] = -model.score_samples(scaler.transform(matrix[valid]))
    flagged[valid] = model.predict(scaler.transform(matrix[valid])) == -1
    split = np.where(~valid, "unscored", np.where(positions < train_rows, "train", "test"))

    scores = pd.DataFrame(
        {"anomaly_score": anomaly, "is_anomaly": flagged, "split": split},
        index=df.index,
    )
    return IsolationForestResult(scores, model, scaler, columns, contamination, train_rows)


def compare_methods(
    z_any: pd.Series,
    scores: pd.DataFrame,
    split: Optional[str] = None,
) -> Dict[str, float]:
    mask = scores["split"] != "unscored"
    if split is not None:
        mask &= scores["split"] == split
    z_flags = z_any.reindex(scores.index).fillna(False).astype(bool)[mask]
    isolation_flags = scores.loc[mask, "is_anomaly"].astype(bool)
    both = int((z_flags & isolation_flags).sum())
    z_only = int((z_flags & ~isolation_flags).sum())
    i_only = int((~z_flags & isolation_flags).sum())
    union = both + z_only + i_only
    return {
        "rows_compared": int(mask.sum()),
        "both": both,
        "zscore_only": z_only,
        "isolation_forest_only": i_only,
        "neither": int((~z_flags & ~isolation_flags).sum()),
        "jaccard": both / union if union else float("nan"),
    }
