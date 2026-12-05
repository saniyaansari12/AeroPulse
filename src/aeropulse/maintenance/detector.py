"""Combine Phase 4 anomaly methods into a demonstration fault report."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np
import pandas as pd

from .history import make_event_id
from .isolation import compare_methods, run_isolation_forest
from .schema import find_time_column, resolve_channels
from .severity import DISCLAIMER, Severity, classify
from .thresholds import SensorLimits, FaultConfig, limit_levels
from .zscore import (
    InsufficientDataError,
    compute_diff_zscores,
    detect_zscore_anomalies,
    explain_zscore,
)


@dataclass
class FaultReport:
    df: pd.DataFrame
    zscores: pd.DataFrame
    zflags: pd.DataFrame
    sudden_flags: pd.DataFrame
    limit_levels: pd.DataFrame
    limit_directions: pd.DataFrame
    isolation: object
    comparison: dict
    severities: pd.Series
    events: pd.DataFrame
    config: FaultConfig
    channels: dict
    time_column: Optional[str]


def run_fault_detection(
    df: pd.DataFrame,
    config: Optional[FaultConfig] = None,
    overrides: Optional[Mapping[str, str]] = None,
    units: Optional[Mapping[str, str]] = None,
    labels: Optional[Mapping[str, str]] = None,
    run_isolation: bool = True,
) -> FaultReport:
    """Run Z-score, sudden-change, demonstration-limit, and optional Isolation Forest checks."""
    config = config or FaultConfig()
    config.validate()
    channels = resolve_channels(df, overrides=overrides, units=units, labels=labels)
    columns = [spec.column for spec in channels.values()]

    train = df
    if config.baseline == "train":
        train = df.iloc[:int(len(df) * config.train_fraction)]
    z_result = detect_zscore_anomalies(
        df, columns, threshold=config.z_threshold,
        baseline_df=train, min_samples=config.min_samples,
    )
    diff_result = compute_diff_zscores(
        df, columns, threshold=config.sudden_change_z,
        baseline_df=train, min_samples=config.min_samples,
    )

    limit_values = pd.DataFrame(0, index=df.index, columns=columns)
    limit_dirs = pd.DataFrame("", index=df.index, columns=columns)
    for column in columns:
        limits = config.limits.get(column, SensorLimits())
        level, direction = limit_levels(df[column], limits)
        limit_values[column] = level
        limit_dirs[column] = direction

    isolation_result = None
    try:
        if run_isolation:
            isolation_result = run_isolation_forest(
                df, columns,
                contamination=config.contamination,
                train_fraction=config.train_fraction,
                min_train_samples=max(config.min_samples, 30),
            )
    except InsufficientDataError:
        # Insufficient Isolation Forest training data should degrade to Z-score reporting.
        isolation_result = None

    if isolation_result is None:
        isolation_scores = pd.DataFrame(
            {"anomaly_score": np.nan, "is_anomaly": False, "split": "unscored"},
            index=df.index,
        )
    else:
        isolation_scores = isolation_result.scores

    z_any = z_result.flags.any(axis=1)
    sudden_any = diff_result.flags.any(axis=1)
    comparison = compare_methods(z_any, isolation_scores)

    severities = pd.Series(Severity.NORMAL, index=df.index, dtype="int64")
    events = []
    time_column = find_time_column(df)

    for index in df.index:
        sensor_flags = z_result.flags.loc[index]
        n_flagged = int(sensor_flags.fillna(False).sum())
        max_z = z_result.z.loc[index].abs().max(skipna=True)
        limit_level = int(limit_values.loc[index].max())
        if_flag = bool(isolation_scores.loc[index, "is_anomaly"])
        severity = classify(
            max_z, limit_level, n_flagged, config,
            sudden=bool(sudden_any.loc[index]), if_flag=if_flag,
        )
        severities.loc[index] = int(severity)

        if severity == Severity.NORMAL:
            continue
        for key, spec in channels.items():
            column = spec.column
            z_flag = bool(z_result.flags.loc[index, column])
            sudden = bool(diff_result.flags.loc[index, column])
            limit_flag = int(limit_values.loc[index, column]) > 0
            if not (z_flag or sudden or limit_flag or if_flag):
                continue

            value = df.loc[index, column]
            z_value = z_result.z.loc[index, column]
            timestamp = df.loc[index, time_column] if time_column else index
            direction = limit_dirs.loc[index, column]
            if limit_flag:
                summary = f"{direction}-limit exceeded"
            elif z_flag:
                summary = f"Z-score {'high' if z_value >= 0 else 'low'}"
            elif sudden:
                summary = "sudden step/change"
            else:
                summary = "Isolation Forest anomaly"

            anomaly_score = isolation_scores.loc[index, "anomaly_score"]
            explanation = explain_zscore(
                float(value) if pd.notna(value) else float("nan"),
                z_result.baseline.mean[column],
                z_result.baseline.std[column],
                config.z_threshold,
                spec.unit,
            )
            events.append({
                "event_id": make_event_id(timestamp, spec.label, value),
                "detected_at": "",
                "reading_timestamp": str(timestamp),
                "sensor": spec.label,
                "observed_value": value,
                "observed_summary": summary,
                "unit": spec.unit,
                "detection_method": "Z-score / limits / sudden change / Isolation Forest",
                "severity": severity.name,
                "z_score": z_value,
                "anomaly_score": anomaly_score,
                "explanation": explanation,
            })

    events_df = pd.DataFrame(events)
    return FaultReport(
        df=df,
        zscores=z_result.z,
        zflags=z_result.flags,
        sudden_flags=diff_result.flags,
        limit_levels=limit_values,
        limit_directions=limit_dirs,
        isolation=isolation_result,
        comparison=comparison,
        severities=severities,
        events=events_df,
        config=config,
        channels=channels,
        time_column=time_column,
    )
