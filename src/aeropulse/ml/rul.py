"""Remaining Useful Life (RUL) training and prediction pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from aeropulse.data.features import engine_level_split, rolling_window_features


@dataclass(frozen=True)
class RULEvaluation:
    model_name: str
    rmse: float
    mae: float
    nasa_score: float


@dataclass
class RULArtifact:
    model: object
    feature_columns: list[str]
    sensor_columns: list[str]
    window: int
    rul_cap: int | None
    selected_model_name: str
    evaluations: list[RULEvaluation]

    def __post_init__(self) -> None:
        if not self.feature_columns:
            raise ValueError("RUL artifact requires feature columns")
        if not self.sensor_columns:
            raise ValueError("RUL artifact requires sensor columns")
        if self.window < 2:
            raise ValueError("RUL artifact window must be at least 2")
        if self.rul_cap is not None and self.rul_cap < 1:
            raise ValueError("RUL artifact rul_cap must be positive")


def nasa_rul_score(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    """Return the asymmetric NASA C-MAPSS prognostics score."""
    truth = np.asarray(list(y_true), dtype=float)
    prediction = np.asarray(list(y_pred), dtype=float)
    if truth.shape != prediction.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if np.isnan(truth).any() or np.isnan(prediction).any():
        raise ValueError("NASA RUL score cannot contain NaN values")

    difference = prediction - truth
    score = np.where(difference < 0,
                     np.exp(-difference / 13.0) - 1.0,
                     np.exp(difference / 10.0) - 1.0)
    return float(np.sum(score))


def build_feature_frame(df: pd.DataFrame, sensor_columns: Iterable[str],
                        window: int = 30) -> tuple[pd.DataFrame, list[str]]:
    """Build raw, rolling-statistic, and trend features using trailing windows only."""
    if window < 2:
        raise ValueError("window must be at least 2")
    sensors = list(sensor_columns)
    if not sensors:
        raise ValueError("At least one sensor column is required")

    framed = rolling_window_features(df, sensors, window=window)
    feature_columns = sensors + [
        column
        for column in framed.columns
        if any(column.startswith(f"{sensor}_") and
               column.endswith((f"mean_{window}", f"std_{window}",
                                f"min_{window}", f"max_{window}",
                                f"trend_{window}"))
               for sensor in sensors)
    ]
    feature_columns = list(dict.fromkeys(feature_columns))
    if "rul" in framed.columns:
        framed["rul"] = pd.to_numeric(framed["rul"], errors="coerce")
    return framed, feature_columns


def make_model(model_name: str, random_state: int = 42) -> object:
    """Create a named reproducible estimator behind a leakage-safe preprocessing pipeline."""
    if model_name == "random_forest":
        regressor = RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        )
    elif model_name == "gradient_boosting":
        regressor = GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,
            random_state=random_state,
        )
    else:
        raise ValueError("model_name must be 'random_forest' or 'gradient_boosting'")

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", regressor),
    ])


def evaluate_predictions(y_true: Iterable[float], y_pred: Iterable[float]) -> tuple[float, float, float]:
    """Compute RMSE, MAE, and asymmetric NASA score."""
    truth = np.asarray(list(y_true), dtype=float)
    prediction = np.asarray(list(y_pred), dtype=float)
    if truth.shape != prediction.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if np.isnan(truth).any() or np.isnan(prediction).any():
        raise ValueError("Evaluation values cannot contain NaN")
    rmse = float(np.sqrt(mean_squared_error(truth, prediction)))
    mae = float(mean_absolute_error(truth, prediction))
    return rmse, mae, nasa_rul_score(truth, prediction)


def train_rul_models(df: pd.DataFrame, sensor_columns: Iterable[str],
                     window: int = 30, rul_cap: int | None = 125,
                     validation_fraction: float = 0.2,
                     random_state: int = 42) -> RULArtifact:
    """Fit Random Forest and Gradient Boosting on engine-separated validation data."""
    if "unit_id" not in df.columns or "rul" not in df.columns:
        raise ValueError("Training frame requires unit_id and rul columns")

    framed, feature_columns = build_feature_frame(df, sensor_columns, window)
    if rul_cap is not None:
        if rul_cap < 1:
            raise ValueError("rul_cap must be positive")
        framed["rul"] = framed["rul"].clip(upper=rul_cap)

    framed = framed.replace([np.inf, -np.inf], np.nan)
    train_df, validation_df = engine_level_split(
        framed,
        validation_fraction=validation_fraction,
        random_state=random_state,
    )

    train_df = train_df.dropna(subset=["rul"])
    validation_df = validation_df.dropna(subset=["rul"])
    if train_df.empty or validation_df.empty:
        raise ValueError("Insufficient labeled rows for RUL training")

    X_train = train_df[feature_columns]
    y_train = train_df["rul"]
    X_validation = validation_df[feature_columns]
    y_validation = validation_df["rul"]

    evaluations: list[RULEvaluation] = []
    fitted: dict[str, object] = {}
    for model_name in ("random_forest", "gradient_boosting"):
        model = make_model(model_name, random_state=random_state)
        model.fit(X_train, y_train)
        prediction = model.predict(X_validation)
        rmse, mae, nasa_score = evaluate_predictions(y_validation, prediction)
        evaluations.append(RULEvaluation(model_name, rmse, mae, nasa_score))
        fitted[model_name] = model

    selected = min(evaluations, key=lambda result: (result.rmse, result.mae, result.nasa_score))
    sensors = list(sensor_columns)
    return RULArtifact(
        model=fitted[selected.model_name],
        feature_columns=feature_columns,
        sensor_columns=sensors,
        window=window,
        rul_cap=rul_cap,
        selected_model_name=selected.model_name,
        evaluations=evaluations,
    )


def predict_rul(artifact: RULArtifact, df: pd.DataFrame) -> pd.DataFrame:
    """Load an artifact-style object and generate RUL predictions for each row."""
    missing_sensors = [column for column in artifact.sensor_columns if column not in df.columns]
    if missing_sensors:
        raise ValueError(f"Missing prediction features: {missing_sensors}")

    framed, _ = build_feature_frame(df, artifact.sensor_columns, artifact.window)
    missing = [column for column in artifact.feature_columns if column not in framed.columns]
    if missing:
        raise ValueError(f"Missing prediction features: {missing}")

    prediction = artifact.model.predict(framed[artifact.feature_columns])
    out = framed.copy()
    out["predicted_rul"] = np.maximum(prediction, 0.0)
    if artifact.rul_cap is not None:
        out["predicted_rul"] = out["predicted_rul"].clip(upper=artifact.rul_cap)
    return out


def save_rul_artifact(artifact: RULArtifact, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)
    return path


def load_rul_artifact(path: str | Path) -> RULArtifact:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"RUL model artifact not found: {path}")
    artifact = joblib.load(path)
    if not isinstance(artifact, RULArtifact):
        raise ValueError("File does not contain an AeroPulse RULArtifact")
    return artifact
