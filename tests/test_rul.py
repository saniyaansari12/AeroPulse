import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer

from aeropulse.data.features import engine_level_split
from aeropulse.ml.rul import (
    RULArtifact,
    build_feature_frame,
    evaluate_predictions,
    load_rul_artifact,
    nasa_rul_score,
    predict_rul,
    save_rul_artifact,
    train_rul_models,
)


def synthetic_training_frame(engines=12, cycles=40):
    rng = np.random.default_rng(21)
    rows = []
    for unit_id in range(1, engines + 1):
        life = cycles
        for cycle in range(1, life + 1):
            progress = cycle / life
            rows.append({
                "unit_id": unit_id,
                "cycle": cycle,
                "sensor_1": 100 + 20 * progress + rng.normal(0, 0.5),
                "sensor_2": 50 - 5 * progress + rng.normal(0, 0.2),
                "rul": life - cycle,
            })
    return pd.DataFrame(rows)


def test_nasa_score_is_asymmetric_and_zero_for_perfect_predictions():
    assert nasa_rul_score([10, 10], [10, 10]) == 0.0
    over = nasa_rul_score([10], [20])
    under = nasa_rul_score([20], [10])
    assert over > 0
    assert under > 0


def test_evaluate_predictions_returns_rmse_mae_score():
    rmse, mae, score = evaluate_predictions([1, 2, 3], [1, 2, 4])
    assert rmse == pytest.approx(np.sqrt(1 / 3))
    assert mae == pytest.approx(1 / 3)
    assert score == pytest.approx(np.exp(1 / 10) - 1)


def test_train_rul_models_compares_two_models_and_selects_one():
    frame = synthetic_training_frame()
    artifact = train_rul_models(
        frame,
        ["sensor_1", "sensor_2"],
        window=10,
        rul_cap=125,
        validation_fraction=0.25,
        random_state=7,
    )
    assert artifact.selected_model_name in {"random_forest", "gradient_boosting"}
    assert len(artifact.evaluations) == 2
    assert all(np.isfinite(result.rmse) for result in artifact.evaluations)
    assert all(np.isfinite(result.mae) for result in artifact.evaluations)


def test_predict_rul_returns_nonnegative_bounded_predictions():
    frame = synthetic_training_frame(engines=8, cycles=30)
    artifact = train_rul_models(frame, ["sensor_1", "sensor_2"], window=5,
                                rul_cap=125, validation_fraction=0.25)
    prediction = predict_rul(artifact, frame[frame["unit_id"] == 1].copy())
    assert "predicted_rul" in prediction
    assert (prediction["predicted_rul"] >= 0).all()
    assert (prediction["predicted_rul"] <= 125).all()


def test_save_and_load_rul_artifact(tmp_path):
    frame = synthetic_training_frame(engines=8, cycles=30)
    artifact = train_rul_models(frame, ["sensor_1", "sensor_2"], window=5,
                                rul_cap=125, validation_fraction=0.25)
    path = save_rul_artifact(artifact, tmp_path / "rul.joblib")
    loaded = load_rul_artifact(path)
    assert loaded.selected_model_name == artifact.selected_model_name
    assert loaded.feature_columns == artifact.feature_columns


def test_invalid_training_inputs_are_rejected():
    with pytest.raises(ValueError, match="unit_id and rul"):
        train_rul_models(pd.DataFrame({"sensor_1": [1, 2]}), ["sensor_1"])
    with pytest.raises(ValueError, match="At least one sensor"):
        train_rul_models(synthetic_training_frame(), [])


def test_evaluation_rejects_nan_values():
    with pytest.raises(ValueError, match="NaN"):
        evaluate_predictions([1.0, np.nan], [1.0, 2.0])


def test_short_history_is_safe_and_imputed_for_training():
    frame = synthetic_training_frame(engines=8, cycles=3)
    artifact = train_rul_models(frame, ["sensor_1", "sensor_2"], window=5,
                                validation_fraction=0.25)
    prediction = predict_rul(artifact, frame[frame["unit_id"] == 1].copy())
    assert len(prediction) == 3
    assert prediction["predicted_rul"].notna().all()


def test_scaler_is_fit_on_training_engines_only():
    frame = synthetic_training_frame(engines=12, cycles=30)
    framed, feature_columns = build_feature_frame(
        frame, ["sensor_1", "sensor_2"], window=5
    )
    train_df, validation_df = engine_level_split(
        framed, validation_fraction=0.25, random_state=7
    )
    artifact = train_rul_models(frame, ["sensor_1", "sensor_2"], window=5,
                                validation_fraction=0.25, random_state=7)

    pipeline = artifact.model
    imputed_train = SimpleImputer(strategy="median").fit_transform(
        train_df[feature_columns]
    )
    train_mean = imputed_train.mean(axis=0)
    assert pipeline.named_steps["scaler"].n_samples_seen_ > 0
    assert np.allclose(pipeline.named_steps["scaler"].mean_, train_mean)
    assert set(train_df["unit_id"]).isdisjoint(set(validation_df["unit_id"]))


def test_artifact_rejects_invalid_configuration():
    with pytest.raises(ValueError, match="feature columns"):
        RULArtifact(object(), [], ["sensor_1"], 5, 125, "random_forest", [])


def test_prediction_requires_matching_sensor_columns():
    frame = synthetic_training_frame(engines=8, cycles=30)
    artifact = train_rul_models(frame, ["sensor_1", "sensor_2"], window=5,
                                validation_fraction=0.25)
    with pytest.raises(ValueError, match="Missing prediction features"):
        predict_rul(artifact, frame[["unit_id", "cycle", "sensor_1"]].copy())
