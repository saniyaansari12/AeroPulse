"""Predictive-maintenance dashboard for the saved AeroPulse RUL model."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from aeropulse.ml.rul import (
    load_rul_artifact,
    predict_rul,
    save_rul_artifact,
    train_rul_models,
)
from aeropulse.simulator import simulate_fleet

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "synthetic_rul_demo.joblib"
SENSOR_COLUMNS = ["n1_pct", "n2_pct", "egt_c", "p3_kpa", "fuel_flow_kgh", "vib_mms"]


def _style_figure(figure: go.Figure, height: int = 340) -> go.Figure:
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1625",
        plot_bgcolor="#0b1625",
        font={"color": "#e8eef7", "family": "Arial, sans-serif"},
        height=height,
        margin={"l": 18, "r": 18, "t": 54, "b": 24},
        legend={"bgcolor": "rgba(0,0,0,0)"},
    )
    figure.update_xaxes(gridcolor="#26364e", zerolinecolor="#26364e")
    figure.update_yaxes(gridcolor="#26364e", zerolinecolor="#26364e")
    return figure


def _condition_band(remaining_fraction: float) -> tuple[str, str]:
    if remaining_fraction <= 0.2:
        return "END OF USEFUL LIFE", "#ed5b52"
    if remaining_fraction <= 0.4:
        return "ADVANCED DEGRADATION", "#f08a45"
    if remaining_fraction <= 0.6:
        return "PROGRESSIVE DEGRADATION", "#f2c14e"
    if remaining_fraction <= 0.8:
        return "EARLY DEGRADATION", "#75c6c2"
    return "HEALTHY HORIZON", "#46c7d5"


def _sensor_importance(artifact) -> pd.DataFrame | None:
    estimator = getattr(artifact.model, "named_steps", {}).get("model")
    values = getattr(estimator, "feature_importances_", None)
    if values is None or len(values) != len(artifact.feature_columns):
        return None

    totals = {
        sensor: sum(
            float(value)
            for feature, value in zip(artifact.feature_columns, values)
            if feature == sensor or feature.startswith(f"{sensor}_")
        )
        for sensor in artifact.sensor_columns
    }
    return pd.DataFrame({"sensor": list(totals), "importance": list(totals.values())}) \
        .sort_values("importance", ascending=True)


st.set_page_config(page_title="RUL Prediction", page_icon="AP", layout="wide")
st.markdown("""
<style>
:root { --navy:#07111f; --surface:#101b2d; --surface2:#16243a; --cyan:#46c7d5; --blue:#338ced; --text:#e8eef7; --muted:#9aa6ba; --grid:#26364e; }
html, body, [data-testid="stAppViewContainer"] { background:var(--navy); color:var(--text); }
[data-testid="stSidebar"] { background:#0b1625; border-right:1px solid #1b2a40; }
.rul-header { display:flex; justify-content:space-between; align-items:flex-start; border-bottom:1px solid #20324a; padding:4px 0 16px; margin-bottom:18px; }
.rul-title { font-size:28px; font-weight:700; }
.rul-subtitle { color:var(--muted); margin-top:3px; }
.model-tag { color:var(--cyan); border:1px solid #286273; padding:6px 10px; font-size:11px; letter-spacing:1px; }
.section-kicker { color:var(--cyan); font-size:11px; letter-spacing:1px; text-transform:uppercase; margin:4px 0 8px; }
.condition-state { padding:12px 14px; border-left:3px solid var(--state); background:#101b2d; font-weight:700; letter-spacing:.5px; }
@media(max-width:700px) { .model-tag { display:none; } }
</style>
""", unsafe_allow_html=True)
st.markdown("""
<div class="rul-header"><div><div class="rul-title">Remaining Useful Life</div>
<div class="rul-subtitle">Predictive maintenance · engine condition and model diagnostics</div></div>
<div class="model-tag">RUL ENGINEERING CONSOLE</div></div>
""", unsafe_allow_html=True)
st.warning("Educational demonstration only. These estimates are not aircraft failure forecasts, maintenance instructions, or airworthiness assessments.")

st.markdown("<div class='section-kicker'>Model readiness and training</div>", unsafe_allow_html=True)
status_columns = st.columns([1, 2, 2])
status_columns[0].metric("Artifact status", "READY" if MODEL_PATH.is_file() else "NOT TRAINED")
status_columns[1].metric("Training source", "Synthetic demonstration")
status_columns[2].metric("Artifact", "models/synthetic_rul_demo.joblib")
st.caption("The demonstration model uses simulator-generated trajectories; it is not trained on official NASA C-MAPSS data.")

with st.expander("Training dataset and feature configuration"):
    st.write("Training fleet: **20 simulated engines** · fixed demonstration seed: **42** · target: each simulated engine's remaining cycles.")
    st.write("Sensor inputs: **" + ", ".join(SENSOR_COLUMNS) + "** · trailing feature window: **10 cycles** · validation split is engine-separated.")

if st.button("Train Demonstration Model", type="primary", icon="⚙️"):
    progress = st.progress(0, text="Generating reproducible synthetic fleet…")
    status = st.empty()
    try:
        training_fleet = simulate_fleet(n_engines=20, seed=42)
        training_fleet["unit_id"] = training_fleet["engine_id"]
        training_fleet["rul"] = (
            training_fleet.groupby("unit_id")["cycle"].transform("max")
            - training_fleet["cycle"]
        )
        progress.progress(25, text=f"Prepared {len(training_fleet):,} synthetic observations…")
        trained_artifact = train_rul_models(
            training_fleet,
            SENSOR_COLUMNS,
            window=10,
            rul_cap=125,
            validation_fraction=0.2,
            random_state=42,
        )
        progress.progress(85, text="Saving evaluated model artifact…")
        save_rul_artifact(trained_artifact, MODEL_PATH)
        progress.progress(100, text="Synthetic demonstration model ready")
        status.success(f"Saved {trained_artifact.selected_model_name} artifact using the existing project pipeline.")
    except (ValueError, OSError) as exc:
        progress.empty()
        status.error(f"Training did not complete: {exc}")

artifact = None
if MODEL_PATH.is_file():
    try:
        artifact = load_rul_artifact(MODEL_PATH)
    except (OSError, ValueError) as exc:
        st.error(f"The saved artifact could not be loaded: {exc}")

if artifact is not None:
    st.caption(f"Active estimator: {artifact.selected_model_name.replace('_', ' ').title()} · feature window: {artifact.window} cycles · no calibrated confidence estimate is available.")
    engine_id = st.slider("Simulated engine", min_value=1, max_value=20, value=1)
    fleet = simulate_fleet(n_engines=20, seed=42)
    frame = fleet[fleet["engine_id"] == engine_id].copy()
    try:
        result = predict_rul(artifact, frame)
    except ValueError as exc:
        st.error(f"Prediction could not be generated: {exc}")
        st.stop()

    actual_column = "simulator_target_rul"
    result[actual_column] = result.groupby("engine_id")["cycle"].transform("max") - result["cycle"]
    if artifact.rul_cap is not None:
        result[actual_column] = result[actual_column].clip(upper=artifact.rul_cap)
    latest = result.iloc[-1]
    rul_cap = float(artifact.rul_cap or max(1.0, result["predicted_rul"].max()))
    predicted_rul = float(latest["predicted_rul"])
    remaining_fraction = min(1.0, max(0.0, predicted_rul / max(rul_cap, 1.0)))
    condition, condition_color = _condition_band(remaining_fraction)

    st.markdown("<div class='section-kicker'>Engine condition estimate</div>", unsafe_allow_html=True)
    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=predicted_rul,
        number={"suffix": " cycles", "valueformat": ".1f", "font": {"size": 34, "color": "#e8eef7"}},
        title={"text": f"Predicted remaining cycles · Engine {engine_id}", "font": {"size": 15, "color": "#9aa6ba"}},
        gauge={
            "axis": {"range": [0, rul_cap], "tickcolor": "#9aa6ba", "dtick": max(1, int(rul_cap / 5))},
            "bar": {"color": condition_color, "thickness": 0.28},
            "bgcolor": "#101b2d",
            "bordercolor": "#26364e",
            "steps": [
                {"range": [0, rul_cap * 0.2], "color": "#492b32"},
                {"range": [rul_cap * 0.2, rul_cap * 0.4], "color": "#4a342d"},
                {"range": [rul_cap * 0.4, rul_cap * 0.6], "color": "#48402b"},
                {"range": [rul_cap * 0.6, rul_cap * 0.8], "color": "#254044"},
                {"range": [rul_cap * 0.8, rul_cap], "color": "#1c3e4b"},
            ],
            "threshold": {"line": {"color": "#e8eef7", "width": 3}, "thickness": 0.8, "value": predicted_rul},
        },
    ))
    gauge.update_layout(paper_bgcolor="#0b1625", font={"color": "#e8eef7"}, height=300,
                        margin={"l": 24, "r": 24, "t": 54, "b": 8})
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        st.plotly_chart(gauge, use_container_width=True)
    with right:
        st.markdown(f"<div class='condition-state' style='--state:{condition_color}'>{condition}</div>", unsafe_allow_html=True)
        st.metric("Predicted remaining cycles", f"{predicted_rul:.1f}", delta=f"Cycle {int(latest['cycle'])}", delta_color="off")
        st.progress(remaining_fraction, text=f"Estimated remaining-life share: {remaining_fraction:.0%}")
        st.caption("The condition band is derived from predicted RUL relative to the model's configured cap; it is not a calibrated classifier or confidence estimate.")

    st.markdown("<div class='section-kicker'>Prediction behavior · synthetic simulator target</div>", unsafe_allow_html=True)
    prediction_fig = go.Figure()
    prediction_fig.add_trace(go.Scatter(
        x=result["cycle"], y=result[actual_column], mode="lines",
        name="Known simulator target", line={"color": "#46c7d5", "width": 2},
    ))
    prediction_fig.add_trace(go.Scatter(
        x=result["cycle"], y=result["predicted_rul"], mode="lines",
        name="Model prediction", line={"color": "#ff9b55", "width": 2.5},
    ))
    prediction_fig.update_layout(title="Predicted versus simulator target RUL",
                                 xaxis_title="Operating cycle", yaxis_title="Remaining cycles")
    error_fig = go.Figure(go.Scatter(
        x=result["cycle"], y=result["predicted_rul"] - result[actual_column], mode="lines",
        line={"color": "#f08a45", "width": 2}, fill="tozeroy", name="Prediction error",
    ))
    error_fig.add_hline(y=0, line_color="#9aa6ba", line_dash="dash")
    error_fig.update_layout(title="Prediction error over operating cycles",
                            xaxis_title="Operating cycle", yaxis_title="Predicted − target (cycles)")
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        st.plotly_chart(_style_figure(prediction_fig), use_container_width=True)
    with right:
        st.plotly_chart(_style_figure(error_fig), use_container_width=True)

    scatter = go.Figure(go.Scatter(
        x=result[actual_column], y=result["predicted_rul"], mode="markers",
        marker={"color": result["cycle"], "colorscale": "Blues", "size": 7,
                "colorbar": {"title": "Cycle"}},
        hovertemplate="Target: %{x:.1f}<br>Predicted: %{y:.1f}<extra></extra>",
        name="Synthetic trajectory",
    ))
    max_value = max(float(result[actual_column].max()), float(result["predicted_rul"].max()), 1.0)
    scatter.add_trace(go.Scatter(x=[0, max_value], y=[0, max_value], mode="lines",
                                 name="Ideal agreement", line={"color": "#9aa6ba", "dash": "dash"}))
    scatter.update_layout(title="Actual versus predicted · synthetic trajectory",
                          xaxis_title="Known simulator target (cycles)",
                          yaxis_title="Model prediction (cycles)")
    st.plotly_chart(_style_figure(scatter), use_container_width=True)

    st.markdown("<div class='section-kicker'>Model validation</div>", unsafe_allow_html=True)
    selected_evaluation = next(
        (evaluation for evaluation in artifact.evaluations
         if evaluation.model_name == artifact.selected_model_name),
        None,
    )
    if selected_evaluation:
        metrics = st.columns(3)
        metrics[0].metric("Validation MAE", f"{selected_evaluation.mae:.3f} cycles")
        metrics[1].metric("Validation RMSE", f"{selected_evaluation.rmse:.3f} cycles")
        metrics[2].metric("NASA score", f"{selected_evaluation.nasa_score:.3f}")
        st.caption("Metrics are persisted from the engine-separated synthetic validation split. R-squared and calibrated confidence were not calculated.")

    evaluation_table = pd.DataFrame([
        {"Model": evaluation.model_name.replace("_", " ").title(),
         "MAE (cycles)": evaluation.mae,
         "RMSE (cycles)": evaluation.rmse,
         "NASA score": evaluation.nasa_score,
         "Selected": evaluation.model_name == artifact.selected_model_name}
        for evaluation in artifact.evaluations
    ])
    st.dataframe(evaluation_table, hide_index=True, use_container_width=True)

    importance = _sensor_importance(artifact)
    if importance is not None:
        importance_fig = go.Figure(go.Bar(
            x=importance["importance"], y=importance["sensor"], orientation="h",
            marker_color="#338ced",
            hovertemplate="%{y}<br>Summed tree importance: %{x:.3f}<extra></extra>",
        ))
        importance_fig.update_layout(title="Sensor contribution · aggregated tree feature importance",
                                     xaxis_title="Summed feature importance", yaxis_title="")
        st.plotly_chart(_style_figure(importance_fig, 320), use_container_width=True)
        st.caption("Importance is the trained tree estimator's feature_importances_, summed across raw and rolling features for each sensor; it is not causal attribution.")

    st.markdown("<div class='section-kicker'>Sensor telemetry</div>", unsafe_allow_html=True)
    sensor_fig = go.Figure()
    for sensor in artifact.sensor_columns:
        sensor_fig.add_trace(go.Scatter(x=result["cycle"], y=result[sensor], mode="lines", name=sensor))
    sensor_fig.update_layout(title=f"Supporting sensor history · Engine {engine_id}",
                             xaxis_title="Operating cycle", yaxis_title="Sensor reading")
    st.plotly_chart(_style_figure(sensor_fig), use_container_width=True)
    with st.expander("Prediction and sensor records"):
        visible_columns = ["engine_id", "cycle", *artifact.sensor_columns, "predicted_rul", actual_column]
        st.dataframe(result[visible_columns].tail(100), use_container_width=True)
    st.download_button(
        "Download predictions",
        result.to_csv(index=False).encode("utf-8"),
        file_name=f"engine_{engine_id}_rul_predictions.csv",
        mime="text/csv",
    )
elif not MODEL_PATH.is_file():
    st.info("No saved model artifact exists yet. The training control above creates the synthetic demonstration artifact at the existing project path.")
