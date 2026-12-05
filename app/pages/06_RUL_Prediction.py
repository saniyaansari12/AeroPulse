"""Streamlit RUL prediction page using a saved AeroPulse model artifact."""

import os
import sys

import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from aeropulse.ml.rul import load_rul_artifact, predict_rul
from aeropulse.simulator import simulate_fleet

st.set_page_config(page_title="RUL Prediction", layout="wide")
st.title("Remaining Useful Life Prediction")
st.warning(
    "Predictions are for an educational demonstration. They are not actual aircraft "
    "failure forecasts or airworthiness assessments.",
)

model_path = os.path.join(ROOT, "models", "synthetic_rul_demo.joblib")
if not os.path.exists(model_path):
    st.info("No saved model artifact exists yet. Run `python scripts/demo_rul_training.py` first.")
    st.stop()

artifact = load_rul_artifact(model_path)
st.caption(f"Loaded model: {artifact.selected_model_name}")

engine_id = st.slider("Simulated engine", 1, 20, 1)
fleet = simulate_fleet(n_engines=20, seed=42)
frame = fleet[fleet["engine_id"] == engine_id].copy()
try:
    result = predict_rul(artifact, frame)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

latest = result.iloc[-1]
st.metric("Predicted RUL at final simulated cycle", f"{latest['predicted_rul']:.1f} cycles")
st.line_chart(result.set_index("cycle")["predicted_rul"])

st.subheader("Supporting sensor history")
st.dataframe(result[["engine_id", "cycle", *artifact.sensor_columns, "predicted_rul"]].tail(100),
             use_container_width=True)
st.download_button(
    "Download predictions",
    result.to_csv(index=False).encode("utf-8"),
    file_name=f"engine_{engine_id}_rul_predictions.csv",
    mime="text/csv",
)
