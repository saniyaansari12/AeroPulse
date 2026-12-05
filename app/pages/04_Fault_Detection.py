"""Streamlit Phase 4 fault detection page."""

import os
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from aeropulse.maintenance import FaultHistory, FaultConfig, run_fault_detection
from aeropulse.simulator import simulate_fleet

st.set_page_config(page_title="Fault Detection", layout="wide")
st.title("Fault Detection")
st.warning(
    "Educational prototype using simulated data and demonstration thresholds. "
    "Results are not confirmed mechanical faults or maintenance guidance.",
)

with st.sidebar:
    st.header("Detection settings")
    engine_id = st.number_input("Engine ID", 1, 20, 1)
    z_threshold = st.number_input("Z-score warning threshold", 1.0, 10.0, 3.0, 0.1)
    z_critical = st.number_input("Z-score critical threshold", z_threshold, 15.0, 4.5, 0.1)
    contamination = st.slider("Isolation Forest contamination", 0.01, 0.50, 0.05, 0.01)
    run_if = st.checkbox("Run Isolation Forest", True)

fleet = simulate_fleet(n_engines=10, seed=7)
frame = fleet[fleet["engine_id"] == engine_id].copy()
config = FaultConfig(
    z_threshold=float(z_threshold),
    z_critical=float(z_critical),
    contamination=float(contamination),
)

try:
    report = run_fault_detection(frame, config=config, run_isolation=run_if)
except Exception as exc:
    st.error(str(exc))
    st.stop()

severity_names = report.severities.map({0: "NORMAL", 1: "WARNING", 2: "CRITICAL"})
counts = severity_names.value_counts()

col1, col2, col3 = st.columns(3)
col1.metric("Normal", int(counts.get("NORMAL", 0)))
col2.metric("Warning", int(counts.get("WARNING", 0)))
col3.metric("Critical", int(counts.get("CRITICAL", 0)))

channel = st.selectbox("Sensor", [spec.column for spec in report.channels.values()])
fig = go.Figure()
fig.add_trace(go.Scatter(x=frame["cycle"], y=frame[channel], mode="lines", name="Reading"))
fig.update_layout(title=channel, xaxis_title="Flight cycle", yaxis_title="Value", template="plotly_dark")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Detected events")
if report.events.empty:
    st.info("No warning or critical events detected.")
else:
    st.dataframe(report.events, use_container_width=True)

history = FaultHistory()
history.record(report.events)
st.caption(f"Persistent history: {len(history)} events")

if not report.events.empty:
    st.download_button(
        "Download events CSV",
        report.events.to_csv(index=False).encode("utf-8"),
        file_name=f"engine_{engine_id}_fault_events.csv",
        mime="text/csv",
    )
