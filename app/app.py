"""AeroPulse Streamlit dashboard entry point."""

import streamlit as st

st.set_page_config(page_title="AeroPulse", page_icon="AP", layout="wide")

st.title("AeroPulse")
st.caption("Engine-health demonstration using simulated data")

st.info(
    "Use the Fault Detection page to run Phase 4 anomaly detection. "
    "Results are educational and are not maintenance or airworthiness assessments."
)

st.subheader("Available workflows")
st.write("- Interactive animated engine simulation with live telemetry")
st.write("- Fault detection with Z-scores, sudden-change checks, demonstration limits, and Isolation Forest")
st.write("- Fleet simulation and sensor-level processing")
st.write("- NASA C-MAPSS loading and sensor history visualization")
st.write("- Remaining Useful Life prediction using saved machine-learning artifacts")
st.write("- Persistent, de-duplicated fault history")
