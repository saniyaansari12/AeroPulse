"""NASA C-MAPSS data loading and visualization page."""

import os
import sys

import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from aeropulse.data.nasa import load_cmapss
from aeropulse.viz.cmapss import sensor_history_figure

st.set_page_config(page_title="NASA C-MAPSS", layout="wide")
st.title("NASA C-MAPSS")
st.caption("Public run-to-failure benchmark data when official files are locally installed")

subset = st.selectbox("Dataset subset", ["FD001", "FD002", "FD003", "FD004"])
split = st.radio("Data split", ["train", "test"], horizontal=True)
raw_dir = os.path.join(ROOT, "datasets", "raw")

try:
    frame = load_cmapss(raw_dir, subset=subset, split=split)
except FileNotFoundError as exc:
    st.info(str(exc))
    st.code(
        f"datasets/raw/train_{subset}.txt\ndatasets/raw/test_{subset}.txt\ndatasets/raw/RUL_{subset}.txt",
        language="text",
    )
    st.stop()

st.metric("Observations", f"{len(frame):,}")
st.metric("Engines", frame["unit_id"].nunique())
engine_id = st.selectbox("Engine", sorted(frame["unit_id"].unique()))
sensor_columns = [column for column in frame.columns if column.startswith("sensor_")]
sensor = st.selectbox("Sensor", sensor_columns)
st.plotly_chart(sensor_history_figure(frame, int(engine_id), sensor), use_container_width=True)
st.dataframe(frame[frame["unit_id"] == engine_id].tail(100), use_container_width=True)

csv = frame.to_csv(index=False).encode("utf-8")
st.download_button("Download loaded data", csv, file_name=f"{subset}_{split}.csv", mime="text/csv")
