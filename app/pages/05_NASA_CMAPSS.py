"""Interactive NASA C-MAPSS engine degradation analysis page."""
from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from aeropulse.data.nasa import load_cmapss, load_cmapss_rul

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "datasets" / "raw"

SENSOR_LABELS = {
    "sensor_1": "T2 · Fan inlet temperature",
    "sensor_2": "T24 · LPC outlet temperature",
    "sensor_3": "T30 · HPC outlet temperature",
    "sensor_4": "T50 · LPT outlet temperature",
    "sensor_5": "P2 · Fan inlet pressure",
    "sensor_6": "P15 · Bypass-duct pressure",
    "sensor_7": "P30 · HPC outlet pressure",
    "sensor_8": "Nf · Fan speed",
    "sensor_9": "Nc · Core speed",
    "sensor_10": "epr · Engine pressure ratio",
    "sensor_11": "Ps30 · HPC static pressure",
    "sensor_12": "phi · Fuel flow / HPC static pressure",
    "sensor_13": "NRf · Corrected fan speed",
    "sensor_14": "NRc · Corrected core speed",
    "sensor_15": "BPR · Bypass ratio",
    "sensor_16": "farB · Burner fuel-air ratio",
    "sensor_17": "htBleed · Bleed enthalpy",
    "sensor_18": "Nf_dmd · Demanded fan speed",
    "sensor_19": "PCNfR_dmd · Demanded corrected fan speed",
    "sensor_20": "W31 · HPT coolant bleed",
    "sensor_21": "W32 · LPT coolant bleed",
}


def _file_path(name: str, subset: str) -> Path | None:
    candidates = (RAW_DIR / name, RAW_DIR / subset / name)
    return next((path for path in candidates if path.is_file()), None)


def _style_figure(figure: go.Figure, height: int = 360) -> go.Figure:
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


st.set_page_config(page_title="NASA C-MAPSS", page_icon="AP", layout="wide")
st.markdown("""
<style>
:root { --navy:#07111f; --surface:#101b2d; --surface2:#16243a; --cyan:#46c7d5; --blue:#338ced; --text:#e8eef7; --muted:#9aa6ba; --grid:#26364e; }
html, body, [data-testid="stAppViewContainer"] { background:var(--navy); color:var(--text); }
[data-testid="stSidebar"] { background:#0b1625; border-right:1px solid #1b2a40; }
.lab-header { display:flex; justify-content:space-between; align-items:flex-start; border-bottom:1px solid #20324a; padding:4px 0 16px; margin-bottom:18px; }
.lab-title { font-size:28px; font-weight:700; }
.lab-subtitle { color:var(--muted); margin-top:3px; }
.lab-tag { color:var(--cyan); border:1px solid #286273; padding:6px 10px; font-size:11px; letter-spacing:1px; }
.life-track { display:grid; grid-template-columns:repeat(5,1fr); margin:18px 0 26px; border:1px solid #20324a; background:#0b1625; }
.life-stage { min-height:82px; padding:14px 12px; border-right:1px solid #20324a; position:relative; }
.life-stage:last-child { border-right:0; }
.life-stage:before { content:""; display:block; height:3px; margin:-14px -12px 12px; background:var(--stage); }
.life-stage strong { display:block; color:var(--text); font-size:13px; }
.life-stage span { color:var(--muted); font-size:11px; }
.section-kicker { color:var(--cyan); font-size:11px; letter-spacing:1px; text-transform:uppercase; margin:4px 0 8px; }
@media(max-width:700px) { .life-track { grid-template-columns:1fr; } .life-stage { border-right:0; border-bottom:1px solid #20324a; } .lab-tag { display:none; } }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="lab-header"><div><div class="lab-title">C-MAPSS Degradation Laboratory</div>
<div class="lab-subtitle">Fleet condition analysis · NASA turbofan run-to-failure benchmark</div></div>
<div class="lab-tag">ENGINEERING ANALYSIS</div></div>
""", unsafe_allow_html=True)

st.markdown("<div class='section-kicker'>Engine lifecycle · conceptual progression</div>", unsafe_allow_html=True)
st.markdown("""
<div class="life-track">
  <div class="life-stage" style="--stage:#46c7d5"><strong>Healthy operation</strong><span>Stable baseline behavior</span></div>
  <div class="life-stage" style="--stage:#75c6c2"><strong>Early degradation</strong><span>Subtle sensor drift</span></div>
  <div class="life-stage" style="--stage:#f2c14e"><strong>Progressive degradation</strong><span>Trends become persistent</span></div>
  <div class="life-stage" style="--stage:#f08a45"><strong>Advanced degradation</strong><span>Elevated condition concern</span></div>
  <div class="life-stage" style="--stage:#ed5b52"><strong>End of useful life</strong><span>Run-to-failure endpoint</span></div>
</div>
""", unsafe_allow_html=True)
st.caption("Lifecycle stages are a conceptual guide. Cycle positions and sensor evidence below appear only for loaded official files.")

with st.sidebar:
    st.header("Dataset controls")
    subset = st.selectbox("Dataset subset", ["FD001", "FD002", "FD003", "FD004"])
    split = st.radio("Data split", ["train", "test"], horizontal=True)

required_files = {
    "Training trajectories": f"train_{subset}.txt",
    "Test trajectories": f"test_{subset}.txt",
    "Test RUL labels": f"RUL_{subset}.txt",
}
found_files = {label: _file_path(name, subset) for label, name in required_files.items()}
selected_file = found_files["Training trajectories" if split == "train" else "Test trajectories"]

st.markdown("<div class='section-kicker'>Dataset status</div>", unsafe_allow_html=True)
status_columns = st.columns(3)
for column, (label, path) in zip(status_columns, found_files.items()):
    with column:
        st.metric(label, "FOUND" if path else "MISSING")
        st.caption(str(path.relative_to(ROOT)) if path else f"datasets/raw/{required_files[label]}")

with st.expander("Install official NASA files", expanded=selected_file is None):
    st.write(f"Selected subset: **{subset}** · selected split: **{split}**")
    st.write("Place the unmodified official files in `datasets/raw/`. The selected trajectory file is required for analysis; `RUL_" + subset + ".txt` contains official test labels.")
    st.code("\n".join(f"datasets/raw/{name}" for name in required_files.values()), language="text")
    st.caption("No synthetic data is substituted for missing benchmark files.")

frame = None
load_error = None
if selected_file:
    try:
        frame = load_cmapss(RAW_DIR, subset=subset, split=split)
    except (FileNotFoundError, ValueError) as exc:
        load_error = str(exc)
if load_error:
    st.error(f"The selected file could not be loaded: {load_error}")

if frame is None:
    st.info(f"Official {subset} {split} data is not available. Install the files above to activate fleet and sensor analysis.")
else:
    engine_ids = sorted(frame["unit_id"].unique().tolist())
    sensor_columns = [column for column in frame.columns if column.startswith("sensor_")]
    setting_columns = [column for column in frame.columns if column.startswith("setting_")]

    st.markdown("<div class='section-kicker'>Fleet overview</div>", unsafe_allow_html=True)
    metric_columns = st.columns(4)
    metric_columns[0].metric("Engines", f"{frame['unit_id'].nunique():,}")
    metric_columns[1].metric("Operating cycles", f"{len(frame):,}")
    metric_columns[2].metric("Cycle span", f"{frame['cycle'].min()}–{frame['cycle'].max()}")
    metric_columns[3].metric("Subset / split", f"{subset} · {split.upper()}")

    sensor_label = st.selectbox(
        "Sensor channel",
        sensor_columns,
        format_func=lambda column: f"{column} · {SENSOR_LABELS.get(column, 'C-MAPSS measurement')}",
    )
    selected_engine = st.selectbox("Focus engine", engine_ids)
    default_engines = engine_ids[: min(5, len(engine_ids))]
    comparison_engines = st.multiselect(
        "Compare engines", engine_ids, default=default_engines,
    )
    selected_frame = frame[frame["unit_id"] == selected_engine].sort_values("cycle")

    trend = go.Figure()
    trend.add_trace(go.Scatter(
        x=selected_frame["cycle"], y=selected_frame[sensor_label],
        mode="lines", name=f"Engine {selected_engine}",
        line={"color": "#46c7d5", "width": 2.5},
    ))
    trend.update_layout(title=f"{SENSOR_LABELS.get(sensor_label, sensor_label)} · Engine {selected_engine}",
                        xaxis_title="Operating cycle", yaxis_title=sensor_label)

    fleet_trend = go.Figure()
    for engine_id in comparison_engines:
        engine = frame[frame["unit_id"] == engine_id].sort_values("cycle")
        fleet_trend.add_trace(go.Scatter(
            x=engine["cycle"], y=engine[sensor_label], mode="lines",
            name=f"Engine {engine_id}", opacity=0.82,
        ))
    fleet_trend.update_layout(title="Selected-engine sensor comparison",
                              xaxis_title="Operating cycle", yaxis_title=sensor_label)
    _style_figure(trend)
    _style_figure(fleet_trend)
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.plotly_chart(trend, use_container_width=True)
    with right:
        st.plotly_chart(fleet_trend, use_container_width=True)

    st.markdown("<div class='section-kicker'>Fleet trajectories and sensor relationships</div>", unsafe_allow_html=True)
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        duration = frame.groupby("unit_id", as_index=False)["cycle"].max()
        duration = duration.sort_values("cycle", ascending=True)
        fleet_fig = go.Figure(go.Bar(
            x=duration["cycle"], y=duration["unit_id"].astype(str), orientation="h",
            marker={"color": duration["cycle"], "colorscale": [[0, "#338ced"], [1, "#ed7045"]]},
            hovertemplate="Engine %{y}<br>Observed cycles: %{x}<extra></extra>",
        ))
        fleet_fig.update_layout(title="Observed operating duration by engine",
                                xaxis_title="Last observed cycle", yaxis_title="Engine ID")
        st.plotly_chart(_style_figure(fleet_fig, max(360, min(620, 150 + 18 * len(duration)))), use_container_width=True)
    with right:
        correlation = frame[sensor_columns].corr()
        heatmap = go.Figure(go.Heatmap(
            z=correlation.to_numpy(), x=sensor_columns, y=sensor_columns,
            zmin=-1, zmax=1, colorscale="RdBu", colorbar={"title": "r"},
            hovertemplate="%{x} × %{y}<br>Correlation: %{z:.2f}<extra></extra>",
        ))
        heatmap.update_layout(title="Sensor correlation matrix", xaxis_title="", yaxis_title="")
        st.plotly_chart(_style_figure(heatmap, 460), use_container_width=True)

    setting = st.selectbox("Operating condition channel", setting_columns)
    condition_fig = go.Figure()
    for engine_id in comparison_engines:
        engine = frame[frame["unit_id"] == engine_id].sort_values("cycle")
        condition_fig.add_trace(go.Scatter(
            x=engine["cycle"], y=engine[setting], mode="lines",
            name=f"Engine {engine_id}", opacity=0.8,
        ))
    condition_fig.update_layout(title=f"{setting} across selected engines",
                               xaxis_title="Operating cycle", yaxis_title=setting)
    st.plotly_chart(_style_figure(condition_fig, 320), use_container_width=True)
    st.caption("C-MAPSS source columns are retained as sensor_1–sensor_21 and setting_1–setting_3; channel labels above map the canonical sensor order.")

    if split == "test" and found_files["Test RUL labels"]:
        try:
            rul_labels = load_cmapss_rul(RAW_DIR, subset=subset)
            st.caption(f"Official end-of-test RUL labels loaded for {len(rul_labels):,} engines.")
        except (FileNotFoundError, ValueError) as exc:
            st.warning(f"Test RUL labels could not be read: {exc}")

    with st.expander(f"Engine {selected_engine} records"):
        st.dataframe(selected_frame.tail(100), use_container_width=True)
    st.download_button(
        "Download loaded data",
        frame.to_csv(index=False).encode("utf-8"),
        file_name=f"{subset}_{split}.csv",
        mime="text/csv",
    )
