"""Interactive simulated-engine health monitoring and fault diagnostics."""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from aeropulse.maintenance import FaultConfig, FaultHistory, run_fault_detection
from aeropulse.simulator import build_engine_trajectory, inject_demo_fault

ROOT = Path(__file__).resolve().parents[2]
LIFE_CYCLES = 180
FAULT_MODES = {
    "Inject overheating": "overheating",
    "Inject excessive vibration": "excessive_vibration",
    "Inject abnormal pressure": "abnormal_pressure",
}
STATUS_COLORS = {"NORMAL": "#39d98a", "WARNING": "#f2b84b", "CRITICAL": "#ff5964"}
INSPECTION_AREAS = {
    "temperature": "Combustor liner, hot-section thermocouples, and cooling-air path",
    "pressure": "Compressor stages, bleed valves, and pressure-sensing lines",
    "vibration": "Fan and turbine balance, bearings, and vibration pickup mounting",
    "rpm": "Fan/core speed pickups and rotating assembly response",
    "fuel": "Fuel metering, flow sensing, and combustor delivery path",
}


def _figure_style(figure: go.Figure, height: int = 340) -> go.Figure:
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1421",
        plot_bgcolor="#101d2d",
        font={"color": "#dce8f4", "family": "Arial, sans-serif"},
        height=height,
        margin={"l": 56, "r": 20, "t": 52, "b": 42},
        legend={"bgcolor": "rgba(0,0,0,0)", "orientation": "h", "y": 1.12},
    )
    figure.update_xaxes(gridcolor="#26384b", zerolinecolor="#31485e")
    figure.update_yaxes(gridcolor="#26384b", zerolinecolor="#31485e")
    return figure


def _channel_level(report, key: str) -> int:
    spec = report.channels.get(key)
    if spec is None or report.df.empty:
        return 0
    index = report.df.index[-1]
    z_value = report.zscores.loc[index, spec.column]
    abs_z = abs(float(z_value)) if pd.notna(z_value) else 0.0
    limit_level = int(report.limit_levels.loc[index, spec.column])
    sudden = bool(report.sudden_flags.loc[index, spec.column])
    if abs_z >= report.config.z_critical or limit_level >= 2:
        return 2
    isolation_alert = False
    if report.isolation is not None:
        isolation_alert = bool(report.isolation.scores.loc[index, "is_anomaly"])
    if abs_z >= report.config.z_threshold or limit_level >= 1 or sudden or isolation_alert:
        return 1
    return 0


def _engine_twin(component_colors: dict[str, str], running: bool) -> str:
    blades = "".join(
        f'<path d="M155 211 C170 170 198 139 214 146 C204 180 184 205 160 219 Z" '
        f'transform="rotate({angle} 155 220)" fill="#b9c9d6" stroke="#62798c" stroke-width="2"/>'
        for angle in range(0, 360, 30)
    )
    compressor_blades = "".join(
        f'<path d="M{x} 169 Q{x + 18} 196 {x + 3} 220 Q{x + 18} 246 {x} 272" '
        'fill="none" stroke="#9eb2c1" stroke-width="5"/>'
        for x in (310, 340, 370, 400, 430, 460, 490)
    )
    turbine_blades = "".join(
        f'<path d="M{x} 177 Q{x + 20} 197 {x + 4} 220 Q{x + 20} 243 {x} 263" '
        'fill="none" stroke="#d49a68" stroke-width="6"/>'
        for x in (805, 840, 875, 910)
    )
    fan_class = "rotor running" if running else "rotor"
    return f"""<!doctype html><html><head><style>
      * {{ box-sizing:border-box; }} html,body {{ margin:0; background:#0b1421; overflow:hidden; }}
    .stage {{ width:100%; height:396px; display:flex; align-items:center; background:
        linear-gradient(rgba(67,190,224,.045) 1px,transparent 1px),
        linear-gradient(90deg,rgba(67,190,224,.045) 1px,transparent 1px),#0b1421;
        background-size:24px 24px; border:1px solid #20354a; border-radius:7px; overflow:hidden; }}
    svg {{ display:block; width:100%; min-width:0; height:auto; max-height:382px; }}
      .case {{ fill:url(#case); stroke:#758a9b; stroke-width:4; }}
      .inner-case {{ fill:#122235; stroke:#536e83; stroke-width:2; }}
      .shaft {{ stroke:#b8c6cf; stroke-width:8; }}
      .metal {{ fill:#6c8291; stroke:#a7bac5; stroke-width:2; }}
      .component {{ filter:drop-shadow(0 0 5px var(--state)); transition:filter .25s ease; }}
      .fan-state {{ --state:{component_colors['fan']}; }}
      .compressor-state {{ --state:{component_colors['compressor']}; }}
      .combustor-state {{ --state:{component_colors['combustor']}; }}
      .turbine-state {{ --state:{component_colors['turbine']}; }}
      .rotor.running {{ transform-box:fill-box; transform-origin:center; animation:spin .72s linear infinite; }}
      .flow {{ fill:none; stroke:#4bd4eb; stroke-width:3; stroke-dasharray:12 15; animation:flow 1.1s linear infinite; }}
      .hot-flow {{ fill:none; stroke:#f28c4c; stroke-width:4; stroke-dasharray:9 13; animation:flow .75s linear infinite; }}
      .label {{ fill:#d5e0e9; font:600 12px Arial,sans-serif; letter-spacing:.8px; }}
      .minor {{ fill:#8da2b5; font:11px Arial,sans-serif; }}
      .leader {{ fill:none; stroke:#537086; stroke-width:1.3; }}
      @keyframes spin {{ to {{ transform:rotate(360deg); }} }}
      @keyframes flow {{ to {{ stroke-dashoffset:-54; }} }}
    </style></head><body><div class="stage"><svg viewBox="0 0 1180 400" role="img" aria-label="Animated turbofan engine digital twin">
      <defs>
        <linearGradient id="case" x1="0" x2="1"><stop stop-color="#263a4d"/><stop offset=".48" stop-color="#758999"/><stop offset=".53" stop-color="#41596c"/><stop offset="1" stop-color="#1c2b3b"/></linearGradient>
        <linearGradient id="hot" x1="0" x2="1"><stop stop-color="#f3bb5a"/><stop offset=".5" stop-color="#ef653f"/><stop offset="1" stop-color="#9c3842"/></linearGradient>
        <radialGradient id="flame"><stop stop-color="#fff2bd"/><stop offset=".4" stop-color="#f28c4c"/><stop offset="1" stop-color="#a72f3c"/></radialGradient>
      </defs>
      <path class="case" d="M243 100 Q440 71 620 96 L760 128 L970 148 L1060 186 L1060 254 L970 292 L760 312 L620 344 Q420 369 243 340 Z"/>
      <path class="inner-case" d="M245 143 Q430 120 610 144 L760 163 L950 182 L1007 200 L1007 240 L950 258 L760 277 L610 296 Q430 320 245 297 Z"/>
      <ellipse cx="155" cy="220" rx="103" ry="139" fill="#0a111a" stroke="#9aabb7" stroke-width="7"/>
      <ellipse cx="155" cy="220" rx="87" ry="121" fill="#31495c" stroke="#c2d0d8" stroke-width="3"/>
      <g class="component fan-state"><g class="{fan_class}"><circle cx="155" cy="220" r="17" fill="#d5e1e7" stroke="#687e8b" stroke-width="3"/>{blades}</g></g>
      <g class="component compressor-state">{compressor_blades}</g>
      <line class="shaft" x1="155" y1="220" x2="1022" y2="220"/>
      <g class="component combustor-state">
        <path d="M600 169 Q675 143 758 169 L758 271 Q675 297 600 271 Z" fill="#283d4d" stroke="#92a6b3" stroke-width="3"/>
        <ellipse cx="680" cy="220" rx="58" ry="43" fill="url(#flame)" opacity=".88"/>
        <path d="M612 175 L664 220 L612 265 M639 168 L681 220 L639 272 M666 164 L700 220 L666 276" fill="none" stroke="#d9a16d" stroke-width="3"/>
      </g>
      <g class="component turbine-state">{turbine_blades}</g>
      <path d="M760 163 Q842 175 938 192 L980 204 L980 236 L938 248 Q842 265 760 277 Z" fill="url(#hot)" opacity=".76"/>
      <path d="M30 220 L1030 220" class="flow"/>
      <path d="M740 204 L1116 204" class="hot-flow"/>
      <path d="M740 236 L1116 236" class="hot-flow" opacity=".7"/>
      <text class="label" x="76" y="46">FAN</text><path class="leader" d="M112 51 L145 89"/>
      <text class="label" x="320" y="46">LOW / HIGH PRESSURE COMPRESSORS</text><path class="leader" d="M440 52 L420 133"/>
      <text class="label" x="615" y="46">COMBUSTION CHAMBER</text><path class="leader" d="M685 52 L680 155"/>
      <text class="label" x="850" y="46">TURBINE STAGES</text><path class="leader" d="M900 52 L870 151"/>
      <text class="minor" x="70" y="375">INLET</text><text class="minor" x="580" y="375">CORE FLOW</text><text class="minor" x="1010" y="375">EXHAUST</text>
      <text class="minor" x="36" y="340">ROTOR {"RUNNING" if running else "PAUSED"}</text>
    </svg></div></body></html>"""


def _event_cycle_map(report, events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return events.assign(cycle=pd.Series(dtype=float))
    out = events.copy()
    if report.time_column and report.time_column in report.df:
        lookup = dict(zip(report.df[report.time_column].astype(str), report.df["cycle"]))
    else:
        lookup = {str(index): row["cycle"] for index, row in report.df.iterrows()}
    out["cycle"] = out["reading_timestamp"].astype(str).map(lookup)
    return out.dropna(subset=["cycle"])


st.set_page_config(page_title="Fault Detection", page_icon="AP", layout="wide")
st.markdown("""
<style>
:root { --navy:#07111d; --surface:#101d2d; --surface2:#14253a; --cyan:#47cbe0; --blue:#398ff2; --text:#e5edf5; --muted:#91a5b8; --line:#21364b; }
html,body,[data-testid="stAppViewContainer"] { background:var(--navy); color:var(--text); }
[data-testid="stSidebar"] { background:#0a1624; border-right:1px solid #1b2c3f; }
.fd-header { display:flex; justify-content:space-between; align-items:flex-start; border-bottom:1px solid var(--line); padding:3px 0 15px; margin-bottom:13px; }
.fd-title { font-size:28px; font-weight:700; color:#f1f6fa; }
.fd-subtitle { color:var(--muted); margin-top:4px; }
.fd-tag { padding:6px 10px; border:1px solid #24556a; color:var(--cyan); font-size:11px; }
.section-label { color:var(--cyan); font-size:11px; text-transform:uppercase; margin:15px 0 8px; }
.telemetry-grid { display:grid; grid-template-columns:repeat(6,minmax(0,1fr)); gap:9px; margin:14px 0 18px; }
.telemetry-card { background:var(--surface); border:1px solid var(--line); border-top:2px solid #276079; min-height:82px; padding:11px 12px; }
.telemetry-label { color:var(--muted); font-size:10px; text-transform:uppercase; }
.telemetry-value { font-size:20px; font-weight:700; line-height:27px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.telemetry-unit { color:var(--cyan); font-size:10px; margin-left:5px; }
.status-panel { background:var(--surface); border:1px solid var(--line); border-left:3px solid var(--state); padding:12px 14px; min-height:78px; }
.status-label { color:var(--muted); font-size:10px; text-transform:uppercase; }
.status-value { color:var(--state); font-size:16px; font-weight:700; margin-top:6px; }
.disclaimer { color:#b3c2cf; background:#111d2a; border-left:3px solid #f2b84b; padding:9px 12px; font-size:12px; margin:10px 0 14px; }
@media(max-width:900px) { .telemetry-grid { grid-template-columns:repeat(3,minmax(0,1fr)); } }
@media(max-width:560px) { .telemetry-grid { grid-template-columns:repeat(2,minmax(0,1fr)); } .fd-tag { display:none; } }
</style>
""", unsafe_allow_html=True)
st.markdown("""
<div class="fd-header"><div><div class="fd-title">Engine Health Monitoring</div>
<div class="fd-subtitle">Fault detection · live simulated telemetry · digital twin</div></div>
<div class="fd-tag">AEROPULSE / PHASE 04</div></div>
<div class="disclaimer">Educational prototype using simulated data and demonstration thresholds. Results are not confirmed mechanical faults, maintenance guidance, or an airworthiness assessment.</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Detection configuration")
    engine_id = st.number_input("Engine ID", min_value=1, max_value=20, value=1, step=1)
    z_threshold = st.number_input("Z-score warning threshold", min_value=1.0, max_value=10.0, value=3.0, step=0.1)
    z_critical = st.number_input("Z-score critical threshold", min_value=float(z_threshold), max_value=15.0, value=max(4.5, float(z_threshold)), step=0.1)
    contamination = st.slider("Isolation Forest contamination", 0.01, 0.50, 0.05, 0.01)
    run_if = st.checkbox("Run Isolation Forest", True)
    st.caption("Z-score, sudden-change, demonstration-limit, and optional Isolation Forest results feed the same severity classifier.")

signature = (int(engine_id), LIFE_CYCLES)
if st.session_state.get("fd_signature") != signature:
    st.session_state.fd_signature = signature
    st.session_state.fd_cycle = 1
    st.session_state.fd_running = False
    st.session_state.fd_fault = None
    st.session_state.fd_fault_start = None
    st.session_state.fd_notice = ""
for key, default in (("fd_cycle", 1), ("fd_running", False), ("fd_fault", None),
                     ("fd_fault_start", None), ("fd_notice", "")):
    if key not in st.session_state:
        st.session_state[key] = default

control_columns = st.columns(3, gap="small")
if control_columns[0].button("Start", icon=":material/play_arrow:", use_container_width=True):
    st.session_state.fd_running = True
if control_columns[1].button("Pause", icon=":material/pause:", use_container_width=True):
    st.session_state.fd_running = False
if control_columns[2].button("Reset", icon=":material/restart_alt:", use_container_width=True):
    st.session_state.fd_cycle = 1
    st.session_state.fd_running = False
    st.session_state.fd_fault = None
    st.session_state.fd_fault_start = None
    st.session_state.fd_notice = "Simulation reset to the healthy baseline."
injection_columns = st.columns(3, gap="small")
for column, (button_label, mode) in zip(injection_columns, FAULT_MODES.items()):
    if column.button(button_label, icon=":material/bolt:", use_container_width=True):
        if st.session_state.fd_cycle >= LIFE_CYCLES - 24:
            st.session_state.fd_notice = "Pause and reset the run before injecting; the current run is too close to end-of-life for a useful response window."
        else:
            st.session_state.fd_fault = mode
            st.session_state.fd_fault_start = max(int(LIFE_CYCLES * 0.4), int(st.session_state.fd_cycle) + 1)
            st.session_state.fd_running = True
            st.session_state.fd_notice = f"{button_label.removeprefix('Inject ')} injection armed at cycle {st.session_state.fd_fault_start}."
if st.session_state.fd_notice:
    st.caption(st.session_state.fd_notice)

full_frame = build_engine_trajectory(
    engine_id=int(engine_id), scenario="Healthy operation", nominal_power=1.0,
    power_variation=0.02, life_cycles=LIFE_CYCLES, seed=7,
)
if st.session_state.fd_fault and st.session_state.fd_fault_start:
    full_frame = inject_demo_fault(full_frame, st.session_state.fd_fault,
                                   start_cycle=int(st.session_state.fd_fault_start))
current_cycle = min(max(int(st.session_state.fd_cycle), 1), LIFE_CYCLES)
frame = full_frame.iloc[:current_cycle].copy()
config = FaultConfig(
    z_threshold=float(z_threshold), z_critical=float(z_critical),
    contamination=float(contamination), train_fraction=0.35, min_samples=10,
)
try:
    report = run_fault_detection(frame, config=config, run_isolation=run_if)
except Exception as exc:
    st.error(f"Fault analysis failed: {exc}")
    st.stop()

latest = frame.iloc[-1]
latest_severity = int(report.severities.iloc[-1]) if not report.severities.empty else 0
severity_label = {0: "NORMAL", 1: "WARNING", 2: "CRITICAL"}.get(latest_severity, "NORMAL")
severity_color = STATUS_COLORS[severity_label]
severity_names = report.severities.map({0: "NORMAL", 1: "WARNING", 2: "CRITICAL"})
counts = severity_names.value_counts()
events = _event_cycle_map(report, report.events)
history = FaultHistory(path=str(ROOT / "output" / "fault_history.csv"))
history.record(report.events)

st.markdown("<div class='section-label'>Engine digital twin · component status</div>", unsafe_allow_html=True)
component_keys = {
    "fan": ("rpm",),
    "compressor": ("pressure", "rpm"),
    "combustor": ("temperature", "fuel"),
    "turbine": ("vibration", "temperature"),
}
component_colors = {}
for component, keys in component_keys.items():
    component_level = max((_channel_level(report, key) for key in keys), default=0)
    component_colors[component] = ("#39d98a", "#f2b84b", "#ff5964")[component_level]
components.html(
    _engine_twin(component_colors, bool(st.session_state.fd_running)),
    height=410,
    scrolling=False,
)
st.caption("Component halos reflect current channel flags. Fan rotation and core-flow animation follow simulation state. Fault injections are synthetic sensor deviations used to exercise the detector.")

sensor_values = [
    ("ENGINE RPM · N1", float(latest["n1_pct"]), "% ref"),
    ("EXHAUST GAS TEMP", float(latest["egt_c"]), "°C"),
    ("VIBRATION · RMS", float(latest["vib_mms"]), "mm/s"),
    ("COMPRESSOR PRESSURE", float(latest["p3_kpa"]), "kPa"),
    ("FUEL FLOW", float(latest["fuel_flow_kgh"]), "kg/h"),
    ("ENGINE POWER", float(latest["power_setting"]) * 100, "% nominal"),
]
cards = "".join(
    f'<div class="telemetry-card"><div class="telemetry-label">{label}</div>'
    f'<div class="telemetry-value">{value:,.1f}<span class="telemetry-unit">{unit}</span></div></div>'
    for label, value, unit in sensor_values
)
st.markdown("<div class='section-label'>Live engine telemetry</div>", unsafe_allow_html=True)
st.markdown(f"<div class='telemetry-grid'>{cards}</div>", unsafe_allow_html=True)

st.markdown("<div class='section-label'>Engine health overview · current detector output</div>", unsafe_allow_html=True)
overview = st.columns([1.2, 1, 1, 1, 1, 1.5], gap="small")
with overview[0]:
    st.markdown(f"<div class='status-panel' style='--state:{severity_color}'><div class='status-label'>Overall condition</div><div class='status-value'>{severity_label}</div></div>", unsafe_allow_html=True)
overview[1].metric("Current severity", severity_label)
overview[2].metric("Normal readings", int(counts.get("NORMAL", 0)))
overview[3].metric("Warnings", int(counts.get("WARNING", 0)))
overview[4].metric("Critical", int(counts.get("CRITICAL", 0)))
recent = events.sort_values("cycle").iloc[-1] if not events.empty else None
overview[5].metric("Most recent anomaly", f"Cycle {int(recent['cycle'])} · {recent['sensor']}" if recent is not None else "None detected")
st.progress(current_cycle / LIFE_CYCLES, text=f"Cycle {current_cycle} / {LIFE_CYCLES} · {st.session_state.fd_fault or 'nominal simulator'}")

chart_left, chart_right = st.columns([1.45, 1], gap="large")
with chart_left:
    st.markdown("<div class='section-label'>Sensor history · detected anomalies</div>", unsafe_allow_html=True)
    channel_key = st.selectbox(
        "Sensor channel",
        list(report.channels),
        format_func=lambda key: report.channels[key].axis_label,
        label_visibility="collapsed",
    )
    channel_spec = report.channels[channel_key]
    chart = go.Figure()
    chart.add_trace(go.Scatter(
        x=frame["cycle"], y=frame[channel_spec.column], mode="lines",
        name="Sensor reading", line={"color": "#47cbe0", "width": 2.4},
    ))
    selected_events = events[events["sensor"] == channel_spec.label] if not events.empty else events
    for severity, color, symbol in (("WARNING", "#f2b84b", "triangle-up"),
                                    ("CRITICAL", "#ff5964", "x")):
        severity_events = selected_events[selected_events["severity"] == severity] if not selected_events.empty else selected_events
        chart.add_trace(go.Scatter(
            x=severity_events["cycle"] if not severity_events.empty else [],
            y=severity_events["observed_value"] if not severity_events.empty else [],
            mode="markers", name=f"{severity.title()} event",
            marker={"color": color, "symbol": symbol, "size": 11, "line": {"width": 1}},
            customdata=severity_events["observed_summary"] if not severity_events.empty else [],
            hovertemplate="Cycle %{x}<br>Reading %{y:.3f}<br>%{customdata}<extra></extra>",
        ))
    baseline_length = int(len(frame) * report.config.train_fraction)
    baseline_frame = frame.iloc[:baseline_length] if report.config.baseline == "train" else frame
    baseline_mean = baseline_frame[channel_spec.column].mean()
    baseline_std = baseline_frame[channel_spec.column].std()
    expected_low = baseline_mean - report.config.z_threshold * baseline_std
    expected_high = baseline_mean + report.config.z_threshold * baseline_std
    if pd.notna(expected_low) and pd.notna(expected_high) and pd.notna(baseline_std) and baseline_std > 0:
        chart.add_hrect(y0=expected_low, y1=expected_high, fillcolor="#2e8d9f",
                        opacity=0.08, line_width=0, annotation_text="baseline band",
                        annotation_position="top left")
    if st.session_state.fd_fault_start:
        chart.add_vline(x=st.session_state.fd_fault_start, line_dash="dash",
                        line_color="#f2b84b", annotation_text="injection onset",
                        annotation_position="top")
    chart.update_layout(title=f"{channel_spec.label} · {channel_spec.unit}",
                        xaxis_title="Operating cycle", yaxis_title=channel_spec.axis_label)
    st.plotly_chart(_figure_style(chart, 380), use_container_width=True)

with chart_right:
    st.markdown("<div class='section-label'>Fault event timeline</div>", unsafe_allow_html=True)
    timeline = go.Figure()
    for severity, color, symbol, y in (("WARNING", "#f2b84b", "triangle-up", 1),
                                       ("CRITICAL", "#ff5964", "x", 2)):
        severity_events = events[events["severity"] == severity] if not events.empty else events
        timeline.add_trace(go.Scatter(
            x=severity_events["cycle"] if not severity_events.empty else [],
            y=[y] * len(severity_events), mode="markers", name=severity.title(),
            marker={"color": color, "symbol": symbol, "size": 12},
            text=severity_events["sensor"] if not severity_events.empty else [],
            customdata=severity_events["observed_summary"] if not severity_events.empty else [],
            hovertemplate="Cycle %{x}<br>%{text}<br>%{customdata}<extra></extra>",
        ))
    timeline.update_layout(title=f"{len(events)} event records · by cycle",
                           xaxis_title="Operating cycle", yaxis={"tickvals": [1, 2], "ticktext": ["WARNING", "CRITICAL"], "title": ""},
                           height=260)
    st.plotly_chart(_figure_style(timeline, 290), use_container_width=True)
    st.caption("Warning markers are amber triangles; critical markers are red crosses. Classification is generated by the existing severity rules.")

st.markdown("<div class='section-label'>Fault diagnostics · educational hypotheses only</div>", unsafe_allow_html=True)
if events.empty:
    st.info("No warning or critical event records in the current simulation window.")
else:
    event_options = list(range(len(events)))
    selected_event_index = st.selectbox(
        "Select a detected event",
        event_options,
        format_func=lambda index: (
            f"Cycle {int(events.iloc[index]['cycle'])} · {events.iloc[index]['severity']} · "
            f"{events.iloc[index]['sensor']} · {events.iloc[index]['observed_summary']}"
        ),
        label_visibility="collapsed",
    )
    event = events.iloc[selected_event_index]
    diagnostics = st.columns([1, 1, 1, 1.5], gap="medium")
    diagnostics[0].metric("Sensor involved", event["sensor"])
    diagnostics[1].metric("Observed reading", f"{float(event['observed_value']):.3f} {event['unit']}")
    diagnostics[2].metric("Detection / severity", f"{event['severity']}")
    channel_for_event = next((key for key, spec in report.channels.items() if spec.label == event["sensor"]), "")
    suggested_area = INSPECTION_AREAS.get(channel_for_event, "Review the relevant sensor channel and associated subsystem")
    with diagnostics[3]:
        st.write("**Suggested inspection area**")
        st.write(suggested_area)
    st.write(f"**Detection method:** {event['detection_method']}")
    st.write("**Existing detector explanation:**")
    st.code(str(event["explanation"]), language="text")
    st.caption("Subsystem suggestions are educational hypotheses derived from sensor type, not confirmed mechanical diagnoses.")

st.markdown("<div class='section-label'>Persistent fault history</div>", unsafe_allow_html=True)
history_frame = history.load()
st.caption(f"Persistent history: {len(history)} deduplicated event records")
if not report.events.empty:
    st.download_button(
        "Download current events CSV",
        report.events.to_csv(index=False).encode("utf-8"),
        file_name=f"engine_{engine_id}_fault_events.csv",
        mime="text/csv",
    )
with st.expander("Recent persistent records"):
    if history_frame.empty:
        st.info("No persistent fault events have been recorded yet.")
    else:
        st.dataframe(history_frame.tail(30), use_container_width=True, hide_index=True)
        st.download_button("Download persistent history", history.to_csv_bytes(),
                           file_name="fault_history.csv", mime="text/csv")

if st.session_state.fd_running:
    if st.session_state.fd_cycle < LIFE_CYCLES:
        st.session_state.fd_cycle += 1
        time.sleep(0.18)
        st.rerun()
    else:
        st.session_state.fd_running = False