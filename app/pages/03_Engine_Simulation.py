"""Interactive live engine-simulation dashboard page."""
from __future__ import annotations

import time

import plotly.graph_objects as go
import streamlit as st
from streamlit.components.v1 import html

from aeropulse.simulator import DEFAULT_SENSORS

from aeropulse.simulator import (
    SCENARIOS,
    build_engine_trajectory,
    classify_elapsed_prefix,
    process_elapsed_prefix,
)

st.set_page_config(page_title="Engine Simulation", page_icon="AP", layout="wide")

st.markdown("""
<style>
:root {
  --navy: #07111f;
  --surface: #101b2d;
  --surface-2: #16243a;
  --cyan: #46c7d5;
  --blue: #338ced;
  --text: #e8eef7;
  --muted: #9aa6ba;
  --grid: #26364e;
}
html, body, [data-testid="stAppViewContainer"] {
  background: var(--navy);
  color: var(--text);
}
[data-testid="stSidebar"] { background: #0b1625; border-right: 1px solid #1b2a40; }
.page-header { display:flex; align-items:center; justify-content:space-between; margin-bottom:8px; }
.page-title { font-size:28px; font-weight:700; letter-spacing:0; }
.page-subtitle { color:var(--muted); margin-top:-6px; }
.aircraft { width:70px; height:34px; opacity:.85; }
.engine-stage {
  min-height:430px;
  display:flex;
  align-items:center;
  justify-content:center;
  background:
    linear-gradient(rgba(70,199,213,.045) 1px, transparent 1px),
    linear-gradient(90deg, rgba(70,199,213,.045) 1px, transparent 1px),
    #0b1625;
  background-size:24px 24px;
  border:1px solid #1d3048;
  border-radius:8px;
  overflow:hidden;
  position:relative;
}
.engine-stage:after {
  content:"";
  position:absolute;
  left:8%; right:8%; bottom:34px;
  height:1px;
  background:linear-gradient(90deg, transparent, #31516d, transparent);
}
.turbofan { width:min(98%, 980px); filter:drop-shadow(0 18px 28px rgba(0,0,0,.55)); }
.mechanical.running { transform-box:fill-box; transform-origin:center; animation:mechanical-spin var(--spin-duration, .32s) linear infinite; }
.turbine.running { animation-duration:calc(var(--spin-duration, .32s) * .85); }
.mechanical.paused { transform-box:fill-box; transform-origin:center; }
.air-particle { stroke:#58d7ed; stroke-width:3; fill:none; stroke-linecap:round; stroke-dasharray:18 16; opacity:.8; }
.air-particle.running { animation:flow var(--flow-duration, 1.2s) linear infinite; }
.air-particle.paused { opacity:.18; }
.fuel-particle { stroke:#ffb84d; stroke-width:4; stroke-linecap:round; stroke-dasharray:4 10; }
.fuel-particle.running { animation:flow var(--flow-duration, 1.2s) linear infinite reverse; }
.hot-gas.running { animation:pulse-gas var(--flow-duration, 1.2s) ease-in-out infinite alternate; }
.exhaust.running { animation:exhaust-flow calc(var(--flow-duration, 1.2s) * .7) linear infinite; }
@keyframes mechanical-spin { to { transform:rotate(360deg); } }
@keyframes flow { to { stroke-dashoffset:-68; } }
@keyframes pulse-gas { from { opacity:.72; } to { opacity:1; } }
@keyframes exhaust-flow { to { stroke-dashoffset:-90; } }
.status-running { color:#46c7d5; }
.status-paused { color:#f2c14e; }
.status-stopped { color:#9aa6ba; }
.component-label { fill:#c8d5e6; font:600 11px system-ui; }
.component-line { stroke:#5a7897; stroke-width:1.5; fill:none; }
.telemetry { background:#101b2d; border:1px solid #20324a; border-radius:8px; padding:14px 16px; height:112px; box-sizing:border-box; }
.telemetry-label { color:#9aa6ba; font-size:12px; line-height:16px; text-transform:uppercase; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.telemetry-value { display:flex; align-items:baseline; white-space:nowrap; color:#e8eef7; font-size:24px; line-height:32px; font-weight:700; margin-top:8px; }
.telemetry-unit { color:#46c7d5; font-size:12px; line-height:16px; margin-left:6px; white-space:nowrap; }
.small-status { font-size:12px; color:#9aa6ba; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="page-header">
  <div><div class="page-title">Engine Simulation</div>
  <div class="page-subtitle">Live turbofan telemetry and degradation demonstration</div></div>
  <svg class="aircraft" viewBox="0 0 200 100" aria-label="Aircraft silhouette">
    <path d="M8 55l72-11 38-34 17 3-20 37 66 17-4 8-66-9-30 27-13-2 14-29-74 1z" fill="#c8d5e6" opacity=".9"/>
  </svg>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Simulation Control")
    engine_id = st.selectbox("Engine ID", list(range(1, 11)), index=0)
    scenario = st.selectbox("Operating scenario", SCENARIOS)
    nominal_power = st.slider("Nominal power", 0.70, 1.20, 1.00, 0.01)
    power_variation = st.slider("Power variation", 0.00, 0.15, 0.02, 0.01)
    life_cycles = st.slider("Life cycles", 60, 240, 180, 10)
    animation_speed = st.slider("Animation speed", 0.5, 2.0, 1.0, 0.1)

    st.divider()
    start = st.button("Start", use_container_width=True)
    pause = st.button("Pause", use_container_width=True)
    reset = st.button("Reset", use_container_width=True)

signature = (engine_id, scenario, nominal_power, power_variation, life_cycles)
if "sim_signature" not in st.session_state:
    st.session_state.sim_signature = signature
if st.session_state.sim_signature != signature:
    st.session_state.sim_signature = signature
    st.session_state.sim_cycle = 1
    st.session_state.sim_running = False

if "sim_cycle" not in st.session_state:
    st.session_state.sim_cycle = 1
if "sim_running" not in st.session_state:
    st.session_state.sim_running = False

if start:
    st.session_state.sim_running = True
if pause:
    st.session_state.sim_running = False
if reset:
    st.session_state.sim_cycle = 1
    st.session_state.sim_running = False

frame = build_engine_trajectory(
    engine_id=engine_id,
    scenario=scenario,
    nominal_power=nominal_power,
    power_variation=power_variation,
    life_cycles=life_cycles,
)
elapsed = frame.iloc[: min(st.session_state.sim_cycle, len(frame))].copy()
latest = elapsed.iloc[-1]

try:
    processed, exponents = process_elapsed_prefix(elapsed)
    severity = classify_elapsed_prefix(elapsed)
except ValueError:
    processed, exponents = elapsed.copy(), {}
    severity = None

if severity is None:
    status_label = "CALCULATING"
    status_class = "status-stopped"
elif severity.name == "CRITICAL":
    status_label = "CRITICAL"
    status_class = "status-paused"
elif severity.name == "WARNING":
    status_label = "WARNING"
    status_class = "status-paused"
else:
    status_label = "NORMAL"
    status_class = "status-running"

if st.session_state.sim_running:
    run_state = "running"
else:
    run_state = "paused" if st.session_state.sim_cycle > 1 else "stopped"

left, right = st.columns([1.18, 1], gap="large")

with left:
    motion_state = "running" if st.session_state.sim_running else "paused"
    spin_duration = max(0.12, 0.46 / animation_speed)
    flow_duration = max(0.35, 1.50 / animation_speed)
    fan_class = f"mechanical {motion_state}"
    combustion_opacity = max(0.55, min(1.0, float(latest["power_setting"])))
    html(f"""
    <style>
      html, body {{ margin:0; background:#0b1625; overflow:hidden; }}
      .engine-stage {{ height:430px; display:flex; align-items:center; justify-content:center; background:linear-gradient(rgba(70,199,213,.045) 1px,transparent 1px),linear-gradient(90deg,rgba(70,199,213,.045) 1px,transparent 1px),#0b1625; background-size:24px 24px; border:1px solid #1d3048; border-radius:8px; box-sizing:border-box; }}
      .turbofan {{ width:98%; max-height:410px; filter:drop-shadow(0 18px 28px rgba(0,0,0,.55)); }}
      .mechanical.running {{ transform-box:fill-box; transform-origin:center; animation:mechanical-spin var(--spin-duration,.32s) linear infinite; }}
      .mechanical.paused {{ transform-box:fill-box; transform-origin:center; }}
      .turbine.running {{ animation-duration:calc(var(--spin-duration,.32s) * .85); }}
      .air-particle {{ stroke:#58d7ed; stroke-width:3; fill:none; stroke-linecap:round; stroke-dasharray:18 16; opacity:.8; }}
      .air-particle.running {{ animation:flow var(--flow-duration,1.2s) linear infinite; }}
      .air-particle.paused {{ opacity:.18; }}
      .fuel-particle {{ stroke:#ffb84d; stroke-width:4; stroke-linecap:round; stroke-dasharray:4 10; }}
      .fuel-particle.running {{ animation:flow var(--flow-duration,1.2s) linear infinite reverse; }}
      .hot-gas.running {{ animation:pulse-gas var(--flow-duration,1.2s) ease-in-out infinite alternate; }}
      .exhaust.running {{ animation:exhaust-flow calc(var(--flow-duration,1.2s) * .7) linear infinite; }}
      .component-label {{ fill:#c8d5e6; font:600 11px system-ui; }}
      .component-line {{ stroke:#5a7897; stroke-width:1.5; fill:none; }}
      @keyframes mechanical-spin {{ to {{ transform:rotate(360deg); }} }}
      @keyframes flow {{ to {{ stroke-dashoffset:-68; }} }}
      @keyframes pulse-gas {{ from {{ opacity:.72; }} to {{ opacity:1; }} }}
      @keyframes exhaust-flow {{ to {{ stroke-dashoffset:-90; }} }}
    </style>
    <div class="engine-stage">
      <svg class="turbofan" style="--spin-duration:{spin_duration:.2f}s;--flow-duration:{flow_duration:.2f}s" viewBox="0 0 1180 440" role="img" aria-label="Animated turbofan engine cutaway">
        <defs>
          <radialGradient id="intake" cx="35%" cy="50%" r="65%"><stop offset="0" stop-color="#d6edf2"/><stop offset=".35" stop-color="#86a6b8"/><stop offset="1" stop-color="#172435"/></radialGradient>
          <linearGradient id="outerCase" x1="0" x2="1"><stop offset="0" stop-color="#7c919f"/><stop offset=".25" stop-color="#26394c"/><stop offset=".75" stop-color="#718390"/><stop offset="1" stop-color="#1d2a38"/></linearGradient>
          <linearGradient id="coreCase" x1="0" x2="1"><stop offset="0" stop-color="#26384a"/><stop offset=".5" stop-color="#607588"/><stop offset="1" stop-color="#263440"/></linearGradient>
          <radialGradient id="combustorGlow" cx="50%" cy="50%" r="70%"><stop offset="0" stop-color="#fff1a6"/><stop offset=".28" stop-color="#ff9e31"/><stop offset=".72" stop-color="#ed3f24"/><stop offset="1" stop-color="#6f1e1f"/></radialGradient>
          <linearGradient id="hotGradient" x1="0" x2="1"><stop offset="0" stop-color="#ffb44a"/><stop offset=".42" stop-color="#ed542d"/><stop offset="1" stop-color="#9b1e24"/></linearGradient>
          <marker id="arrowBlue" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 Z" fill="#58d7ed"/></marker>
          <marker id="arrowHot" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 Z" fill="#ff7045"/></marker>
        </defs>

        <!-- Intake and bypass casing -->
        <ellipse cx="145" cy="220" rx="118" ry="142" fill="#09121e" stroke="#829bad" stroke-width="7"/>
        <ellipse cx="145" cy="220" rx="104" ry="126" fill="url(#intake)" stroke="#b1c6d1" stroke-width="3"/>
        <path d="M242 112 C350 74 510 76 652 108 L760 142 L760 298 L648 332 C500 364 350 350 242 326 Z" fill="url(#outerCase)" stroke="#91a5b2" stroke-width="3"/>
        <path d="M242 112 C330 92 430 96 518 118 L518 322 C430 344 330 348 242 326 Z" fill="#1e2d3e" opacity=".95"/>

        <!-- Fan -->
        <g class="{fan_class}">
          <circle cx="145" cy="220" r="18" fill="#d9edf4" stroke="#7f98a7" stroke-width="3"/>
          {''.join(f'<g transform="rotate({i * 30} 145 220)"><path d="M145 216 C174 142 220 104 244 118 C211 160 184 201 155 220 Z" fill="#bbcbd3" stroke="#718793"/></g>' for i in range(12))}
        </g>

        <!-- Low-pressure compressor stages -->
        <g class="{fan_class}" transform="translate(265 0)">
          {''.join(f'<path d="M{55+i*38} 145 C{78+i*38} 180 {78+i*38} 260 {55+i*38} 295 Z" fill="#91aab6" stroke="#43596a"/>' for i in range(4))}
        </g>

        <!-- High-pressure compressor -->
        <g class="mechanical {motion_state} turbine">
          {''.join(f'<path d="M{430+i*27} 160 C{446+i*27} 184 {446+i*27} 256 {430+i*27} 280 Z" fill="#b0bdc4" stroke="#526777"/>' for i in range(5))}
        </g>

        <!-- Core shaft and combustion chamber -->
        <line x1="145" y1="220" x2="830" y2="220" stroke="#b8c7cf" stroke-width="8"/>
        <path d="M510 158 C570 140 640 140 700 158 L700 282 C640 300 570 300 510 282 Z" fill="#263746" stroke="#91a3ae" stroke-width="3"/>
        <ellipse cx="645" cy="220" rx="92" ry="60" fill="url(#combustorGlow)" opacity="{combustion_opacity:.2f}" class="hot-gas {motion_state}"/>
        {''.join(f'<path d="M{555+i*32} 165 L{535+i*28} 220 L{555+i*32} 275" fill="none" stroke="#cf8a48" stroke-width="3" opacity=".8"/>' for i in range(4))}

        <!-- Fuel injectors -->
        {''.join(f'<path d="M535 {182+i*16} L605 220" class="fuel-particle {motion_state}"/>' for i in range(6))}

        <!-- Turbine stages -->
        <g class="mechanical turbine {motion_state}">
          {''.join(f'<path d="M{735+i*35} 166 C{752+i*35} 192 {752+i*35} 248 {735+i*35} 274 Z" fill="#df8a52" stroke="#76412e"/>' for i in range(5))}
        </g>

        <!-- Exhaust and nozzle -->
        <path d="M760 142 C840 155 890 170 928 196 L928 244 C890 270 840 285 760 298 Z" fill="url(#hotGradient)" opacity=".78" stroke="#9d6b58" stroke-width="3"/>
        <path d="M928 196 C970 190 1008 197 1038 220 C1008 243 970 250 928 244 Z" fill="#313944" stroke="#899aa4" stroke-width="3"/>
        <ellipse cx="1038" cy="220" rx="23" ry="50" fill="#111923" stroke="#7f929f" stroke-width="4"/>

        <!-- Animated airflow -->
        <path d="M34 220 C70 220 100 220 140 220" class="air-particle {motion_state}"/>
        <path d="M182 220 C300 220 430 220 526 220" class="air-particle {motion_state}"/>
        <path d="M260 162 C380 145 470 150 530 170" class="air-particle {motion_state}"/>
        <path d="M260 278 C380 295 470 290 530 270" class="air-particle {motion_state}"/>
        <path d="M690 220 C770 220 860 220 1028 220" class="exhaust {motion_state}" stroke="#ff7045" stroke-width="5" fill="none" stroke-dasharray="18 12" marker-end="url(#arrowHot)"/>
        <path d="M690 205 C780 194 870 186 1008 202" class="exhaust {motion_state}" stroke="#58d7ed" stroke-width="3" fill="none" stroke-dasharray="14 13" marker-end="url(#arrowBlue)"/>

        <!-- Thrust arrows -->
        <path d="M1060 220 L1130 220" stroke="#ff7045" stroke-width="5" marker-end="url(#arrowHot)"/>
        <text class="component-label" x="1068" y="205" fill="#ff9a69">THRUST</text>

        <!-- Engineering labels -->
        <line class="component-line" x1="145" y1="78" x2="145" y2="42"/><text class="component-label" x="105" y="34">AIR INTAKE</text>
        <line class="component-line" x1="145" y1="108" x2="145" y2="78"/><text class="component-label" x="122" y="96">FAN</text>
        <line class="component-line" x1="330" y1="150" x2="330" y2="68"/><text class="component-label" x="270" y="60">LOW-PRESSURE COMPRESSOR</text>
        <line class="component-line" x1="455" y1="155" x2="455" y2="68"/><text class="component-label" x="402" y="60">HIGH-PRESSURE COMPRESSOR</text>
        <line class="component-line" x1="645" y1="160" x2="645" y2="52"/><text class="component-label" x="614" y="44">COMBUSTOR</text>
        <line class="component-line" x1="760" y1="160" x2="760" y2="68"/><text class="component-label" x="710" y="60">H.P. / L.P. TURBINES</text>
        <line class="component-line" x1="1038" y1="270" x2="1038" y2="348"/><text class="component-label" x="995" y="364">EXHAUST NOZZLE</text>
      </svg>
    </div>
    """, height=430, scrolling=False)

with right:
    st.markdown(f"<div class='small-status'>Engine status: <span class='{status_class}'>{status_label}</span></div>", unsafe_allow_html=True)

    sensor_cards = [
        ("n1_pct", "Engine RPM", "% of ref"),
        ("egt_c", "Exhaust Gas Temperature", "deg C"),
        ("vib_mms", "Vibration", "mm/s"),
        ("p3_kpa", "Pressure", "kPa"),
        ("fuel_flow_kgh", "Fuel flow", "kg/h"),
    ]
    card_specs = (sensor_cards[0:3], sensor_cards[3:5])
    for row_specs in card_specs:
        columns = st.columns(len(row_specs))
        for column, (name, label, unit) in zip(columns, row_specs):
            with column:
                st.markdown(
                    f"<div class='telemetry'><div class='telemetry-label'>{label}</div>"
                    f"<div class='telemetry-value'>{latest[name]:.2f}<span class='telemetry-unit'>{unit}</span></div></div>",
                    unsafe_allow_html=True,
                )

    power_card, cycle_card = st.columns(2)
    with power_card:
        st.markdown(
            f"<div class='telemetry'><div class='telemetry-label'>Engine power</div>"
            f"<div class='telemetry-value'>{latest['power_setting']:.3f}<span class='telemetry-unit'>ratio</span></div></div>",
            unsafe_allow_html=True,
        )
    with cycle_card:
        st.markdown(
            f"<div class='telemetry'><div class='telemetry-label'>Simulation cycle</div>"
            f"<div class='telemetry-value'>{int(latest['cycle'])}<span class='telemetry-unit'>of {life_cycles}</span></div></div>",
            unsafe_allow_html=True,
        )

st.subheader("Live telemetry")
trend_columns = st.columns(2)
for column, sensor in zip(trend_columns, (DEFAULT_SENSORS[2], DEFAULT_SENSORS[5])):
    with column:
        history = elapsed[["cycle", sensor.name]].copy()
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=history["cycle"], y=history[sensor.name], mode="lines",
            line=dict(color="#46c7d5", width=2), name=sensor.label,
        ))
        if len(processed) == len(elapsed) and f"{sensor.name}_corr_smooth" in processed:
            fig.add_trace(go.Scatter(
                x=processed["cycle"], y=processed[f"{sensor.name}_corr_smooth"], mode="lines",
                line=dict(color="#338ced", width=2), name="Phase 3 smoothed",
            ))
        fig.update_layout(
            height=260,
            template="plotly_dark",
            paper_bgcolor="#0b1625",
            plot_bgcolor="#101b2d",
            margin=dict(l=55, r=20, t=38, b=45),
            title=f"{sensor.label} [{sensor.unit}]",
            legend=dict(orientation="h"),
        )
        st.plotly_chart(fig, use_container_width=True)

if st.session_state.sim_running:
    if st.session_state.sim_cycle < len(frame):
        st.session_state.sim_cycle += 1
        time.sleep(max(0.08, 0.45 / animation_speed))
        st.rerun()
    else:
        st.session_state.sim_running = False
