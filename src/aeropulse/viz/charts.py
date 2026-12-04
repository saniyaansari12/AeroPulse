"""AeroPulse chart builders (Plotly).

Every function RETURNS a figure; none of them shows or saves it. That way the
same code feeds the Phase 3 demo, the Phase 7 dashboard and the Phase 8 PDF.

Look: charcoal-navy surfaces, thin 2 px lines, hairline solid gridlines, one
accent (aviation blue) for the headline series and neutral grey for context.
Orange, red and green are RESERVED for warning / normal status indicators in
later phases, so no data series uses them.
"""
from collections.abc import Sequence
from math import ceil

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from aeropulse.simulator.sensors import SensorSpec

PAGE = "#0B1220"      # page behind the charts (navy)
SURFACE = "#131C2D"   # chart surface (charcoal-navy)
GRID = "#222C42"      # hairline gridlines
AXIS = "#3A465E"      # axis lines, crosshair
INK = "#E8EEF7"       # primary text
INK_2 = "#9AA6BA"     # secondary text and context series
BLUE = "#338ced"      # headline series (aviation blue)
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"


def source_label(df: pd.DataFrame) -> str:
    """Human-readable data-origin label, so no chart can hide where its data came from."""
    names = {
        "simulated": "SIMULATED data (demonstration values, not a real engine)",
        "nasa_cmapss": "NASA C-MAPSS data",
    }
    return " + ".join(names[s] for s in sorted(df["source"].unique()))


def _style(fig: go.Figure, title: str, subtitle: str, height: int, hovermode: str,
           top_margin: int = 100, legend_y: float = 1.0) -> None:
    fig.update_layout(
        title=dict(text=f"<b>{title}</b><br><sup>{subtitle}</sup>", x=0.0, xref="paper",
                   xanchor="left", y=1 - 34 / height, yref="container", yanchor="top",
                   font=dict(size=18, color=INK)),
        paper_bgcolor=PAGE, plot_bgcolor=SURFACE, height=height,
        font=dict(family=FONT, size=12, color=INK_2),
        margin=dict(l=75, r=45, t=top_margin, b=55),
        hovermode=hovermode,
        hoverlabel=dict(bgcolor=PAGE, bordercolor=AXIS, font=dict(color=INK)),
        legend=dict(orientation="h", x=0.0, y=legend_y, yanchor="bottom", font=dict(color=INK_2)),
    )
    fig.update_xaxes(gridcolor=GRID, gridwidth=1, linecolor=AXIS, zeroline=False,
                     showspikes=True, spikemode="across", spikecolor=AXIS,
                     spikethickness=1, spikedash="solid")
    fig.update_yaxes(gridcolor=GRID, gridwidth=1, linecolor=AXIS, zeroline=False)


def _end_label(fig: go.Figure, x: float, y: float, text: str, row: int, col: int) -> None:
    """A single labelled end-dot (8 px, with a 2 px surface ring).

    The label sits to the RIGHT of the dot, in padding we add past the last cycle,
    so it can never land on top of a data line.
    """
    fig.add_trace(go.Scatter(
        x=[x], y=[y], mode="markers+text", text=[text], textposition="middle right",
        cliponaxis=False, textfont=dict(color=INK, size=12),
        marker=dict(size=8, color=BLUE, line=dict(width=2, color=SURFACE)),
        showlegend=False, hoverinfo="skip"), row=row, col=col)


def power_correction_figure(df: pd.DataFrame, engine_id: int, sensor: SensorSpec) -> go.Figure:
    """Raw vs power-corrected reading for one sensor, with the power setting underneath."""
    g = df[df["engine_id"] == engine_id]
    corrected = f"{sensor.name}_corr"
    value_fmt = f"%{{y:.1f}} {sensor.unit}"

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28],
                        vertical_spacing=0.05)
    fig.add_trace(go.Scatter(
        x=g["cycle"], y=g[sensor.name], name="Raw reading", mode="lines",
        line=dict(color=INK_2, width=2), opacity=0.6,
        hovertemplate=value_fmt + "<extra>Raw reading</extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=g["cycle"], y=g[corrected], name="Power-corrected", mode="lines",
        line=dict(color=BLUE, width=2),
        hovertemplate=value_fmt + "<extra>Power-corrected</extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=g["cycle"], y=g["power_setting"], name="Power setting (input)", mode="lines",
        line=dict(color=INK, width=2), opacity=0.8,
        hovertemplate="%{y:.3f}<extra>Power setting</extra>"), row=2, col=1)

    last = g.iloc[-1]
    _end_label(fig, last["cycle"], last[corrected], f"{last[corrected]:.0f} {sensor.unit}", 1, 1)

    fig.update_yaxes(title_text=f"{sensor.label} [{sensor.unit}]", row=1, col=1)
    fig.update_yaxes(title_text="Power setting [ratio]", row=2, col=1)
    fig.update_xaxes(title_text="Flight cycle", row=2, col=1)
    fig.update_xaxes(range=[g["cycle"].min(), g["cycle"].max() * 1.12])   # room for the end label
    _style(fig, f"{sensor.label}: raw vs power-corrected",
           f"Engine {engine_id} | {source_label(g)}", height=560, hovermode="x unified")
    return fig


def sensor_overview_figure(df: pd.DataFrame, engine_id: int, sensors: Sequence[SensorSpec],
                           window: int = 10) -> go.Figure:
    """Small multiples: every sensor's corrected value and its rolling mean.

    `window` is only used for the legend text; it must match the window used in processing.
    """
    g = df[df["engine_id"] == engine_id]
    n_cols = 2
    n_rows = ceil(len(sensors) / n_cols)
    fig = make_subplots(
        rows=n_rows, cols=n_cols, shared_xaxes=True,
        subplot_titles=[f"{s.label} [{s.unit}]" for s in sensors],
        vertical_spacing=0.09, horizontal_spacing=0.08)

    for i, s in enumerate(sensors):
        row, col = i // n_cols + 1, i % n_cols + 1
        fmt = f"%{{y:.1f}} {s.unit}"
        fig.add_trace(go.Scatter(
            x=g["cycle"], y=g[f"{s.name}_corr"], name="Power-corrected, per cycle",
            legendgroup="corr", showlegend=(i == 0), mode="lines",
            line=dict(color=INK_2, width=2), opacity=0.5,
            hovertemplate=fmt + "<extra>Per cycle</extra>"), row=row, col=col)
        fig.add_trace(go.Scatter(
            x=g["cycle"], y=g[f"{s.name}_corr_smooth"], name=f"{window}-cycle rolling mean",
            legendgroup="smooth", showlegend=(i == 0), mode="lines",
            line=dict(color=BLUE, width=2),
            hovertemplate=fmt + "<extra>Rolling mean</extra>"), row=row, col=col)
        last = g.iloc[-1]
        _end_label(fig, last["cycle"], last[f"{s.name}_corr_smooth"],
                   f"\u0394 {last[f'{s.name}_dev']:+.3g}", row, col)

    fig.update_annotations(font=dict(size=12, color=INK))   # subplot titles
    for col in range(1, n_cols + 1):
        fig.update_xaxes(title_text="Flight cycle", row=n_rows, col=col)
    fig.update_xaxes(range=[g["cycle"].min(), g["cycle"].max() * 1.18])   # room for the end labels
    _style(fig, "Engine health trends after power correction",
           f"Engine {engine_id} | {source_label(g)} | \u0394 = change vs this engine's healthy baseline",
           height=240 * n_rows + 220, hovermode="x", top_margin=150, legend_y=1.07)
    return fig
