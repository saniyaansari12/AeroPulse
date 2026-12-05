"""Plotly visualizations for C-MAPSS engine histories."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


def sensor_history_figure(df: pd.DataFrame, unit_id: int,
                          sensor_column: str) -> go.Figure:
    """Plot one C-MAPSS sensor for a selected engine over operating cycles."""
    if "unit_id" not in df.columns or "cycle" not in df.columns:
        raise ValueError("C-MAPSS frame requires unit_id and cycle")
    if sensor_column not in df.columns:
        raise ValueError(f"Missing sensor column: {sensor_column}")

    engine = df[df["unit_id"] == unit_id].sort_values("cycle")
    if engine.empty:
        raise ValueError(f"Engine unit_id={unit_id} was not found")

    fig = go.Figure(go.Scatter(
        x=engine["cycle"],
        y=engine[sensor_column],
        mode="lines",
        name=sensor_column,
        line={"width": 2},
    ))
    fig.update_layout(
        title=f"{sensor_column} for C-MAPSS engine {unit_id}",
        xaxis_title="Operating cycle",
        yaxis_title=sensor_column,
        template="plotly_dark",
        height=420,
    )
    return fig
