"""Actual-versus-predicted RUL visualization."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


def actual_vs_predicted_figure(actual, predicted) -> go.Figure:
    actual = pd.Series(actual, dtype=float)
    predicted = pd.Series(predicted, dtype=float)
    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted RUL must have the same length")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=actual,
        y=predicted,
        mode="markers",
        name="Predictions",
        marker={"size": 7, "opacity": 0.7},
    ))
    maximum = float(max(actual.max() if len(actual) else 0,
                        predicted.max() if len(predicted) else 0))
    fig.add_trace(go.Scatter(
        x=[0, maximum], y=[0, maximum], mode="lines",
        name="Perfect prediction", line={"dash": "dash", "color": "gray"},
    ))
    fig.update_layout(
        title="Actual vs Predicted Remaining Useful Life",
        xaxis_title="Actual RUL (cycles)",
        yaxis_title="Predicted RUL (cycles)",
        template="plotly_dark",
        height=500,
    )
    return fig
