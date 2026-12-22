"""Shared price/volume chart for local research views."""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd
    import plotly.graph_objects as go

    from momentum_screener.signal_ui_data import PriceWindow


def build_price_volume_figure(
    prices: pd.DataFrame, signal_date: date, window: PriceWindow
) -> go.Figure:
    """Plot local prices, precomputed averages and volume on matched date axes."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.72, 0.28],
    )
    fig.add_trace(
        go.Scatter(
            x=prices["date"],
            y=prices["adjusted_close"],
            mode="lines",
            name="Adjusted Close",
            line={"color": "red"},
            hovertemplate="%{x|%Y-%m-%d}<br>Adjusted Close: %{y:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    for column, name, color, visible in (
        ("ma10", "MA10", "#D4A017", True),
        ("ma20", "MA20", "#16A34A", True),
        ("ma50", "MA50", "#9333EA", True),
        ("ma10w", "MA10W", "#EA580C", "legendonly"),
    ):
        fig.add_trace(
            go.Scatter(
                x=prices["date"],
                y=prices[column],
                mode="lines",
                name=name,
                line={"color": color, "width": 1.75},
                visible=visible,
                hovertemplate=(f"%{{x|%Y-%m-%d}}<br>{name}: %{{y:.2f}}<extra></extra>"),
            ),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Bar(
            x=prices["date"],
            y=prices["volume"],
            name="Volume",
            marker_color="#6e8898",
            opacity=0.65,
            showlegend=False,
            hovertemplate="%{x|%Y-%m-%d}<br>Volume: %{y:,.0f}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=prices["date"],
            y=prices["avg_volume_50"],
            mode="lines",
            name="AvgVol50",
            line={"color": "#F59E0B", "width": 2},
            visible=True,
            showlegend=True,
            hovertemplate="%{x|%Y-%m-%d}<br>AvgVol50: %{y:,.2f}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    for row in (1, 2):
        # Domain-height shapes mark the exact calendar day without taking part
        # in either Y axis's data range, including days without a price row.
        fig.add_vline(
            x=signal_date.isoformat(),
            line_color="blue",
            line_dash="dash",
            line_width=2,
            row=row,
            col=1,
        )

    axis = {"type": "date"}
    if window.start < window.end:
        axis.update(
            range=[window.viewport_start, window.viewport_end],
            minallowed=window.start,
            maxallowed=window.end,
        )
    fig.update_xaxes(**axis, rangeslider_visible=False)
    # make_subplots matches xaxis to x2. Keep x2 as the shared range's owner,
    # with the sole slider below both panels; matching propagates either panel's
    # zoom/pan, slider changes and autorange to the other date axis.
    fig.update_xaxes(showticklabels=False, row=1, col=1)
    fig.update_xaxes(
        title_text="Date",
        showticklabels=True,
        rangeslider={
            "visible": True,
            "range": [window.start, window.end],
            "thickness": 0.12,
        },
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text="Adjusted Close", row=1, col=1)
    fig.update_yaxes(
        title_text="Volume", rangemode="tozero", exponentformat="B", row=2, col=1
    )
    fig.update_layout(
        height=680,
        dragmode="zoom",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
        showlegend=True,
        legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom"},
    )
    return fig
