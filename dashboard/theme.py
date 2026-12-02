"""Shared visual language for the dashboard."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

# Palette -------------------------------------------------------------------
PAPER = "#f5f2ea"
SURFACE = "#fffdf8"
SURFACE_ALT = "#efece3"
INK = "#1c2621"
INK_SOFT = "#4e5a52"
MUTED = "#68706a"
LINE = "#ded8cb"
LINE_STRONG = "#c9c2b3"

EMERALD = "#0f5c4d"
EMERALD_MID = "#4f8a78"
EMERALD_PALE = "#dcebe5"
CLAY = "#a34d31"
CLAY_PALE = "#f3e2da"
BLUE = "#315d86"
BLUE_PALE = "#dfe8f1"
GOLD = "#87601c"
GOLD_PALE = "#f2e8d2"
PLUM = "#6f5b8a"

SERIES_COLORS = [EMERALD, CLAY, BLUE, GOLD, PLUM]
BREAK_COLORS = ["#0f5c4d", "#4f8a78", "#9bbfb1", "#d9a441", "#a34d31"]

FONT_SANS = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
FONT_SERIF = "Newsreader, Georgia, 'Times New Roman', serif"
FONT_MONO = "'IBM Plex Mono', 'SFMono-Regular', Consolas, monospace"


def rgba(hex_color: str, alpha: float) -> str:
    """Convert a six-digit hex colour to an rgba string."""
    value = hex_color.lstrip("#")
    red, green, blue = (int(value[index : index + 2], 16) for index in (0, 2, 4))
    return f"rgba({red}, {green}, {blue}, {alpha})"


def base_layout(
    *,
    height: int = 360,
    showlegend: bool = False,
    hovermode: str = "x unified",
    margin: dict[str, int] | None = None,
) -> dict[str, Any]:
    """A transparent, print-inspired Plotly layout."""
    return {
        "height": height,
        "margin": margin or {"l": 8, "r": 12, "t": 28, "b": 8},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": FONT_SANS, "size": 12, "color": INK},
        "hoverlabel": {
            "bgcolor": SURFACE,
            "bordercolor": LINE,
            "font": {"family": FONT_SANS, "size": 12, "color": INK},
            "align": "left",
        },
        "showlegend": showlegend,
        "hovermode": hovermode,
        "xaxis": {
            "showgrid": False,
            "zeroline": False,
            "linecolor": LINE,
            "linewidth": 1,
            "ticks": "outside",
            "tickcolor": LINE,
            "ticklen": 4,
            "tickfont": {"family": FONT_MONO, "size": 9.5, "color": MUTED},
            "automargin": True,
        },
        "yaxis": {
            "showgrid": True,
            "gridcolor": LINE,
            "gridwidth": 1,
            "zeroline": False,
            "linecolor": "rgba(0,0,0,0)",
            "ticks": "outside",
            "tickcolor": LINE,
            "ticklen": 4,
            "tickfont": {"family": FONT_MONO, "size": 9.5, "color": MUTED},
            "automargin": True,
        },
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "x": 0,
            "font": {"family": FONT_SANS, "size": 11, "color": INK_SOFT},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
        },
    }


def style_axes(
    figure: go.Figure,
    *,
    x_title: str | None = None,
    y_title: str | None = None,
    x_tickformat: str | None = None,
    y_tickformat: str | None = None,
    x_range: list[Any] | None = None,
    y_range: list[Any] | None = None,
    x_dtick: float | None = None,
) -> go.Figure:
    """Apply consistent axis titles and formats."""
    if x_title:
        figure.update_xaxes(
            title={
                "text": x_title,
                "font": {"family": FONT_MONO, "size": 9.5, "color": MUTED},
                "standoff": 12,
            }
        )
    if y_title:
        figure.update_yaxes(
            title={
                "text": y_title,
                "font": {"family": FONT_MONO, "size": 9.5, "color": MUTED},
                "standoff": 12,
            }
        )
    if x_tickformat:
        figure.update_xaxes(tickformat=x_tickformat)
    if y_tickformat:
        figure.update_yaxes(tickformat=y_tickformat)
    if x_range is not None:
        figure.update_xaxes(range=x_range)
    if y_range is not None:
        figure.update_yaxes(range=y_range)
    if x_dtick is not None:
        figure.update_xaxes(dtick=x_dtick)
    return figure


def add_vertical_line(
    figure: go.Figure,
    x: Any,
    *,
    color: str = CLAY,
    dash: str = "dot",
    width: float = 1.4,
    label: str | None = None,
    label_y: float = 1.0,
    label_xanchor: str = "left",
    layer: str = "below",
) -> None:
    """Add a vertical reference line with an optional top label."""
    figure.add_shape(
        type="line",
        x0=x,
        x1=x,
        y0=0,
        y1=1,
        yref="paper",
        line={"color": color, "width": width, "dash": dash},
        layer=layer,
    )
    if label:
        figure.add_annotation(
            x=x,
            y=label_y,
            yref="paper",
            text=label,
            showarrow=False,
            xanchor=label_xanchor,
            yanchor="bottom",
            font={"family": FONT_MONO, "size": 9, "color": color},
        )


def add_horizontal_line(
    figure: go.Figure,
    y: float,
    *,
    color: str = MUTED,
    dash: str = "dot",
    width: float = 1.2,
    label: str | None = None,
    label_x: float = 1.0,
) -> None:
    figure.add_shape(
        type="line",
        x0=0,
        x1=1,
        xref="paper",
        y0=y,
        y1=y,
        line={"color": color, "width": width, "dash": dash},
        layer="below",
    )
    if label:
        figure.add_annotation(
            x=label_x,
            xref="paper",
            y=y,
            text=label,
            showarrow=False,
            xanchor="right",
            yanchor="bottom",
            font={"family": FONT_MONO, "size": 9, "color": color},
        )


def legend_key(name: str, color: str, dash: str = "solid") -> go.Scatter:
    """An invisible trace used only to add a line style to the legend."""
    return go.Scatter(
        x=[None],
        y=[None],
        mode="lines",
        line={"color": color, "width": 2, "dash": dash},
        name=name,
        hoverinfo="skip",
        showlegend=True,
    )


def plot_config() -> dict[str, Any]:
    return {
        "displayModeBar": False,
        "displaylogo": False,
        "responsive": True,
        "scrollZoom": False,
    }
