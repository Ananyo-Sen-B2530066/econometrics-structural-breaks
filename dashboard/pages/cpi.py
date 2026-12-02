from __future__ import annotations

import dash
import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc, html

from components import (
    callout,
    card,
    chip,
    data_table,
    inline_note,
    key_value_rows,
    page_header,
    source_note,
)
from data import (
    CHOW_P_VALUE,
    CHOW_STATISTIC,
    CPI,
    CPI_BIC,
    CPI_BREAK_DATE,
    CPI_GROWTH_TREND,
    CPI_REAL_RESULTS,
    CPI_SENSITIVITY,
    CPI_SERIAL,
)
from theme import (
    BLUE,
    CLAY,
    EMERALD,
    LINE_STRONG,
    MUTED,
    add_horizontal_line,
    add_vertical_line,
    base_layout,
    plot_config,
    rgba,
    style_axes,
)

dash.register_page(
    __name__,
    path="/cpi",
    name="CPI Explorer",
    title="CPI Explorer · Structural Breaks",
    order=1,
)

VIEWS = [
    {"label": "Monthly growth", "value": "growth"},
    {"label": "CPI index", "value": "index"},
    {"label": "Log CPI", "value": "log"},
]


def p_value_scale(p_value: float, alpha: float = 0.05, maximum: float = 0.10) -> html.Div:
    position = min(max(p_value / maximum * 100, 0), 100)
    threshold = alpha / maximum * 100
    return html.Div(
        [
            html.Div(
                [
                    html.Div(className="p-threshold", style={"left": f"{threshold}%"}),
                    html.Div(className="p-marker", style={"left": f"{position}%"}),
                ],
                className="p-track",
            ),
            html.Div(
                [
                    html.Span("0", className="p-label-start"),
                    html.Span("α = 0.05", className="p-label-alpha", style={"left": f"{threshold}%"}),
                    html.Span("0.10", className="p-label-end"),
                ],
                className="p-labels",
            ),
        ],
        className="p-scale",
    )


def serial_figure() -> go.Figure:
    figure = go.Figure()
    model_colors = {
        "Baseline": EMERALD,
        "AR(1)": CLAY,
        "AR(1,12)": BLUE,
    }
    for model in ["Baseline", "AR(1)", "AR(1,12)"]:
        subset = CPI_SERIAL[CPI_SERIAL["Model"] == model]
        figure.add_trace(
            go.Scatter(
                x=subset["Lag"],
                y=subset["evidence"],
                mode="lines+markers",
                name=model,
                line={"color": model_colors[model], "width": 2},
                marker={"size": 6, "color": model_colors[model]},
                customdata=subset["Adjusted p-value"],
                hovertemplate=(
                    "<b>" + model + "</b><br>"
                    "Lag %{x}<br>"
                    "p = %{customdata:.1e}<br>"
                    "−log10(p) = %{y:.1f}<extra></extra>"
                ),
            )
        )
    threshold = -np.log10(0.05)
    figure.add_hrect(
        y0=threshold,
        y1=float(CPI_SERIAL["evidence"].max()) * 1.08,
        fillcolor=CLAY,
        opacity=0.035,
        line_width=0,
        layer="below",
    )
    add_horizontal_line(
        figure,
        threshold,
        color=CLAY,
        dash="dash",
        width=1.2,
        label="5% threshold",
        label_x=0.99,
    )
    figure.update_layout(**base_layout(height=300, showlegend=True, hovermode="closest"))
    style_axes(
        figure,
        x_title="Ljung-Box lag",
        y_title="−log10(p) · stronger evidence →",
    )
    figure.update_xaxes(tickmode="array", tickvals=[6, 12, 18, 24])
    return figure


SERIAL_FIGURE = serial_figure()

SENSITIVITY_ROWS = [
    [
        int(row["Minimum Segment Length"]),
        int(row["Selected Breaks"]),
        f'{row["SSR"]:.5f}',
        f'{row["BIC"]:,.1f}',
    ]
    for _, row in CPI_SENSITIVITY.iterrows()
]

LEDGER_ROWS = [
    [row["Analysis"], row["Finding"], row["Interpretation"]]
    for _, row in CPI_REAL_RESULTS.iterrows()
]


layout = html.Div(
    [
        page_header(
            "Application / India CPI",
            "The CPI case: a test, a search, and a near miss.",
            "Explore CPI levels and monthly growth around April 2020. Neither the "
            "pre-specified test at 5% nor the unknown-date search establishes a break.",
            meta=[
                chip("144 monthly observations"),
                chip("Jan 2013 – Dec 2024"),
                chip("All-India, combined"),
            ],
        ),
        html.Div(
            [
                html.Div(
                    [
                        html.Div(f"{CHOW_P_VALUE:.4f}", className="kpi-value"),
                        html.Div("HAC-Wald p-value", className="kpi-label"),
                        html.Div("Not significant at 5%", className="kpi-note"),
                    ],
                    className="kpi kpi-clay",
                ),
                html.Div(
                    [
                        html.Div("0", className="kpi-value"),
                        html.Div("BIC-selected breaks", className="kpi-label"),
                        html.Div("Stable across min. segment lengths", className="kpi-note"),
                    ],
                    className="kpi kpi-emerald",
                ),
                html.Div(
                    [
                        html.Div(f"{CHOW_STATISTIC:.2f}", className="kpi-value"),
                        html.Div("Wald statistic", className="kpi-label"),
                        html.Div("Joint test at April 2020", className="kpi-note"),
                    ],
                    className="kpi kpi-blue",
                ),
                html.Div(
                    [
                        html.Div("144", className="kpi-value"),
                        html.Div("Observations", className="kpi-label"),
                        html.Div("Monthly, Jan 2013 – Dec 2024", className="kpi-note"),
                    ],
                    className="kpi kpi-gold",
                ),
            ],
            className="kpi-grid",
        ),
        card(
            [
                html.Div(
                    [
                        html.Div(
                            [
                                html.Div("Series", className="control-label"),
                                dcc.RadioItems(
                                    id="cpi-view",
                                    options=VIEWS,
                                    value="growth",
                                    className="segmented",
                                    labelClassName="segment",
                                    inputClassName="segment-input",
                                ),
                            ],
                            className="control-group",
                        ),
                        html.Div(
                            [
                                html.Div("Overlays", className="control-label"),
                                dcc.Checklist(
                                    id="cpi-overlays",
                                    options=[
                                        {"label": "April 2020", "value": "break"},
                                        {"label": "OLS trend", "value": "trend"},
                                    ],
                                    value=["break", "trend"],
                                    className="check-row",
                                    labelClassName="check-label",
                                    inputClassName="check-input",
                                ),
                            ],
                            className="control-group",
                        ),
                    ],
                    className="control-row",
                ),
                dcc.Graph(
                    id="cpi-chart",
                    config=plot_config(),
                    className="chart",
                    style={"height": "430px"},
                ),
                html.Div([
                    html.Label("Drag the handles to compare years", htmlFor="cpi-years"),
                    dcc.RangeSlider(id="cpi-years", min=2013, max=2024, step=1,
                                    value=[2013, 2024], allowCross=False,
                                    marks={year: str(year) for year in (2013, 2016, 2020, 2024)}),
                    html.Div(id="cpi-window", className="live-result", **{"aria-live": "polite"}),
                ], className="lab-strip"),
                html.Div(id="cpi-chart-note", className="chart-note"),
                source_note(
                    "Source: data/processed/india_cpi_cleaned.csv. Drag to zoom; "
                    "double-click to reset."
                ),
            ],
            kicker="The series",
            title="A price index with a pandemic-shaped interruption",
            subtitle="Switch between the level and the growth series used in the break analysis.",
        ),
        html.Div(
            [
                card(
                    [
                        html.Div(
                            [
                                chip("Pre-specified date", "neutral"),
                                chip("Not significant at 5%", "warn"),
                            ],
                            className="chip-row",
                        ),
                        html.Div(
                            [
                                html.Span(f"{CHOW_STATISTIC:.2f}", className="test-stat"),
                                html.Span("HAC-robust Wald statistic", className="test-stat-label"),
                            ],
                            className="test-stat-row",
                        ),
                        p_value_scale(CHOW_P_VALUE),
                        html.P(
                            "The test asks whether the growth relationship changes at "
                            "April 2020, allowing for heteroskedasticity and autocorrelation. "
                            "It evaluates one date chosen in advance; it does not search for "
                            "the most likely date.",
                            className="test-copy",
                        ),
                    ],
                    kicker="Test 1",
                    title="A date chosen in advance",
                ),
                card(
                    [
                        html.Div(
                            [
                                chip("Unknown dates", "neutral"),
                                chip("One segment preferred", "good"),
                            ],
                            className="chip-row",
                        ),
                        html.Div(
                            [
                                html.Span("0", className="test-stat"),
                                html.Span("breaks selected", className="test-stat-label"),
                            ],
                            className="test-stat-row",
                        ),
                        html.Div(
                            [
                                html.Span("BIC", className="criterion-label"),
                                html.Span(f"{CPI_BIC:,.2f}", className="criterion-value"),
                            ],
                            className="criterion-row",
                        ),
                        html.P(
                            "The dynamic-programming search minimizes the residual sum of "
                            "squares across candidate segmentations, while BIC penalizes "
                            "additional segments. No candidate break improves the criterion "
                            "enough to be selected.",
                            className="test-copy",
                        ),
                    ],
                    kicker="Test 2",
                    title="A search over unknown dates",
                ),
            ],
            className="grid-2 test-grid",
        ),
        callout(
            "A near miss is not a zero",
            html.P(
                "A p-value just above 0.05 is not evidence that nothing happened. The "
                "test is conditional on one date; the search is conditional on the model "
                "and the BIC penalty. Both are consistent with a small or short-lived "
                "break that this sample cannot pin down."
            ),
            tone="clay",
            label="How to read the two results",
        ),
        html.Div(
            [
                card(
                    [
                        html.Div(
                            chip("Stable across tested lengths", "good"),
                            className="chip-row",
                        ),
                        data_table(
                            ["Min. seg.", "Breaks", "SSR", "BIC"],
                            SENSITIVITY_ROWS,
                            numeric_cols={0, 1, 2, 3},
                            caption=(
                                "The zero-break result is unchanged at minimum segment "
                                "lengths 24, 30, and 36 months; one segment is preferred "
                                "in every case."
                            ),
                        ),
                    ],
                    kicker="Sensitivity",
                    title="The zero-break result is stable",
                    subtitle="Each row re-estimates the DP/BIC search with a different minimum segment length.",
                ),
                card(
                    [
                        dcc.Graph(
                            figure=SERIAL_FIGURE,
                            config=plot_config(),
                            className="chart",
                            style={"height": "300px"},
                        ),
                        html.P(
                            "Every model rejects the null of no autocorrelation at every "
                            "reported lag. The weakest evidence is still p = 0.021 "
                            "(AR(1,12), lag 18). HAC covariance adjusts inference; it does "
                            "not remove dependence from the residuals.",
                            className="chart-note",
                        ),
                    ],
                    kicker="Residual diagnostics",
                    title="Autocorrelation does not go away",
                    subtitle="Ljung-Box tests, shown as −log10(p) so that stronger evidence is higher.",
                ),
            ],
            className="grid-2 diagnostics-grid",
        ),
        html.Div(
            [
                card(
                    [
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.Span("Log CPI", className="diag-series"),
                                        chip("Non-stationary", "warn"),
                                    ],
                                    className="diag-row",
                                ),
                                html.P(
                                    "ADF and KPSS agree: the log level is plausibly I(1).",
                                    className="diag-copy",
                                ),
                            ],
                            className="diag-item",
                        ),
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.Span("Δ log CPI", className="diag-series"),
                                        chip("Stationary", "good"),
                                    ],
                                    className="diag-row",
                                ),
                                html.P(
                                    "The first difference is plausibly I(0) and is the series "
                                    "used in the growth regression.",
                                    className="diag-copy",
                                ),
                            ],
                            className="diag-item",
                        ),
                        inline_note(
                            "Stationarity is a precondition for the regression, not a solution "
                            "to residual dependence.",
                            tone="neutral",
                        ),
                    ],
                    kicker="Unit-root checks",
                    title="Level versus growth",
                    subtitle="ADF and KPSS point in the same direction.",
                ),
                card(
                    key_value_rows(
                        [
                            ("Dependent variable", "100 × Δ log CPI"),
                            ("Trend", "Linear time trend"),
                            ("HAC lags", "12"),
                            ("Min. segment", "24 / 30 / 36"),
                            ("Max. breaks", "4"),
                        ]
                    ),
                    kicker="Specification",
                    title="What was estimated",
                    subtitle="The growth regression behind the test and the search.",
                ),
            ],
            className="grid-2",
        ),
        card(
            data_table(
                ["Analysis", "Finding", "Interpretation"],
                LEDGER_ROWS,
                caption=(
                    "The full result ledger from "
                    "outputs/tables/real_world_final_results.csv."
                ),
            ),
            kicker="Ledger",
            title="What the application found",
            subtitle="A compact record of the reported empirical results.",
            className="ledger-card",
        ),
        callout(
            "What this does — and does not — show",
            html.P(
                "The conclusion is specific to this CPI measure, sample period, "
                "transformation, regression specification, and minimum segment length. "
                "It does not establish that the Indian CPI process experienced no structural "
                "changes of any kind. The April 2020 test is not an exhaustive search over "
                "all possible break dates, and residual autocorrelation remains an important "
                "diagnostic concern."
            ),
            tone="neutral",
            label="Scope",
        ),
        html.Details(
            [
                html.Summary("Data and specification"),
                html.Ul(
                    [
                        html.Li(
                            "All-India, combined, general CPI; monthly observations from "
                            "January 2013 to December 2024 (144 observations)."
                        ),
                        html.Li(
                            "The level is logged. Monthly growth is 100 × Δ log CPI, which is "
                            "the dependent variable in the break analysis."
                        ),
                        html.Li(
                            "The pre-specified test uses a HAC-robust joint Wald test at "
                            "April 2020 with 12 lags; it is not the textbook classical Chow F-test."
                        ),
                        html.Li(
                            "DP/BIC is estimated on growth with a linear trend. Minimum segment "
                            "lengths of 24, 30, and 36 are reported; the maximum number of breaks "
                            "is 4."
                        ),
                        html.Li(
                            "Ljung-Box diagnostics are reported for the baseline model, an AR(1) "
                            "model, and an AR(1,12) model."
                        ),
                    ]
                ),
            ],
            className="caveat-details",
        ),
    ],
    className="page cpi-page",
)


@callback(
    Output("cpi-chart", "figure"),
    Output("cpi-chart-note", "children"),
    Output("cpi-window", "children"),
    Input("cpi-view", "value"),
    Input("cpi-overlays", "value"),
    Input("cpi-years", "value"),
)
def update_cpi_chart(view, overlays, years):
    overlays = overlays or []
    figure = go.Figure()
    window = CPI[CPI["date"].dt.year.between(*years)]
    trend = CPI_GROWTH_TREND[CPI_GROWTH_TREND["date"].dt.year.between(*years)]

    if view == "index":
        y = window["index"]
        y_title = "CPI index (2012 = 100)"
        hover = "%{x|%b %Y}<br><b>%{y:.1f}</b> index<extra></extra>"
        note = (
            "All-India CPI index (2012 = 100)."
        )
    elif view == "log":
        y = window["log_cpi"]
        y_title = "log CPI"
        hover = "%{x|%b %Y}<br><b>%{y:.4f}</b> log index<extra></extra>"
        note = (
            "Log CPI. The level is plausibly I(1); the break analysis is conducted on its "
            "first difference."
        )
    else:
        y = window["growth"]
        y_title = "100 × Δ log CPI"
        hover = "%{x|%b %Y}<br><b>%{y:.2f}%</b> monthly growth<extra></extra>"
        note = (
            "Monthly growth is 100 × Δ log CPI. The optional trend is fitted over the full sample."
        )

    figure.add_trace(
        go.Scatter(
            x=window["date"],
            y=y,
            mode="lines",
            name="Series",
            line={"color": EMERALD, "width": 1.8},
            hovertemplate=hover,
        )
    )

    if view == "growth":
        figure.add_hline(
            y=0,
            line={"color": LINE_STRONG, "width": 1},
            layer="below",
        )
        if "trend" in overlays:
            figure.add_trace(
                go.Scatter(
                    x=trend["date"],
                    y=trend["trend"],
                    mode="lines",
                    name="OLS trend",
                    line={"color": BLUE, "width": 2, "dash": "dash"},
                    hovertemplate="%{x|%b %Y}<br>trend %{y:.2f}%<extra></extra>",
                )
            )
            last = trend.iloc[-1]
            figure.add_annotation(
                x=last["date"],
                y=last["trend"],
                text="OLS trend",
                showarrow=False,
                xanchor="right",
                yanchor="bottom",
                font={"family": "IBM Plex Mono, monospace", "size": 9, "color": BLUE},
            )

    if "break" in overlays and years[0] <= CPI_BREAK_DATE.year <= years[1]:
        figure.add_vrect(
            x0=CPI_BREAK_DATE,
            x1=window["date"].max(),
            fillcolor=CLAY,
            opacity=0.045,
            line_width=0,
            layer="below",
        )
        add_vertical_line(
            figure,
            CPI_BREAK_DATE,
            color=CLAY,
            dash="dot",
            width=1.4,
            label="Apr 2020",
            label_y=1.0,
            label_xanchor="left",
        )

    figure.update_layout(
        **base_layout(
            height=430,
            showlegend=False,
            hovermode="x unified",
            margin={"l": 8, "r": 18, "t": 30, "b": 8},
        )
    )
    style_axes(
        figure,
        x_title=None,
        y_title=y_title,
        y_tickformat=".1f" if view != "growth" else ".0f",
    )
    figure.update_xaxes(
        dtick="M12" if years[1] - years[0] > 2 else "M3",
        tickformat="%Y" if years[1] - years[0] > 2 else "%b %y",
        hoverformat="%b %Y",
        showspikes=True,
        spikemode="across",
        spikecolor=rgba(MUTED, 0.35),
        spikethickness=1,
    )
    if view == "growth":
        figure.update_yaxes(ticksuffix="%")

    if view != "growth" and "trend" in overlays:
        note += " The OLS trend overlay applies to monthly growth only."

    unit = "%" if view == "growth" else ""
    summary = (f"{years[0]}–{years[1]} · {y.count()} observations · "
               f"Mean {y.mean():.2f}{unit} · Range {y.min():.2f}{unit} to {y.max():.2f}{unit}")
    return figure, note + " The test results below use the full study period.", summary
