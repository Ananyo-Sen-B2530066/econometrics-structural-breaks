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
    kpi,
    page_header,
    source_note,
)
from data import (
    MC_BREAK_SHARES,
    MC_RAW,
    MC_SUMMARY,
    SCENARIO_META,
    SCENARIO_ORDER,
    pct,
    scenario_frame,
)
from theme import (
    BREAK_COLORS,
    CLAY,
    EMERALD,
    GOLD,
    INK,
    LINE,
    MUTED,
    SERIES_COLORS,
    add_vertical_line,
    base_layout,
    legend_key,
    plot_config,
    rgba,
    style_axes,
)

dash.register_page(
    __name__,
    path="/simulation",
    name="Simulation Lab",
    title="Simulation Lab · Structural Breaks",
    order=2,
)

SCENARIO_LABELS = [
    f'{SCENARIO_META[name]["code"]} · {SCENARIO_META[name]["label"]}'
    for name in SCENARIO_ORDER
]

SUMMARY_BY_SCENARIO = MC_SUMMARY.set_index("scenario")


def scenario_selector() -> dcc.RadioItems:
    options = []
    for name in SCENARIO_ORDER:
        meta = SCENARIO_META[name]
        options.append(
            {
                "label": html.Div(
                    [
                        html.Span(meta["code"], className="scenario-code"),
                        html.Span(meta["label"], className="scenario-name"),
                        html.Span(meta["tagline"], className="scenario-tagline"),
                    ],
                    className="scenario-option-inner",
                ),
                "value": name,
            }
        )
    return dcc.RadioItems(
        id="sim-scenario",
        options=options,
        value="S2_intercept_break",
        className="scenario-switcher",
        labelClassName="scenario-option",
        inputClassName="scenario-input",
    )


def time_figure(scenario: str) -> go.Figure:
    meta = SCENARIO_META[scenario]
    frame = scenario_frame(scenario)
    figure = go.Figure()

    for regime, group in frame.groupby("regime"):
        figure.add_vrect(
            x0=float(group["time"].min()) - 0.5,
            x1=float(group["time"].max()) + 0.5,
            fillcolor=rgba(EMERALD if regime % 2 == 1 else CLAY, 0.04),
            line_width=0,
            layer="below",
        )

    figure.add_trace(
        go.Scatter(
            x=frame["time"],
            y=frame["Y"],
            mode="lines",
            name="Observed Y",
            line={"color": INK, "width": 1.4},
            hovertemplate="Observation %{x}<br>Y = %{y:.2f}<extra></extra>",
        )
    )

    true_label = "Variance break" if scenario == "S5_variance_break" else "True break"
    for point in meta["true_breaks"]:
        add_vertical_line(
            figure,
            point + 0.5,
            color=CLAY,
            dash="dash",
            width=1.3,
        )
    if meta["true_breaks"]:
        figure.add_trace(legend_key(true_label, CLAY, "dash"))

    for point in meta["selected_breaks"]:
        add_vertical_line(
            figure,
            point + 0.5,
            color=EMERALD,
            dash="dot",
            width=1.6,
        )
    if meta["selected_breaks"]:
        figure.add_trace(legend_key("Selected break", EMERALD, "dot"))

    figure.update_layout(
        **base_layout(
            height=400,
            showlegend=bool(meta["true_breaks"] or meta["selected_breaks"]),
            hovermode="x unified",
            margin={"l": 8, "r": 18, "t": 38, "b": 8},
        )
    )
    style_axes(figure, x_title="Observation (1–300)", y_title="Y")
    figure.update_xaxes(range=[0.5, 300.5])
    return figure


def scatter_figure(scenario: str) -> go.Figure:
    frame = scenario_frame(scenario)
    figure = go.Figure()

    for index, (regime, group) in enumerate(frame.groupby("regime")):
        color = SERIES_COLORS[index % len(SERIES_COLORS)]
        figure.add_trace(
            go.Scatter(
                x=group["X"],
                y=group["Y"],
                mode="markers",
                name=f"Regime {int(regime)}",
                marker={
                    "size": 5,
                    "color": color,
                    "opacity": 0.68,
                    "line": {"width": 0},
                },
                hovertemplate=(
                    "Regime " + str(int(regime)) + "<br>"
                    "X = %{x:.2f}<br>Y = %{y:.2f}<extra></extra>"
                ),
            )
        )
        coefficients = np.polyfit(group["X"], group["Y"], 1)
        x_line = np.linspace(group["X"].min(), group["X"].max(), 60)
        y_line = np.polyval(coefficients, x_line)
        figure.add_trace(
            go.Scatter(
                x=x_line,
                y=y_line,
                mode="lines",
                line={"color": color, "width": 2},
                hoverinfo="skip",
                showlegend=False,
            )
        )

    figure.update_layout(
        **base_layout(height=400, showlegend=True, hovermode="closest")
    )
    style_axes(figure, x_title="X", y_title="Y")
    return figure


def performance_figure(selected: str) -> go.Figure:
    rows = MC_SUMMARY.set_index("scenario").loc[SCENARIO_ORDER]
    values = rows["Bai_correct_count_rate"].to_numpy() * 100
    lower = rows["Bai_correct_count_rate_CI_Lower"].to_numpy() * 100
    upper = rows["Bai_correct_count_rate_CI_Upper"].to_numpy() * 100
    colors = [
        EMERALD if name == selected else rgba(EMERALD, 0.26)
        for name in SCENARIO_ORDER
    ]
    figure = go.Figure(
        go.Bar(
            x=values,
            y=SCENARIO_LABELS,
            orientation="h",
            marker={"color": colors, "line": {"width": 0}},
            error_x={
                "type": "data",
                "symmetric": False,
                "array": upper - values,
                "arrayminus": values - lower,
                "color": MUTED,
                "thickness": 1,
                "width": 3,
            },
            text=[f"{value:.1f}%" for value in values],
            textposition="outside",
            textfont={"family": "IBM Plex Mono, monospace", "size": 10, "color": INK},
            hovertemplate="%{y}<br><b>%{x:.1f}%</b> correct break count<extra></extra>",
        )
    )
    figure.update_layout(
        **base_layout(
            height=330,
            showlegend=False,
            hovermode="closest",
            margin={"l": 8, "r": 34, "t": 12, "b": 8},
        )
    )
    style_axes(figure, x_title="Correct break count (%)", x_range=[0, 108])
    figure.update_xaxes(showgrid=True, gridcolor=LINE)
    figure.update_yaxes(showgrid=False)
    return figure


def distribution_figure() -> go.Figure:
    labels = SCENARIO_LABELS
    figure = go.Figure()
    for breaks in range(5):
        values = MC_BREAK_SHARES[breaks].to_numpy() * 100
        text = [f"{value:.0f}%" if value >= 2 else "" for value in values]
        figure.add_trace(
            go.Bar(
                x=values,
                y=labels,
                orientation="h",
                name=f"{breaks} break{'s' if breaks != 1 else ''}",
                marker={"color": BREAK_COLORS[breaks], "line": {"width": 0}},
                text=text,
                textposition="inside",
                insidetextanchor="middle",
                textfont={
                    "family": "IBM Plex Mono, monospace",
                    "size": 10,
                    "color": "white" if breaks in (0, 1, 4) else INK,
                },
                customdata=np.full(len(labels), breaks),
                hovertemplate=(
                    "%{y}<br><b>%{x:.1f}%</b> selected %{customdata} break(s)"
                    "<extra></extra>"
                ),
            )
        )
    figure.update_layout(
        **base_layout(
            height=330,
            showlegend=True,
            hovermode="closest",
            margin={"l": 8, "r": 18, "t": 38, "b": 8},
        )
    )
    figure.update_layout(barmode="stack", bargap=0.28)
    style_axes(figure, x_title="Share of replications", x_range=[0, 100])
    figure.update_xaxes(showgrid=True, gridcolor=LINE, ticksuffix="%")
    figure.update_yaxes(showgrid=False)
    return figure


def scenario_detail(scenario: str, view: str) -> html.Div:
    meta = SCENARIO_META[scenario]
    summary = SUMMARY_BY_SCENARIO.loc[scenario]
    true_coefficient_breaks = 0 if scenario == "S5_variance_break" else len(meta["true_breaks"])
    selected_count = meta["selected_break_count"]
    true_break_label = (
        "True coefficient break"
        if true_coefficient_breaks == 1
        else "True coefficient breaks"
    )
    selected_break_label = (
        "Selected coefficient break"
        if selected_count == 1
        else "Selected coefficient breaks"
    )
    correct_rate = float(summary["Bai_correct_count_rate"])
    mae = float(summary["Bai_breakpoint_MAE"])

    if scenario == "S5_variance_break":
        true_breaks_text = "Variance change at 150"
    elif meta["true_breaks"]:
        true_breaks_text = "True break at " + ", ".join(str(point) for point in meta["true_breaks"])
    else:
        true_breaks_text = "No true break"

    if scenario == "S1_no_break":
        detail_note = (
            "No true break. The 99.5% rate is the share of runs that correctly select "
            "zero breaks; the 0.5% tail is false detection."
        )
    elif scenario == "S5_variance_break":
        detail_note = (
            "Only the error variance changes. The 94.5% rate is the share of runs that "
            "correctly select zero coefficient breaks; the 5.5% tail is a false "
            "coefficient-break detection, not a failure to detect variance."
        )
    else:
        detail_note = (
            f"{true_breaks_text}. The detector selects {selected_count} break"
            f"{'s' if selected_count != 1 else ''} in "
            f"{pct(correct_rate, 1)} of runs. Its average location error, conditional "
            f"on the count being right, is {mae:.2f} observations."
        )

    chart = time_figure(scenario) if view == "time" else scatter_figure(scenario)
    chart_note = (
        "Representative sample, not a user-selected replication. True breaks in clay; "
        "BIC-selected breaks in emerald. The DP model regresses Y on X; observation "
        "order is a visual aid, not the regression specification."
    )
    if scenario == "S5_variance_break":
        chart_note += (
            " The vertical line marks the variance change; it is not a coefficient break."
        )
    elif view == "xy":
        chart_note += " Lines are OLS fits within each true regime."

    return html.Div(
        [
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(meta["code"], className="scenario-code-big"),
                            html.Div(
                                [
                                    html.H2(meta["label"], className="scenario-title"),
                                    html.P(meta["description"], className="scenario-description"),
                                ],
                                className="scenario-head-copy",
                            ),
                        ],
                        className="scenario-head-main",
                    ),
                    html.Div(
                        [
                            html.Span(meta["dgp"], className="dgp-pill"),
                            chip(true_breaks_text, "neutral"),
                        ],
                        className="scenario-head-chips",
                    ),
                ],
                className="scenario-head",
            ),
            html.Div(
                [
                    kpi(str(true_coefficient_breaks), true_break_label, "Known in the DGP"),
                    kpi(
                        str(selected_count),
                        selected_break_label,
                        "BIC-selected DP segmentation",
                        tone="clay",
                    ),
                    kpi(
                        pct(correct_rate, 1),
                        "Correct-count rate",
                        "Across 1,000 replications",
                        tone="blue",
                    ),
                    kpi(
                        f"{mae:.2f}",
                        "Location MAE | correct count",
                        "Observations from the true date",
                        tone="gold",
                    ),
                ],
                className="kpi-grid scenario-kpis",
            ),
            card(
                [
                    dcc.Graph(
                        figure=chart,
                        config=plot_config(),
                        className="chart",
                        style={"height": "400px"},
                    ),
                    html.Div(chart_note, className="chart-note"),
                ],
                kicker="Representative sample",
                title="Where the detector looks",
                subtitle=(
                    "The time-order view shows the break dates; the X–Y view shows the "
                    "regression relationship."
                ),
            ),
            inline_note(
                detail_note,
                tone="clay" if scenario in ("S1_no_break", "S5_variance_break") else "neutral",
            ),
        ],
        className="scenario-detail",
    )


def chow_dp_rows():
    rows = []
    for name in SCENARIO_ORDER:
        summary = SUMMARY_BY_SCENARIO.loc[name]
        chow = summary["Chow_rejection_rate"]
        rows.append(
            [
                f'{SCENARIO_META[name]["code"]} · {SCENARIO_META[name]["label"]}',
                "—" if np.isnan(chow) else pct(float(chow), 1),
                pct(float(summary["Bai_correct_count_rate"]), 1),
                f'{float(summary["Bai_breakpoint_MAE"]):.2f}',
            ]
        )
    return rows


layout = html.Div(
    [
        page_header(
            "Simulation / Monte Carlo",
            "Five worlds, one detector.",
            "Each scenario is repeated 1,000 times. The detector sees 300 observations, "
            "a minimum segment of 30, and up to four breaks. The question is not whether "
            "it can find a break — it is whether it can recover the right number.",
            meta=[
                chip("5 scenarios"),
                chip("1,000 replications each"),
                chip("n = 300"),
            ],
        ),
        html.Div(
            [
                kpi("5,000", "Simulation replications", "Five data-generating processes", tone="emerald"),
                kpi("99.0–99.6%", "Correct count, S2–S4", "Coefficient-break worlds", tone="blue"),
                kpi("99.5%", "Zero-break rate, S1", "Stable world", tone="gold"),
                kpi("94.5%", "Zero-break rate, S5", "Variance-only change", tone="clay"),
            ],
            className="kpi-grid",
        ),
        card(
            [
                scenario_selector(),
                html.Div(
                    [
                        html.Div(
                            [
                                html.Div("View", className="control-label"),
                                dcc.RadioItems(
                                    id="sim-view",
                                    options=[
                                        {"label": "Observation order", "value": "time"},
                                        {"label": "Y vs X", "value": "xy"},
                                    ],
                                    value="time",
                                    className="segmented",
                                    labelClassName="segment",
                                    inputClassName="segment-input",
                                ),
                            ],
                            className="control-group",
                        ),
                        html.Div(
                            [
                                html.Span("Select a world to update the sample and the report card.", className="control-hint"),
                            ],
                            className="control-group",
                        ),
                    ],
                 className="control-row scenario-controls",
                ),
                html.Div([
                    html.Div("Inspect saved runs", className="card-kicker"),
                    html.H3("When did the detector miss the count?", className="card-title"),
                    dcc.RadioItems(id="sim-outcome", options=[
                        {"label": "All runs", "value": "all"},
                        {"label": "Correct count", "value": "correct"},
                        {"label": "Incorrect count", "value": "incorrect"},
                    ], value="incorrect", className="segmented",
                        labelClassName="segment", inputClassName="segment-input"),
                    html.Div(id="sim-outcome-result", className="live-result", **{"aria-live": "polite"}),
                ], className="lab-strip"),
            ],
            kicker="Choose a world",
            title="Five data-generating scenarios",
            subtitle="The selected scenario is highlighted in the performance chart below.",
        ),
        html.Div(
            id="scenario-detail",
            children=scenario_detail("S2_intercept_break", "time"),
        ),
        html.Div(
            [
                card(
                    [
                        dcc.Graph(
                            id="sim-performance",
                            figure=performance_figure("S2_intercept_break"),
                            config=plot_config(),
                            className="chart",
                            style={"height": "330px"},
                        ),
                        html.Div(
                            "Error bars are 95% Wilson intervals. The highlighted bar is "
                            "the scenario selected above.",
                            className="chart-note",
                        ),
                    ],
                    kicker="Report card",
                    title="Correct break count",
                    subtitle="The share of replications in which the selected number of breaks equals the truth.",
                ),
                card(
                    [
                        dcc.Graph(
                            id="sim-distribution",
                            figure=distribution_figure(),
                            config=plot_config(),
                            className="chart",
                            style={"height": "330px"},
                        ),
                        html.Div(
                            "The full distribution matters: a high correct-count rate can "
                            "still hide a meaningful tail of over- or under-selection.",
                            className="chart-note",
                        ),
                    ],
                    kicker="Report card",
                    title="What the detector selected",
                    subtitle="Selected number of breaks, as a share of replications in each scenario.",
                ),
            ],
            className="grid-2 report-grid",
        ),
        card(
            data_table(
                ["Scenario", "Chow rejection", "DP correct count", "Location MAE"],
                chow_dp_rows(),
                numeric_cols={1, 2, 3},
                caption=(
                    "Chow uses the true break date when it is known, and a midpoint "
                    "placebo in the stable world; it is not available for the variance-only "
                    "DGP. DP/BIC searches unknown dates. MAE is conditional on the selected "
                    "count being correct."
                ),
            ),
            kicker="Comparison",
            title="Two detectors, different jobs",
            subtitle="A pre-specified test and an unknown-date search can agree on the existence of a break while answering different questions.",
        ),
        callout(
            "What “correct” means here",
            html.P(
                [
                    "The detector is judged on the ",
                    html.Strong("number"),
                    " of breaks, not the exact date. Location error is averaged only over "
                    "runs where the count is right, so it measures precision among successful "
                    "runs. S5 has no coefficient break; its rate is the share of runs that "
                    "correctly select zero coefficient breaks. It is a false-positive test, "
                    "not a variance-break power test.",
                ]
            ),
            label="Read the metric carefully",
        ),
        source_note(
            "Source: results/monte_carlo_raw.csv · outputs/tables/monte_carlo_summary.csv · "
            "data/processed/S1–S5 scenario samples."
        ),
    ],
    className="page simulation-page",
)


@callback(Output("sim-outcome-result", "children"), Input("sim-scenario", "value"),
          Input("sim-outcome", "value"))
def inspect_outcomes(scenario, outcome):
    runs = MC_RAW[MC_RAW["scenario"] == scenario]
    selected = runs if outcome == "all" else runs[runs["bai_correct_count"] == (outcome == "correct")]
    counts = selected["bai_break_count"].value_counts().sort_index()
    return [
        html.Strong(f"{len(selected):,} of {len(runs):,} runs · {SCENARIO_META[scenario]['label']}"),
        html.Div("Selected break count → number of runs", className="control-hint"),
        html.Div([html.Span(f"{count} {'break' if count == 1 else 'breaks'} → {total:,}", className="chip")
                  for count, total in counts.items()] or ["No matching runs."], className="chip-row"),
    ]


@callback(
    Output("scenario-detail", "children"),
    Output("sim-performance", "figure"),
    Output("sim-distribution", "figure"),
    Input("sim-scenario", "value"),
    Input("sim-view", "value"),
)
def update_simulation(scenario: str, view: str):
    return (
        scenario_detail(scenario, view),
        performance_figure(scenario),
        distribution_figure(),
    )
