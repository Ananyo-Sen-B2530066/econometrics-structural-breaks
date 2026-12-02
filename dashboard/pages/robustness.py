from __future__ import annotations

import dash
import numpy as np
import plotly.graph_objects as go
from dash import MATCH, Input, Output, State, callback, dcc, html

from components import (
    callout,
    card,
    chip,
    data_table,
    kpi,
    page_header,
    source_note,
)
from data import (
    FACTOR_META,
    FACTOR_ORDER,
    RB_SUMMARY,
    format_level,
    pct,
)
from theme import (
    BLUE,
    CLAY,
    EMERALD,
    INK,
    LINE,
    MUTED,
    base_layout,
    plot_config,
    style_axes,
)

dash.register_page(
    __name__,
    path="/robustness",
    name="Robustness",
    title="Robustness · Structural Breaks",
    order=3,
)

MAGNITUDE = RB_SUMMARY[RB_SUMMARY["experiment"] == "Break_Magnitude"].set_index("level")
NOISE = RB_SUMMARY[RB_SUMMARY["experiment"] == "Error_Variance"].set_index("level")
SAMPLE = RB_SUMMARY[RB_SUMMARY["experiment"] == "Sample_Size"].set_index("level")
LOCATION = RB_SUMMARY[RB_SUMMARY["experiment"] == "Break_Location"].set_index("level")

WORST_CORRECT = RB_SUMMARY.loc[RB_SUMMARY["correct_rate"].idxmin()]
WORST_MAE = RB_SUMMARY.loc[RB_SUMMARY["conditional_mae"].idxmax()]
WORST_CORRECT_FACTOR = FACTOR_META[WORST_CORRECT["experiment"]]["label"]
WORST_MAE_FACTOR = FACTOR_META[WORST_MAE["experiment"]]["label"]

MAG_LOW_RATE = float(MAGNITUDE.loc[0.5, "correct_rate"])
NOISE_MIN_RATE = float(NOISE["correct_rate"].min())
NOISE_MAX_RATE = float(NOISE["correct_rate"].max())
NOISE_MIN_MAE = float(NOISE["conditional_mae"].min())
NOISE_MAX_MAE = float(NOISE["conditional_mae"].max())
SAMPLE_100_RATE = float(SAMPLE.loc[100, "correct_rate"])
SAMPLE_100_TIME = float(SAMPLE.loc[100, "avg_time"]) * 1000
SAMPLE_500_TIME = float(SAMPLE.loc[500, "avg_time"]) * 1000


def factor_selector() -> dcc.RadioItems:
    options = []
    for name in FACTOR_ORDER:
        meta = FACTOR_META[name]
        levels = " · ".join(format_level(name, value) for value in meta["levels"])
        options.append(
            {
                "label": html.Div(
                    [
                        html.Span(meta["short"], className="factor-short"),
                        html.Span(meta["label"], className="factor-name"),
                        html.Span(levels, className="factor-levels"),
                    ],
                    className="factor-option-inner",
                ),
                "value": name,
            }
        )
    return dcc.RadioItems(
        id="rb-factor",
        options=options,
        value="Break_Magnitude",
        className="factor-switcher",
        labelClassName="factor-option",
        inputClassName="factor-input",
    )


def correct_figure(experiment: str) -> go.Figure:
    rows = RB_SUMMARY[RB_SUMMARY["experiment"] == experiment].sort_values("level")
    values = rows["correct_rate"].to_numpy() * 100
    lower = rows["correct_lower"].to_numpy() * 100
    upper = rows["correct_upper"].to_numpy() * 100
    colors = [
        CLAY if value < 90 else EMERALD
        for value in values
    ]
    customdata = np.stack([lower, upper], axis=1)
    figure = go.Figure(
        go.Bar(
            x=rows["level_label"],
            y=values,
            marker={"color": colors, "line": {"width": 0}},
            error_y={
                "type": "data",
                "symmetric": False,
                "array": upper - values,
                "arrayminus": values - lower,
                "color": MUTED,
                "thickness": 1,
                "width": 4,
            },
            text=[f"{value:.1f}%" for value in values],
            textposition="outside",
            textfont={"family": "IBM Plex Mono, monospace", "size": 10, "color": INK},
            customdata=customdata,
            hovertemplate=(
                "%{x}<br><b>%{y:.1f}%</b> correct count<br>"
                "95% CI: %{customdata[0]:.1f}–%{customdata[1]:.1f}%<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        **base_layout(
            height=330,
            showlegend=False,
            hovermode="closest",
            margin={"l": 8, "r": 18, "t": 22, "b": 8},
        )
    )
    style_axes(
        figure,
        x_title=FACTOR_META[experiment]["x_title"],
        y_title="Correct break count (%)",
        y_range=[0, 108],
    )
    figure.update_yaxes(showgrid=True, gridcolor=LINE)
    figure.update_xaxes(showgrid=False)
    figure.update_layout(bargap=0.38)
    return figure


def mae_figure(experiment: str) -> go.Figure:
    rows = RB_SUMMARY[RB_SUMMARY["experiment"] == experiment].sort_values("level")
    values = rows["conditional_mae"].to_numpy()
    maximum = float(values.max()) if len(values) else 0.0
    colors = [
        CLAY if maximum > 2 and value == maximum else BLUE
        for value in values
    ]
    figure = go.Figure(
        go.Bar(
            x=rows["level_label"],
            y=values,
            marker={"color": colors, "line": {"width": 0}},
            text=[f"{value:.2f}" for value in values],
            textposition="outside",
            textfont={"family": "IBM Plex Mono, monospace", "size": 10, "color": INK},
            hovertemplate="%{x}<br><b>%{y:.2f}</b> observations<extra></extra>",
        )
    )
    figure.update_layout(
        **base_layout(
            height=330,
            showlegend=False,
            hovermode="closest",
            margin={"l": 8, "r": 18, "t": 22, "b": 8},
        )
    )
    style_axes(
        figure,
        x_title=FACTOR_META[experiment]["x_title"],
        y_title="Mean absolute error (obs.)",
        y_range=[0, max(0.1, maximum * 1.18)],
    )
    figure.update_yaxes(showgrid=True, gridcolor=LINE)
    figure.update_xaxes(showgrid=False)
    figure.update_layout(bargap=0.38)
    return figure


def factor_table(experiment: str) -> html.Div:
    rows = RB_SUMMARY[RB_SUMMARY["experiment"] == experiment].sort_values("level")
    table_rows = []
    for _, row in rows.iterrows():
        table_rows.append(
            [
                row["level_label"],
                pct(float(row["correct_rate"]), 1),
                f'{pct(float(row["correct_lower"]), 1)}–{pct(float(row["correct_upper"]), 1)}',
                f'{float(row["conditional_mae"]):.2f}',
                f'{float(row["avg_time"]) * 1000:.1f} ms',
            ]
        )
    return data_table(
        ["Level", "Correct count", "95% CI", "Conditional MAE", "Avg. runtime"],
        table_rows,
        numeric_cols={1, 3, 4},
        caption=(
            "MAE is conditional on the selected break count being correct. "
            "Runtime is the DP fit only; it is not a cross-implementation benchmark."
        ),
    )


def factor_detail(experiment: str) -> html.Div:
    meta = FACTOR_META[experiment]
    index = FACTOR_ORDER.index(experiment) + 1
    return html.Div(
        [
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(f"Factor {index:02d}", className="factor-index"),
                            html.H2(meta["label"], className="factor-title"),
                            html.P(meta["question"], className="factor-question"),
                        ],
                        className="factor-head-copy",
                    ),
                    html.Div(
                        [
                            chip("One factor at a time", "neutral"),
                            chip(
                                " · ".join(
                                    format_level(experiment, value)
                                    for value in meta["levels"]
                                ),
                                "neutral",
                            ),
                        ],
                        className="chip-row",
                    ),
                ],
                className="factor-head",
            ),
            html.Div([
                html.H3("Compare two settings", className="card-title"),
                html.P("Drag the endpoints to compare saved configurations. Changes are right minus left.",
                       className="card-sub"),
                dcc.RangeSlider(id={"type": "rb-levels", "factor": experiment},
                                min=0, max=len(meta["levels"]) - 1, step=1,
                                value=[0, len(meta["levels"]) - 1], allowCross=False,
                                marks={i: format_level(experiment, v) for i, v in enumerate(meta["levels"])}),
                html.Div(id={"type": "rb-change", "factor": experiment}, className="live-result",
                         **{"aria-live": "polite"}),
            ], className="lab-panel"),
            html.Div(
                [
                    card(
                        [
                            dcc.Graph(
                                figure=correct_figure(experiment),
                                config=plot_config(),
                                className="chart",
                                style={"height": "330px"},
                            ),
                            html.Div(
                                "Bars show the correct-count rate; error bars are 95% "
                                "Wilson intervals.",
                                className="chart-note",
                            ),
                        ],
                        kicker="Detection",
                        title="Correct break count",
                        subtitle="Share of the 200 replications in which the selected count equals the truth.",
                    ),
                    card(
                        [
                            dcc.Graph(
                                figure=mae_figure(experiment),
                                config=plot_config(),
                                className="chart",
                                style={"height": "330px"},
                            ),
                            html.Div(
                                "Location error is averaged only over runs where the "
                                "selected count is correct.",
                                className="chart-note",
                            ),
                        ],
                        kicker="Precision",
                        title="Location error",
                        subtitle="Mean absolute distance, in observations, from the true break date.",
                    ),
                ],
                className="grid-2 factor-charts",
            ),
            card(
                factor_table(experiment),
                kicker="Table",
                title="Configuration-level results",
                subtitle="The numbers behind the two charts.",
            ),
            callout(
                "What this factor shows",
                html.P(meta["finding"]),
                label="Interpretation",
            ),
        ],
        className="factor-detail",
    )


layout = html.Div(
    [
        page_header(
            "Robustness / one factor at a time",
            "What makes a break easier to see?",
            "Fourteen configurations, 200 replications each. Everything not varied is "
            "held at n = 300, σ = 1, a 3-unit intercept shift, and a midpoint break. "
            "Each panel changes one input at a time.",
            meta=[
                chip("14 configurations"),
                chip("200 replications each"),
                chip("Single intercept break"),
            ],
        ),
        card(factor_selector(), kicker="Explore the experiment", title="Choose a factor",
             subtitle="Switch factors, then compare two settings using the handles below."),
        html.Div(id="factor-detail", children=factor_detail("Break_Magnitude")),
        html.Div(
            [
                kpi("14", "Configurations", "Four design factors", tone="emerald"),
                kpi("2,800", "Robustness replications", "200 per configuration", tone="blue"),
                kpi(
                    pct(float(WORST_CORRECT["correct_rate"]), 1),
                    "Lowest correct count",
                    f'{WORST_CORRECT_FACTOR} · {WORST_CORRECT["level_label"]}',
                    tone="clay",
                ),
                kpi(
                    f'{float(WORST_MAE["conditional_mae"]):.1f}',
                    "Worst location error",
                    f'{WORST_MAE_FACTOR} · {WORST_MAE["level_label"]}',
                    tone="gold",
                ),
            ],
            className="kpi-grid",
        ),
        html.Div(
            [
                card(
                    [
                        html.Div("01", className="finding-index"),
                        html.Div("Break magnitude", className="card-kicker"),
                        html.H2("Magnitude dominates.", className="finding-title"),
                        html.P(
                            "At a 0.5-unit intercept shift, the detector gets the count "
                            f"right {pct(MAG_LOW_RATE, 1)} of the time. From 1.0 upward, "
                            "accuracy is about 98–99.5%.",
                            className="finding-copy",
                        ),
                    ],
                    className="finding-card",
                ),
                card(
                    [
                        html.Div("02", className="finding-index"),
                        html.Div("Error noise", className="card-kicker"),
                        html.H2("Noise costs precision.", className="finding-title"),
                        html.P(
                            "Count accuracy stays between "
                            f"{pct(NOISE_MIN_RATE, 1)} and {pct(NOISE_MAX_RATE, 1)} across "
                            f"σ = 0.5–3. Location error rises from {NOISE_MIN_MAE:.1f} to "
                            f"{NOISE_MAX_MAE:.1f} observations.",
                            className="finding-copy",
                        ),
                    ],
                    className="finding-card finding-card-blue",
                ),
                card(
                    [
                        html.Div("03", className="finding-index"),
                        html.Div("Sample size", className="card-kicker"),
                            html.H2("Larger samples take longer.", className="finding-title"),
                        html.P(
                            f"Accuracy is {pct(SAMPLE_100_RATE, 1)} at n = 100 and reaches "
                            "100% at n = 300 and 500. The DP fit grows from "
                            f"{SAMPLE_100_TIME:.1f} ms to {SAMPLE_500_TIME:.1f} ms.",
                            className="finding-copy",
                        ),
                    ],
                    className="finding-card finding-card-gold",
                ),
            ],
            className="grid-3 findings-grid",
        ),
        callout(
            "The design is deliberately narrow",
            html.P(
                "This is a one-factor-at-a-time robustness check around a single intercept "
                "break. It does not identify interactions, and it does not cover slope breaks "
                "or multiple-break settings. With 200 replications per configuration, a "
                "difference of 1–2 percentage points is within sampling noise. Read the "
                "patterns, not the second decimal place."
            ),
            tone="clay",
            label="Scope",
        ),
        source_note(
            "Source: results/robustness_raw.csv · outputs/tables/robustness_summary.csv. "
            "Wilson intervals computed from the raw replications."
        ),
    ],
    className="page robustness-page",
)


@callback(Output("factor-detail", "children"), Input("rb-factor", "value"))
def update_factor(experiment: str):
    return factor_detail(experiment)


@callback(Output({"type": "rb-change", "factor": MATCH}, "children"),
          Input({"type": "rb-levels", "factor": MATCH}, "value"),
          State({"type": "rb-levels", "factor": MATCH}, "id"))
def compare_levels(indices, control):
    rows = RB_SUMMARY[RB_SUMMARY["experiment"] == control["factor"]].sort_values("level")
    left, right = (rows.iloc[i] for i in indices)
    return [
        html.Strong(f"{left.level_label} → {right.level_label}"),
        html.Div(f"Correct count: {(right.correct_rate - left.correct_rate) * 100:+.1f} percentage points"),
        html.Div(f"Mean location error: {right.conditional_mae - left.conditional_mae:+.2f} observations"),
        html.Div(f"Average runtime: {(right.avg_time - left.avg_time) * 1000:+.2f} ms"),
    ]
