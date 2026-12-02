from __future__ import annotations

import dash
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc, html

from components import (
    callout,
    card,
    eyebrow,
    key_value_rows,
    kpi,
    section_heading,
)
from data import (
    CHOW_P_VALUE,
    CPI_SENSITIVITY,
    MC_RAW,
    MC_SUMMARY,
    RB_RAW,
    SCENARIO_META,
    scenario_frame,
    pct,
)
from theme import CLAY, EMERALD, base_layout, plot_config, style_axes

dash.register_page(
    __name__,
    path="/",
    name="Overview",
    title="Structural Breaks · Overview",
    order=0,
)

TOTAL_REPLICATIONS = len(MC_RAW) + len(RB_RAW)
COEFFICIENT_SCENARIOS = MC_SUMMARY[MC_SUMMARY["scenario"] != "S5_variance_break"]
S1_RATE = float(MC_SUMMARY.loc[MC_SUMMARY["scenario"] == "S1_no_break", "Bai_correct_count_rate"].iloc[0])
S5_RATE = float(MC_SUMMARY.loc[MC_SUMMARY["scenario"] == "S5_variance_break", "Bai_correct_count_rate"].iloc[0])
S2_S4_MIN = float(COEFFICIENT_SCENARIOS.loc[COEFFICIENT_SCENARIOS["scenario"] != "S1_no_break", "Bai_correct_count_rate"].min())
S2_S4_MAX = float(COEFFICIENT_SCENARIOS.loc[COEFFICIENT_SCENARIOS["scenario"] != "S1_no_break", "Bai_correct_count_rate"].max())
SENSITIVITY_BREAKS = sorted(CPI_SENSITIVITY["Selected Breaks"].unique().tolist())

layout = html.Div(
    [
        html.Div(
            [
                html.Div(
                    [
                        eyebrow("Structural breaks / interactive lab"),
                        html.H1(
                            [
                                "Can you spot ",
                                html.Em("the break?"),
                            ],
                            className="page-title hero-title",
                        ),
                        html.P(
                            "This sample contains one intercept shift. Move the divider to "
                            "where you think the relationship changes, then check your estimate.",
                            className="page-lede hero-lede",
                        ),
                        html.Div(
                            [
                                dcc.Link(
                                    ["Explore the CPI case ", html.Span("→")],
                                    href="/cpi",
                                    className="btn btn-primary",
                                ),
                                dcc.Link(
                                    "Open the simulation lab",
                                    href="/simulation",
                                    className="btn btn-secondary",
                                ),
                            ],
                            className="hero-actions",
                        ),
                    ],
                    className="hero-copy",
                ),
                html.Div(
                    [
                        html.Div("Break finder  /  sample S2", className="card-kicker"),
                        html.H2("Place the divider", className="card-title"),
                        dcc.Graph(id="guess-chart", config=plot_config(), style={"height": 235}),
                        html.Label("Split after observation", htmlFor="guess-cut"),
                        dcc.Slider(id="guess-cut", min=30, max=270, step=1, value=95,
                                   marks={30: "30", 150: "150", 270: "270"}),
                        html.Div(id="guess-result", className="live-result", **{"aria-live": "polite"}),
                        html.Button("Reveal true break", id="guess-reveal", n_clicks=0,
                                    className="btn btn-primary"),
                    ],
                    className="lab-panel",
                ),
            ],
            className="hero-grid",
        ),
        html.Div(
            [
                kpi(
                    f"{TOTAL_REPLICATIONS:,}",
                    "Replications",
                    "5,000 simulation + 2,800 robustness",
                ),
                kpi(
                    "5",
                    "Data-generating worlds",
                    "Stable, intercept, slope, multiple, variance",
                    tone="clay",
                ),
                kpi(
                    "144",
                    "CPI observations",
                    "Jan 2013 – Dec 2024, monthly",
                    tone="blue",
                ),
                kpi(
                    f"{CHOW_P_VALUE:.4f}",
                    "April 2020 p-value",
                    "Just above the 5% threshold",
                    tone="gold",
                ),
            ],
            className="kpi-grid overview-kpis",
        ),
        section_heading(
            "01",
            "Three findings",
            "The simulation and the application answer different questions. Read them together.",
        ),
        html.Div(
            [
                card(
                    [
                        html.Div("01", className="finding-index"),
                        html.Div("Simulation · S1–S4", className="card-kicker"),
                        html.H2(
                            "Known breaks are found; the count is the test.",
                            className="finding-title",
                        ),
                        html.P(
                            "Across the coefficient-break scenarios, DP/BIC selects the "
                            f"correct number of breaks in {pct(S2_S4_MIN, 1)}–{pct(S2_S4_MAX, 1)} "
                            "of replications. In the stable world, it selects zero breaks "
                            f"{pct(S1_RATE, 1)} of the time.",
                            className="finding-copy",
                        ),
                        dcc.Link("See the simulation lab →", href="/simulation", className="text-link"),
                    ],
                    className="finding-card",
                ),
                card(
                    [
                        html.Div("02", className="finding-index"),
                        html.Div("Simulation · S5", className="card-kicker"),
                        html.H2(
                            "A variance change is not a coefficient break.",
                            className="finding-title",
                        ),
                        html.P(
                            "When only the error variance changes, the detector selects "
                            f"zero coefficient breaks in {pct(S5_RATE, 1)} of replications. "
                            f"The remaining {pct(1 - S5_RATE, 1)} are false coefficient-break "
                            "detections — not a measure of variance-break power.",
                            className="finding-copy",
                        ),
                        dcc.Link("See the variance scenario →", href="/simulation", className="text-link"),
                    ],
                    className="finding-card finding-card-clay",
                ),
                card(
                    [
                        html.Div("03", className="finding-index"),
                        html.Div("Application · India CPI", className="card-kicker"),
                        html.H2(
                            "The CPI evidence is suggestive, not conclusive.",
                            className="finding-title",
                        ),
                        html.P(
                            f"A HAC-robust Wald test at April 2020 gives p = {CHOW_P_VALUE:.4f}. "
                            f"DP/BIC selects {SENSITIVITY_BREAKS[0]} breaks at minimum segment "
                            "lengths 24, 30, and 36. Residual autocorrelation remains.",
                            className="finding-copy",
                        ),
                        dcc.Link("Open the CPI explorer →", href="/cpi", className="text-link"),
                    ],
                    className="finding-card finding-card-gold",
                ),
            ],
            className="grid-3 findings-grid",
        ),
        section_heading(
            "02",
            "The study at a glance",
            "A simulation study, a robustness check, and one empirical case — all in one repository.",
        ),
        html.Div(
            [
                card(
                    key_value_rows(
                        [
                            ("Scenarios", "5 DGPs × 1,000 replications"),
                            ("Sample", "n = 300 · min. segment 30 · max. 4 breaks"),
                            ("Detectors", "HAC-robust Wald at a known date · DP + BIC"),
                            ("Runtime", "≈ 4 ms per DP fit at n = 300"),
                        ]
                    ),
                    kicker="Part I",
                    title="Monte Carlo simulation",
                    subtitle="How often does each method recover a break we know is there?",
                ),
                card(
                    key_value_rows(
                        [
                            ("Configurations", "14 × 200 replications"),
                            ("Factors", "n · σ · break magnitude · break location"),
                            ("Design", "One-factor-at-a-time, single intercept break"),
                            ("Outcome", "Correct break count and conditional location error"),
                        ]
                    ),
                    kicker="Part II",
                    title="Robustness analysis",
                    subtitle="Which design features make a break easier to detect and locate?",
                ),
                card(
                    key_value_rows(
                        [
                            ("Series", "All-India CPI, combined, general"),
                            ("Frequency", "Monthly · Jan 2013 – Dec 2024"),
                            ("Transform", "Log CPI; first difference for growth"),
                            ("Diagnostics", "ADF · KPSS · Ljung-Box · HAC maxlags 12"),
                        ]
                    ),
                    kicker="Part III",
                    title="Indian CPI application",
                    subtitle="A pre-specified test and an unknown-date search, side by side.",
                ),
            ],
            className="grid-3 glance-grid",
        ),
        callout(
            "Read the numbers, not just the pictures",
            html.P(
                [
                    "Every figure is generated from the saved CSVs in ",
                    html.Code("results/"),
                    " and ",
                    html.Code("outputs/tables/"),
                    ". The browser does not rerun the Monte Carlo experiments. Hover, zoom, "
                    "and switch views to inspect the evidence behind each claim.",
                ]
            ),
            label="How to use this dashboard",
        ),
        html.Details(
            [
                html.Summary("Scope and caveats"),
                html.Ul(
                    [
                        html.Li(
                            "The empirical test is a HAC-robust joint Wald test at a "
                            "pre-specified date, not the textbook classical Chow F-test."
                        ),
                        html.Li(
                            "DP/BIC is a Bai–Perron-style dynamic-programming segmentation, "
                            "not a complete implementation of every element of the formal "
                            "Bai–Perron framework."
                        ),
                        html.Li(
                            "S5 changes only the error variance. Its “correct” rate measures "
                            "how often the procedure avoids a false coefficient break; it does "
                            "not measure variance-break detection."
                        ),
                        html.Li(
                            "The robustness design varies one factor at a time around a single "
                            "intercept break. It does not identify interactions or cover slope "
                            "and multiple-break settings."
                        ),
                        html.Li(
                            "The CPI conclusion is specific to the chosen measure, sample, "
                            "transformation, regression specification, and minimum segment length."
                        ),
                    ]
                ),
            ],
            className="caveat-details",
        ),
    ],
    className="page overview-page",
)


@callback(Output("guess-chart", "figure"), Output("guess-result", "children"),
          Output("guess-reveal", "children"), Input("guess-cut", "value"),
          Input("guess-reveal", "n_clicks"))
def inspect_cut(cut, clicks):
    sample = scenario_frame("S2_intercept_break")
    truth = SCENARIO_META["S2_intercept_break"]["true_breaks"][0]
    figure = go.Figure(go.Scatter(x=sample["time"], y=sample["Y"], mode="lines",
                                  line={"color": EMERALD, "width": 1.4}, name="Observed Y"))
    figure.add_vline(x=cut + 0.5, line_color=EMERALD, line_width=3)
    figure.update_layout(**base_layout(height=235, margin={"l": 8, "r": 8, "t": 12, "b": 4}))
    style_axes(figure, x_title="Observation", y_title="Y")
    message = f"Your split: after {cut}. "
    if clicks % 2:
        figure.add_vline(x=truth + 0.5, line_color=CLAY, line_dash="dot")
        message += f"True split: after {truth}. Distance: {abs(cut - truth)} observations."
        return figure, message, "Hide true break"
    return figure, message + "Move the slider to test another location.", "Reveal true break"
