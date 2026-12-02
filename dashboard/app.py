"""Structural Breaks — an interactive companion to the Monte Carlo and CPI study.

Run from the repository root:

    python dashboard/app.py

Then open http://127.0.0.1:8050.
"""

from __future__ import annotations

from pathlib import Path
import sys

# Make the dashboard directory importable both as a script and as a module.
DASHBOARD_DIR = Path(__file__).resolve().parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

import dash
from dash import Dash, Input, Output, callback, dcc, html

from components import external_link

GITHUB_URL = "https://github.com/Ananyo-Sen-B2530066/econometrics-structural-breaks"

app = Dash(
    __name__,
    use_pages=True,
    pages_folder="pages",
    assets_folder="assets",
    title="Structural Breaks · Interactive Companion",
    suppress_callback_exceptions=True,
)
server = app.server

app.index_string = """<!DOCTYPE html>
<html lang="en">
<head>
    {%metas%}
    <title>{%title%}</title>
    {%favicon%}
    {%css%}
    <meta name="theme-color" content="#f5f2ea">
    <meta name="description" content="An interactive companion to a structural-break Monte Carlo study and an application to Indian CPI data.">
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Inter:wght@400;500;600&family=Newsreader:opsz,wght@6..72,400;6..72,500;6..72,600&display=swap" rel="stylesheet">
    <link rel="icon" type="image/svg+xml" href="/assets/favicon.svg">
</head>
<body>
    {%app_entry%}
    <footer>
        {%config%}
        {%scripts%}
        {%renderer%}
    </footer>
</body>
</html>"""


def brand() -> html.Div:
    return html.Div(
        [
            html.Img(src="/assets/mark.svg", className="brand-mark", alt=""),
            html.Div(
                [
                    html.Div("Structural Breaks", className="brand-name"),
                    html.Div("Interactive companion", className="brand-sub"),
                ],
                className="brand-copy",
            ),
        ],
        className="brand",
    )


def sidebar() -> html.Aside:
    return html.Aside(
        [
            brand(),
            html.Nav(id="sidebar-nav", className="sidebar-nav"),
            html.Div(
                [
                    html.Div("Study at a glance", className="sidebar-foot-label"),
                    html.P(
                        [
                            html.Strong("7,800"),
                            " Monte Carlo replications",
                            html.Br(),
                            html.Strong("144"),
                            " months of Indian CPI",
                            html.Br(),
                            html.Strong("2"),
                            " primary detectors",
                        ],
                        className="sidebar-foot-copy",
                    ),
                    external_link("Source repository", GITHUB_URL),
                ],
                className="sidebar-foot",
            ),
        ],
        className="sidebar",
    )


def site_footer() -> html.Footer:
    return html.Footer(
        [
            html.Div(
                [
                    html.Div("Structural Breaks", className="footer-title"),
                    html.P(
                        "An academic study of changepoint detection and applied "
                        "time-series analysis.",
                        className="footer-copy",
                    ),
                ]
            ),
            html.Div(
                [
                    html.Div("Ananyo Sen · Ayan Kumar Batabyal · Sagnik Chandra", className="footer-credit"),
                    html.Div(
                        "M.Sc. Data Science · 2026",
                        className="footer-credit footer-credit-muted",
                    ),
                ],
                className="footer-right",
            ),
            html.Div(
                [
                    html.Span("Built with Dash + Plotly", className="footer-tech"),
                    external_link("Repository", GITHUB_URL),
                ],
                className="footer-links",
            ),
        ],
        className="site-footer",
    )


def serve_layout() -> html.Div:
    return html.Div(
        [
            dcc.Location(id="url"),
            html.Div(
                [
                    sidebar(),
                    html.Main(
                        [dash.page_container, site_footer()],
                        className="main",
                    ),
                ],
                className="app-shell",
            ),
        ]
    )


app.layout = serve_layout


@callback(Output("sidebar-nav", "children"), Input("url", "pathname"))
def render_nav(pathname: str | None):
    pathname = pathname or "/"
    pages = sorted(
        dash.page_registry.values(),
        key=lambda page: page.get("order", 99),
    )
    links = []
    for index, page in enumerate(pages, start=1):
        page_path = page["relative_path"]
        active = pathname == page_path or (
            page_path != "/" and pathname.startswith(page_path)
        )
        links.append(
            dcc.Link(
                [
                    html.Span(f"{index:02d}", className="nav-index"),
                    html.Span(page["name"], className="nav-label"),
                ],
                href=page_path,
                className=f"nav-link{' active' if active else ''}",
            )
        )
    return links


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
