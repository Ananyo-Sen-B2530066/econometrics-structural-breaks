"""Reusable UI building blocks."""

from __future__ import annotations

from typing import Iterable, Sequence

from dash import html


def _list(children) -> list:
    if children is None:
        return []
    if isinstance(children, (list, tuple)):
        return list(children)
    return [children]


def eyebrow(text: str) -> html.Div:
    return html.Div(text, className="eyebrow")


def page_header(
    kicker: str,
    title: str,
    lede: str,
    meta: Sequence[html.Component] | None = None,
) -> html.Header:
    return html.Header(
        [
            eyebrow(kicker),
            html.H1(title, className="page-title"),
            html.P(lede, className="page-lede"),
            html.Div(meta, className="page-meta") if meta else None,
        ],
        className="page-head",
    )


def kpi(
    value: str,
    label: str,
    note: str | None = None,
    *,
    tone: str = "emerald",
    className: str = "",
) -> html.Div:
    return html.Div(
        [
            html.Div(value, className="kpi-value"),
            html.Div(label, className="kpi-label"),
            html.Div(note, className="kpi-note") if note else None,
        ],
        className=f"kpi kpi-{tone} {className}".strip(),
    )


def card(
    children,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    kicker: str | None = None,
    action: html.Component | None = None,
    className: str = "",
    id: str | None = None,
) -> html.Section:
    head = None
    if title or subtitle or kicker or action:
        head = html.Div(
            [
                html.Div(
                    [
                        html.Div(kicker, className="card-kicker") if kicker else None,
                        html.H2(title, className="card-title") if title else None,
                        html.P(subtitle, className="card-sub") if subtitle else None,
                    ],
                    className="card-head-copy",
                ),
                html.Div(action, className="card-head-action") if action else None,
            ],
            className="card-head",
        )
    props = {
        "children": [head, *_list(children)],
        "className": f"card {className}".strip(),
    }
    if id:
        props["id"] = id
    return html.Section(**props)


def section_heading(
    number: str,
    title: str,
    description: str | None = None,
    *,
    action: html.Component | None = None,
) -> html.Div:
    return html.Div(
        [
            html.Div(
                [
                    html.Span(number, className="section-number"),
                    html.H2(title, className="section-title"),
                ],
                className="section-title-row",
            ),
            html.P(description, className="section-description") if description else None,
            html.Div(action, className="section-action") if action else None,
        ],
        className="section-heading",
    )


def chip(text: str, tone: str = "neutral") -> html.Span:
    return html.Span(text, className=f"chip chip-{tone}")


def callout(
    title: str,
    body,
    *,
    tone: str = "emerald",
    label: str | None = None,
) -> html.Div:
    return html.Div(
        [
            html.Div(
                [
                    html.Span(label, className="callout-label") if label else None,
                    html.Div(title, className="callout-title"),
                ],
                className="callout-head",
            ),
            html.Div(body, className="callout-body"),
        ],
        className=f"callout callout-{tone}",
    )


def data_table(
    headers: Sequence[str],
    rows: Iterable[Sequence],
    *,
    className: str = "",
    numeric_cols: set[int] | None = None,
    row_classes: Sequence[str] | None = None,
    caption: str | None = None,
) -> html.Div:
    numeric_cols = numeric_cols or set()
    rows = list(rows)
    row_classes = list(row_classes) if row_classes else ["" for _ in rows]
    body_rows = []
    for index, row in enumerate(rows):
        cells = []
        for column, value in enumerate(row):
            cells.append(
                html.Td(
                    value,
                    className="num" if column in numeric_cols else None,
                )
            )
        body_rows.append(
            html.Tr(cells, className=row_classes[index] if index < len(row_classes) else "")
        )
    table = html.Table(
        [
            html.Thead(
                html.Tr(
                    [
                        html.Th(
                            header,
                            className="num" if column in numeric_cols else None,
                        )
                        for column, header in enumerate(headers)
                    ]
                )
            ),
            html.Tbody(body_rows),
        ],
        className=f"data-table {className}".strip(),
    )
    content = [html.Div(table, className="table-wrap")]
    if caption:
        content.append(html.P(caption, className="table-caption"))
    return html.Div(content, className="table-block")


def source_note(text: str) -> html.P:
    return html.P(text, className="source-note")


def external_link(text: str, href: str) -> html.A:
    return html.A(
        [text, html.Span("↗", className="link-arrow")],
        href=href,
        target="_blank",
        rel="noreferrer",
        className="text-link",
    )


def inline_note(text: str, *, tone: str = "neutral") -> html.Div:
    return html.Div(text, className=f"inline-note inline-note-{tone}")


def key_value_rows(rows: Sequence[tuple[str, html.Component | str]]) -> html.Div:
    return html.Div(
        [
            html.Div(
                [
                    html.Div(label, className="kv-label"),
                    html.Div(value, className="kv-value"),
                ],
                className="kv-row",
            )
            for label, value in rows
        ],
        className="kv-list",
    )
