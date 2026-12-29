"""Shared list controls for the procurement workbench."""

from __future__ import annotations

from datetime import date
from typing import TypeVar

import streamlit as st

T = TypeVar("T")


def clear_filters(scope: str) -> None:
    for suffix in ("keyword", "state", "type", "dates", "risk", "supplier", "source"):
        st.session_state.pop(f"{scope}_{suffix}", None)
    st.session_state[scope + "_page"] = 1


def date_span(scope: str, label: str) -> tuple[date, ...]:
    value = st.date_input(label, value=[], format="YYYY-MM-DD", key=scope + "_dates")
    return value if isinstance(value, tuple) else ()


def in_span(day: date, span: tuple[date, ...]) -> bool:
    return not span or span[0] <= day <= span[-1]


def paginate(
    rows: list[T],
    scope: str,
    filters: object,
    *,
    focus: int | None = None,
) -> list[T]:
    """Reset pages on changed criteria and clamp them after the last record is handled."""
    key = scope + "_page"
    with st.container(horizontal=True, vertical_alignment="center", key="jc_pager_" + scope):
        size = st.selectbox(
            "每页条数",
            [5, 10, 20, 50],
            format_func=lambda n: f"每页 {n} 条",
            index=1,
            key=scope + "_size",
            label_visibility="collapsed",
            width=120,
        )
        signature = (filters, size)
        if signature != st.session_state.get(scope + "_criteria"):
            st.session_state[key] = 1
            st.session_state[scope + "_criteria"] = signature
        pages = max(1, (len(rows) + size - 1) // size)
        current = min(pages, max(1, st.session_state.get(key, 1)))
        if focus is not None:
            current = focus // size + 1
        st.session_state[key] = current
        st.caption(f"共 {len(rows)} 条　 第 {current} / {pages} 页")
        for delta, label in ((-1, "上一页"), (1, "下一页")):
            st.button(
                label,
                key=f"{scope}_move_{delta}",
                disabled=not 1 <= current + delta <= pages,
                on_click=st.session_state.update,
                args=({key: current + delta},),
            )
    return rows[(current - 1) * size : current * size]
