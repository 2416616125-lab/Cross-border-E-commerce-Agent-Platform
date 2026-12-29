"""Shared list controls for the procurement workbench."""

from __future__ import annotations

from datetime import date
from typing import TypeVar

import streamlit as st

from jun_commerce.interfaces.web import presentation

T = TypeVar("T")


def clear_filters(scope: str) -> None:
    for suffix in ("keyword", "state", "type", "dates", "risk", "supplier", "source", "versions"):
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
    criteria = scope + "_criteria"
    if st.session_state.get(criteria) != filters:
        st.session_state[scope + "_page"] = 1
        st.session_state[criteria] = filters
    if focus is not None:
        size = st.session_state.get(scope + "_size", 10)
        st.session_state[scope + "_page"] = focus // size + 1
    visible, _, _ = presentation.paginate(rows, key=scope, sizes=(5, 10, 20, 50))
    return visible
