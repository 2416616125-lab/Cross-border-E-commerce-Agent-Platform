"""Business results use labelled text and tables, never a raw response dump."""

from collections.abc import Mapping, Sequence
from decimal import Decimal, DecimalException, localcontext
from typing import Any

import streamlit as st

from jun_commerce.interfaces.web.labels import FIELDS, option

_ENUMS = {
    "case_id",
    "status",
    "state",
    "account_type",
    "action_type",
    "decision",
    "outcome",
    "risk_level",
    "stop_reason",
    "handoff_reason",
    "missing_or_blocked_reason",
    "item_name",
    "dimension",
    "factor",
    "autonomy_level",
    "adjustment_type",
    "granted_features",
    "approver_roles",
    "business_model",
}


def display(name: str, value: object) -> str:
    if name == "source" and value == "orders":
        return option(value)
    if value is None:
        return "未提供"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, list):
        return "、".join(display(name, part) for part in value) or "无"
    if isinstance(value, Mapping):
        if "cents" in value and "currency" in value:
            cents = value["cents"]
            if isinstance(cents, bool) or not isinstance(cents, (int, Decimal, str)):
                return "未提供"
            try:
                raw = Decimal(str(cents))
                if not raw.is_finite():
                    return "未提供"
                with localcontext() as context:
                    context.prec = max(context.prec, len(raw.as_tuple().digits))
                    amount = raw.scaleb(-2)
                return f"{value['currency']} {amount:,.2f}"
            except DecimalException:
                return "未提供"
        return "，".join(f"{FIELDS[k]} {display(k, v)}" for k, v in value.items() if k in FIELDS)
    return option(value) if name in _ENUMS and isinstance(value, str) else str(value)


def table(
    rows: Sequence[Mapping[str, Any]],
    *,
    empty: str = "暂无记录。",
    columns: list[str] | None = None,
) -> None:
    formatted = [{FIELDS[k]: display(k, v) for k, v in row.items() if k in FIELDS} for row in rows]
    if any(formatted):
        st.dataframe(formatted, hide_index=True, width="stretch", column_order=columns)
    else:
        st.caption(empty)


def show_result(label: str, result: object) -> None:
    st.subheader(label, anchor=False)
    if isinstance(result, list):
        if not result:
            st.info("当前条件下没有匹配记录。")
            return
        table([{k: v for k, v in row.items() if k != "deduction_scope"} for row in result])
        for row in result:
            if scope := row.get("deduction_scope"):
                st.caption(f"{display('factor', row.get('factor'))} · 扣费范围表")
                table(scope)
        return
    if not isinstance(result, Mapping):
        st.info("当前条件下没有匹配记录。")
        return
    pairs = []
    details = {}
    for key, value in result.items():
        if key not in FIELDS or value == "" or value == []:
            continue
        if isinstance(value, list) and all(isinstance(row, Mapping) for row in value):
            details[key] = value
        elif isinstance(value, Mapping) and key in (
            "by_outcome",
            "by_risk_level",
            "by_policy_version",
        ):
            pairs.append((FIELDS[key], "，".join(f"{option(k)} {v}" for k, v in value.items())))
        elif value is not None or key in ("total_contribution_profit", "contribution_rate_display"):
            pairs.append((FIELDS[key], display(key, value)))
    if pairs:
        st.dataframe([{"项目": k, "结果": v} for k, v in pairs], hide_index=True, width="stretch")
    for key, rows in details.items():
        st.caption(FIELDS[key])
        table(rows)
    if not pairs and not details:
        st.info("当前没有可展示的业务明细。")
