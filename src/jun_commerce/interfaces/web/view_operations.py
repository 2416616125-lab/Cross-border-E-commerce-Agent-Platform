"""Shared store, range, handoffs and money presentation for operating reports."""

from datetime import date, timedelta
from decimal import Decimal
from hashlib import sha256
from html import escape
from typing import Any

import httpx
import streamlit as st

from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.presentation import go, grid

Row = dict[str, Any]


def token(*values: object) -> str:
    return sha256(repr(values).encode()).hexdigest()[:16]


def amount(value: int | None, *, change: bool = False) -> str:
    if value is None:
        return "—"
    result = format(Decimal(value) / 100, "+,.2f" if change else ",.2f")
    return result.removesuffix(".00")


def delta(value: int | None) -> str:
    return amount(value, change=True)


def tone(value: int | None, *, change: bool = False) -> str:
    style = "loss" if value and value < 0 else "gain" if value and value > 0 else "neutral"
    return f'<b class="op-{style}">{amount(value, change=change)}</b>'


def jump(module: str, task: str, fields: Row) -> None:
    st.session_state["op_jump"] = (task, fields)
    go(module, task)


def handoff(task: str) -> Row:
    target, fields = st.session_state.pop("op_jump", (None, {}))
    return dict(fields) if target == task else {}


def catalog(client: WorkbenchApiClient) -> Row | None:
    try:
        result = client.operations("catalog")
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code != 503:
            raise
        st.error("经营数据未能载入，请联系管理员核对导入文件。")
        return None
    if not result["stores"]:
        st.info("当前账号没有可查看的店铺，请联系管理员核对授权范围。")
        return None
    return result


def choose_store(data: Row, key: str, link: Row) -> Row:
    stores = {shop["store_id"]: shop for shop in data["stores"]}
    widget = key + "_store"
    if link.get("store_id") in stores:
        st.session_state[widget] = link["store_id"]
    if st.session_state.get(widget) not in stores:
        st.session_state.pop(widget, None)
    store = st.selectbox(
        "店铺", list(stores), key=widget, format_func=lambda sid: stores[sid]["name"]
    )
    return dict(stores[store])


def scope_note(data: Row, shop: Row, *, dated: bool = True) -> None:
    sample = data["sample"]
    label = "演示数据" if sample else "本地导入"
    details = f"{shop['currency']}　·　口径 {shop['version']}　·　数据截至 {shop['as_of']}"
    old = not sample and date.fromisoformat(shop["as_of"]) < date.today() - timedelta(days=1)
    if dated:
        details += f"　·　可查 {shop['coverage_from']} 至 {shop['coverage_to']}"
    st.html(
        '<div class="op-source"><b class="'
        + ("sample" if sample or old else "source")
        + '">'
        + label
        + "</b><span>"
        + escape(details)
        + "</span></div>"
    )
    if old:
        st.warning("导入快照早于昨日，未包含后续更新。")


def period(shop: Row, key: str, link: Row) -> Row | None:
    widget = key + "_range_" + token(shop["store_id"])
    start, end = date.fromisoformat(shop["start"]), date.fromisoformat(shop["end"])
    if link.get("start") and link.get("end"):
        start, end = date.fromisoformat(link["start"]), date.fromisoformat(link["end"])
    if link:
        st.session_state.pop(widget, None)
    dates = st.date_input(
        "业务期间",
        (start, end),
        key=widget,
        format="YYYY-MM-DD",
        min_value=date.fromisoformat(shop["coverage_from"]),
        max_value=date.fromisoformat(shop["coverage_to"]),
    )
    if len(dates) != 2:
        st.caption("请选择结束日期。")
        return None
    if (dates[1] - dates[0]).days >= 366:
        st.warning("单次可查 366 天，请缩短业务期间。")
        return None
    return {
        "store_id": shop["store_id"],
        "start": dates[0].isoformat(),
        "end": dates[1].isoformat(),
    }


def comparison(query: Row) -> str:
    start, end = date.fromisoformat(query["start"]), date.fromisoformat(query["end"])
    return f"上期 {start - (end - start) - timedelta(days=1)} 至 {start - timedelta(days=1)}"


def notice(key: str) -> None:
    # Reserve the same position on the next rerun so an open editor keeps its identity.
    slot = st.empty()
    message = st.session_state.pop(key + "_notice", None)
    if message:
        slot.success(message)


def saved(key: str, message: str) -> None:
    st.session_state[key + "_notice"] = message
    st.rerun()


def submit_action(
    client: WorkbenchApiClient,
    endpoint: str,
    fields: Row,
    *,
    problem: str = "请检查必填项、凭证、日期和金额。",
) -> Row | None:
    try:
        return client.operations(endpoint, **fields)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 409:
            if exc.response.json().get("detail") == "EvidenceChangedError":
                st.warning("送审依据已变化或资料不全，请核对最新投放数据和库存。")
            else:
                st.warning("记录已更新，请重新打开后核对最新状态。")
        elif exc.response.status_code == 422:
            st.warning(problem)
        else:
            raise
        return None


def filtered_catalog(data: Row, field: str) -> Row | None:
    stores = [shop for shop in data["stores"] if shop.get(field)]
    if not stores:
        st.info("当前授权范围内还没有对应数据。")
        return None
    return data | {"stores": stores}


def allocations(lines: list[Row]) -> None:
    labels = {"ad_fee": "广告费", "platform_fee": "平台费", "fulfillment_fee": "履约费"}
    rows = [
        (
            line["order_no"],
            line["sku"],
            entry["reference"],
            labels[entry["field"]],
            amount(entry["total"]),
            entry["basis"],
            f"{entry['weight']} / {entry['total_weight']}",
            amount(entry["amount"]),
        )
        for line in lines
        for entry in line.get("allocations", [])
    ]
    if rows:
        st.caption("共用费用按原始权重分摊到分，已计入订单扣费。筛选后分摊金额保持不变。")
        st.html(grid(["订单", "SKU", "凭证", "项目", "原始金额", "依据", "权重", "本行分摊"], rows))


def sales_changes(products: list[Row]) -> None:
    rows = [
        (
            r["name"],
            f"{r['previous']['units']} → {r['units']}",
            *(delta(change[key]) for key in ("units", "price", "discount", "refund")),
            delta(r["net"] - r["previous"]["net"]),
        )
        for r in products
        if (change := r["sales_change"])
    ]
    if rows:
        st.caption(
            "同款净销售变化。销量按上期平均标价折算，单价按本期销量折算。以下各项已计入净销售。"
        )
        st.html(
            grid(
                ["商品", "销量（件）", "销量影响", "单价影响", "折扣影响", "退款影响", "净变化"],
                rows,
            )
        )
