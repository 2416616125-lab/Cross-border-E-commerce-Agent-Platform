"""Order contribution, deduction evidence and fee verification."""

import re
from decimal import Decimal
from html import escape
from typing import Any

import httpx
import streamlit as st

from jun_commerce.interfaces.api import schemas as s
from jun_commerce.interfaces.web.api_client import Bridge, WorkbenchApiClient
from jun_commerce.interfaces.web.charts import (
    build_profit_bridge_waterfall,
)
from jun_commerce.interfaces.web.labels import option
from jun_commerce.interfaces.web.operations import request_form
from jun_commerce.interfaces.web.presentation import (
    ADS,
    PROFIT,
    active_section,
    copy_field,
    download,
    grid,
    numbers,
    panel,
    remember,
)
from jun_commerce.interfaces.web.results import display, table
from jun_commerce.interfaces.web.view_operations import (
    Row,
    allocations,
    amount,
    catalog,
    choose_store,
    comparison,
    delta,
    filtered_catalog,
    handoff,
    jump,
    period,
    sales_changes,
    scope_note,
    token,
    tone,
)

_CALIBERS = {
    "order_gmv": "订单额",
    "net_receipt": "净实收",
    "contribution_profit": "贡献利润",
    "settlement": "结算",
}
_SOURCE_NAMES = {
    "gross_sales": "标价",
    "cash_received": "收款",
    "settlement_amount": "平台结算额",
    "cogs_cny": "人民币采购成本",
    "historical": "历史汇率",
}


def _calibers(bridge: Bridge) -> None:
    with st.expander("四类口径与扣费范围对照", icon=":material/compare_arrows:"):
        rows = []
        for item in bridge["calibers"]:
            scope: Any = item["deduction_scope"]
            deductions = scope["items"]
            sources = item.get("evidence_sources")
            groups = [
                "、".join(option(d["item_name"]) for d in deductions if d["status"] == status)
                or "—"
                for status in ("included", "excluded", "unknown")
            ]
            rows.append(
                (
                    _CALIBERS[str(item["caliber"])],
                    item["amount"],
                    *groups,
                    "、".join(_SOURCE_NAMES.get(v, option(v)) for v in sources)
                    if isinstance(sources, list)
                    else "未提供",
                )
            )
        headers = ["口径", bridge["currency"], "已计入", "未计入", "未知", "证据来源"]
        st.html(grid(headers, rows))
        st.caption(
            "结算扣费范围未知时需补查平台账单。净实收按收款扣除退款，净销售按标价扣除折扣和退款。"
        )


def _manual_bridge(client: WorkbenchApiClient) -> Bridge | None:
    st.caption(
        "金额最多两位小数，无折扣或退款请填 0。商品成本只填一种币种。"
        "人民币成本须提供历史汇率、日期与来源。录入内容仅供本次试算，不写入订单。"
    )
    sample = {
        "store_id": "US",
        "order_no": "预览-1",
        "sku_key": "SKU-1",
        "business_date": "2026-01-05",
        "as_of": "2026-01-31",
        "gross_sales": "1000",
        "discount": "50",
        "refund": "100",
        "platform_fee": "120",
        "fulfillment_fee": "80",
        "ad_fee": "150",
        "cogs_cny": "1400",
        "fx_rate": "7",
        "fx_date": "2026-01-05",
        "fx_source": "离线示例",
    }
    body = request_form("按明细试算", s.ProfitDetailRequest, sample if client.offline else {})
    if not body:
        return None
    result = client.profit_preview(**body)
    remember("已按录入明细试算利润")
    return result


def _show_order(bridge: Bridge, *, manual: bool = False) -> None:
    suffix = "_preview" if manual else ""
    with panel("order" + suffix):
        with st.container(horizontal=True, vertical_alignment="center"):
            copy_field("订单号", bridge["order_no"])
            st.text(f"SKU {bridge.get('sku_key', '未提供')}")
        st.caption(
            f"币种 {bridge['currency']}　 /　 "
            f"口径版本 {bridge['caliber_version']}　 /　 "
            f"业务日 {bridge['business_date']}　 /　 截至 {bridge['as_of']}"
        )
        profit = bridge["contribution_profit"]
        costs = Decimal(bridge["net_sales"]) - Decimal(profit) if profit is not None else None
        with st.container(key="bridge_kpis" + suffix, horizontal=True):
            st.html(
                numbers(
                    [
                        ("净销售", bridge["net_sales"]),
                        ("成本与扣费", f"{costs:,.2f}" if costs is not None else None),
                        ("贡献利润", profit if profit is not None else "N/A"),
                        ("贡献率", bridge["contribution_rate_display"] or "N/A"),
                    ],
                    accent=2,
                )
            )
        if fx := bridge.get("fx_metadata"):
            source = fx["fx_source"]
            if source == "historical":
                source = "订单历史汇率（historical）"
            currency = bridge["currency"]
            cost = bridge.get("cogs_converted") or bridge.get("cogs_usd")
            if isinstance(cost, dict):
                cost = f"{Decimal(cost['cents']) / 100:.2f}"
            base, quote = fx.get("base_currency"), fx.get("quote_currency")
            pair = f"{base}/{quote}" if base and quote else str(fx.get("direction") or "")
            direction = fx.get("direction") or pair
            operator = {f"CNY/{currency}": "×", f"{currency}/CNY": "÷"}.get(pair)
            if operator and cost is not None:
                st.text(
                    f"商品成本 {bridge['cogs_cny']} CNY {operator} {fx['rate']} = {cost} {currency}"
                    f"　 /　 {direction}　 /　 {fx['fx_date']}　 /　 来源 {source}"
                )
    if bridge["stop_reason"] == "missing_fx":
        st.warning("缺少历史汇率。请补齐订单汇率、日期和来源，再核定商品成本与利润。")
    elif bridge["note"]:
        note = bridge["note"]
        for item in bridge["deduction_scope"]["items"]:
            name = str(item["item_name"])
            note = note.replace(name, option(name))
        st.warning(note)

    items = bridge["deduction_scope"]["items"]
    left, right = st.columns([1.85, 1])
    with (
        left,
        panel(
            "waterfall" + suffix,
            "订单利润桥",
            bridge["currency"] + "　·　蓝色为净销售和利润，橙色为扣费",
        ),
    ):
        if bridge.get("gross_sales"):
            amounts = {row["item_name"]: row["amount"] for row in items}
            st.text(
                f"标价 {bridge['gross_sales']} − 折扣 {amounts['discount']} − 退款 "
                f"{amounts['refund']} = 净销售 {bridge['net_sales']}"
            )
        st.plotly_chart(
            build_profit_bridge_waterfall(bridge),
            key="order_chart" + suffix,
            theme=None,
            config={"displayModeBar": False},
        )
    with right, panel("deductions" + suffix, "扣费范围表", "金额（" + bridge["currency"] + "）"):
        table(items, columns=["费用项目", "金额", "状态"])
        with st.container(horizontal=True, vertical_alignment="center"):
            with st.popover("口径说明", icon=":material/help:"):
                st.text("净销售已扣除折扣及退款，利润桥不会重复扣减。")
                for item in bridge["calibers"]:
                    st.text(item["definition"])
                    if item.get("note"):
                        st.caption(item["note"])
            headers = [
                "订单号",
                "业务日",
                "观察日",
                "口径版本",
                "汇率方向",
                "汇率日期",
                "汇率来源",
                "费用项目",
                "金额",
                "币种",
                "状态",
                "来源",
                "备注",
            ]
            rows = [
                (
                    bridge["order_no"],
                    bridge["business_date"],
                    bridge["as_of"],
                    bridge["caliber_version"],
                    direction if fx else None,
                    fx.get("fx_date") if fx else None,
                    fx.get("fx_source") if fx else None,
                    option(str(row["item_name"])),
                    row["amount"],
                    row["currency"],
                    option(str(row["status"])),
                    display("source", row["source"]),
                    row["note"],
                )
                for row in items
            ]
            download("导出试算" if manual else "导出明细", "订单扣费明细.csv", headers, rows)
    _calibers(bridge)
    if manual:
        st.caption("依据为手工录入明细，尚未与原始账单核对。")
        return
    if bridge["contribution_rate_display"]:
        st.caption("贡献率可按所列销售和扣费明细复算，结算口径须另查平台账单。")


def _refund_check(client: WorkbenchApiClient, shop: Row, line: Row) -> None:
    evidence = line["refund_evidence"] or {}
    types = {"refund_only": "仅退款不退货", "damaged": "残次", "return_to_sellable": "退回可售"}
    labels = {
        "inspection_record_id": "检验记录编号",
        "inventory_disposal_record_id": "库存处置记录编号",
        "cost_reversal_evidence": "成本回转依据",
    }
    with panel("refund_check", "退款成本核验", line["order_no"] + "　·　" + line["sku"]):
        st.text("退货单　" + evidence.get("return_id", "待补充"))
        bridge = line["bridge"]
        if not (bridge.get("cogs_converted") or bridge.get("cogs_usd")):
            st.warning("需先核定原始商品成本。")
            return
        with st.form(
            "refund-" + token(shop["store_id"], line["id"], evidence),
            border=False,
            enter_to_submit=False,
        ):
            cols = st.columns(4)
            kind = cols[0].selectbox(
                "退款处置",
                list(types),
                format_func=types.__getitem__,
                index=list(types).index(evidence.get("refund_type", "refund_only")),
            )
            refs = {
                key: col.text_input(label, evidence.get(key) or "").strip()
                for (key, label), col in zip(labels.items(), cols[1:], strict=True)
            }
            submit = st.form_submit_button("核验成本回转依据")
        if submit:
            result = client.operations(
                "refund",
                store_id=shop["store_id"],
                line=line["id"],
                refund_type=kind,
                **{k: v for k, v in refs.items() if v},
            )
            st.text(result["basis"])
            if result["missing_evidence"]:
                st.warning("待补充" + "、".join(labels[k] for k in result["missing_evidence"]))
            remember("已核验退款成本依据", attention=bool(result["missing_evidence"]))
        st.caption("仅核验证据。成本回转仍须财务确认。")


def _trial(client: WorkbenchApiClient, query: Row, currency: str) -> None:
    labels = {"ad_fee": "广告费", "refund": "退款", "cogs": "商品成本"}
    with st.expander("按所选商品试算", icon=":material/calculate:"):
        with st.form("trial-" + token(query), border=False):
            a, b, c = st.columns([2, 2, 1], vertical_alignment="bottom")
            factor = a.selectbox("变动项目", list(labels), format_func=labels.__getitem__)
            change = b.number_input(f"变动金额（{currency}，可填负数）", value=50.0, step=1.0)
            submit = c.form_submit_button("试算", width="stretch")
        if submit:
            try:
                result = client.operations("trial", **query, factor=factor, delta=f"{change:.2f}")
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code != 422:
                    raise
                st.warning("试算后费用不能为负，请核对变动金额。")
                return
            st.html(
                numbers(
                    [
                        ("原贡献利润", result["baseline_profit"]),
                        ("试算贡献利润", result["adjusted_profit"]),
                        ("变动", result["profit_delta"]),
                        ("试算贡献率", result["adjusted_rate_display"]),
                    ],
                    accent=1,
                )
            )
            st.text(result["owner_action"])
        st.caption("试算仅改变一项，不改原账。退款不会自动冲回成本。")


def _toggle_sku(sku: str) -> None:
    omitted = st.session_state.setdefault("profit_omitted", set())
    if st.session_state["inc_" + sku]:
        omitted.discard(sku)
    else:
        omitted.add(sku)


def _open_product(sku: str | None) -> None:
    st.session_state["profit_focus"] = sku


def _product_table(rows: list[Row], omitted: set[str], sort: str) -> None:
    field = {"亏损优先": "profit", "降幅优先": "delta", "净销售优先": "net"}[sort]
    ordered = sorted(
        rows, key=lambda r: (r[field] is None, (r[field] or 0) * (-1 if field == "net" else 1))
    )
    if len(rows) > 10:
        page = st.number_input("商品页码", min_value=1, max_value=(len(rows) + 9) // 10, step=1)
        ordered = ordered[(page - 1) * 10 : page * 10]
    with st.container(key="op_products"):
        st.html(
            '<div class="op-product-head"><span>商品 / SKU</span><span>净销售</span>'
            "<span>广告费</span><span>贡献利润</span><span>贡献率</span><span>较上期</span></div>"
        )
        for item in ordered:
            sku = item["sku"]
            checked = sku not in omitted
            with st.container(
                horizontal=True, vertical_alignment="center", key="op_row_" + token(sku)
            ):
                st.checkbox(
                    "计入 " + sku,
                    checked,
                    key="inc_" + sku,
                    label_visibility="collapsed",
                    on_change=_toggle_sku,
                    args=(sku,),
                    width=24,
                )
                fields = (
                    amount(item["net"]),
                    amount(item["ad"]),
                    tone(item["profit"]),
                    item["rate"] or "—",
                    tone(item["delta"], change=True),
                )
                name = escape(item["name"])
                subtitle = f"<small>{escape(sku)}</small>" if item["name"] != sku else ""
                values = "".join(f"<span>{v}</span>" for v in fields)
                st.html(f'<div class="op-product"><span>{name}{subtitle}</span>{values}</div>')
                st.button(
                    "查订单",
                    key="view_" + sku,
                    type="tertiary",
                    on_click=_open_product,
                    args=(sku,),
                )
    headers = [
        "商品",
        "SKU",
        "订单数",
        "销量",
        "净销售",
        "退款",
        "商品成本",
        "平台费",
        "履约费",
        "广告费",
        "贡献利润",
        "贡献率",
        "利润较上期",
    ]
    full = [
        [
            r["name"],
            r["sku"],
            r["orders"],
            r["units"],
            *[
                amount(r[k])
                for k in ("net", "refund", "cost", "platform", "fulfillment", "ad", "profit")
            ],
            r["rate"],
            delta(r["delta"]),
        ]
        for r in rows
        if r["sku"] not in omitted
    ]
    if full:
        with st.expander("销量与各项费用明细"):
            st.html(grid(headers, full))
            download("导出所选商品", "商品利润.csv", headers, full)


def _product_bridge(report: Row, query: Row, can_link: bool, currency: str) -> None:
    t, prev = report["total"], report["previous"]
    with panel("profit_bridge", "利润桥", f"{len(report['products'])} 款合计　·　{currency}"):
        st.text(
            f"标价 {amount(t['gross'])} − 折扣 {amount(t['discount'])} − 退款 "
            f"{amount(t['refund'])} = 净销售 {amount(t['net'])}"
        )
        if t["missing"]:
            st.warning(
                "待补订单 "
                + "、".join(t["missing"])
                + "。已核定净销售 "
                + amount(t["covered_net"])
                + " / "
                + amount(t["net"])
                + "，暂不合计利润。"
            )
            return
        fees = t["platform"] + t["fulfillment"]
        st.html(
            numbers(
                [
                    ("净销售", amount(t["net"])),
                    ("商品成本", amount(-t["cost"])),
                    ("平台与履约", amount(-fees)),
                    ("广告费", amount(-t["ad"])),
                    ("贡献利润", amount(t["profit"])),
                ],
                accent=4,
            )
        )
        if t["net"] <= 0:
            st.caption("净销售非正，保留盈亏金额，贡献率不适用。")
        if t["settled"] is None:
            st.caption("按订单成本与扣费估算，平台结算明细尚未齐全。")
        left, right = st.columns([4, 1], vertical_alignment="center")
        facts_text = ""
        if prev and t["delta"] is not None:
            changes = {
                "净销售": t["net"] - prev["net"],
                "商品成本": prev["cost"] - t["cost"],
                "平台与履约": prev["platform"] + prev["fulfillment"] - fees,
                "广告费": prev["ad"] - t["ad"],
            }
            facts_text = "　".join(
                f"{k} {delta(v)}"
                for k, v in sorted(changes.items(), key=lambda item: -abs(item[1]))
            )
            left.text("对利润的影响　" + facts_text)
        else:
            left.text(
                "本期最大扣减项　"
                + max(
                    [("商品成本", t["cost"]), ("平台与履约", fees), ("广告费", t["ad"])],
                    key=lambda item: item[1],
                )[0]
            )
        if can_link:
            focus = min(report["products"], key=lambda r: (r["delta"] is None, r["delta"] or 0))
            link = {k: query[k] for k in ("store_id", "start", "end")} | {"sku": focus["sku"]}
            right.button(
                "查看投放",
                icon=":material/trending_up:",
                type="tertiary",
                on_click=jump,
                args=(ADS, "投放分析", link),
                help=focus["name"] + " · " + focus["sku"],
            )
        with st.expander("查看归因依据"):
            st.text("可复算事实")
            allocations(report["lines"])
            st.html(
                grid(
                    ["商品", "净销售", "广告费", "贡献利润", "利润较上期"],
                    [
                        (
                            r["name"],
                            amount(r["net"]),
                            amount(r["ad"]),
                            amount(r["profit"]),
                            delta(r["delta"]),
                        )
                        for r in report["products"]
                    ],
                )
            )
            sales_changes(report["products"])
            if report["prior_only"]:
                st.text("仅上期有销售　" + "、".join(r["sku"] for r in report["prior_only"]))
            st.text("待验证假设")
            st.caption("检查商品单价、销量、退款处置和投放变化。金额差异本身不能证明原因。")


def _details(client: WorkbenchApiClient, shop: Row, report: Row, search: bool) -> None:
    options = {p["sku"]: p["name"] for p in report["products"]}
    focus = st.session_state.get("profit_focus")
    if focus not in options and (search or len(options) == 1 or report["total"]["missing"]):
        focus = next((p["sku"] for p in report["products"] if p["missing"]), next(iter(options)))
    if focus not in options:
        return
    lines = {line["id"]: line for line in report["lines"] if line["sku"] == focus}
    with panel("op_orders", options[focus] + " · 订单明细", f"{len(lines)} 行"):
        st.html(
            grid(
                ["订单", "业务日", "件数", "净销售", "贡献利润", "贡献率", "来源"],
                [
                    (
                        r["order_no"],
                        r["bridge"]["business_date"],
                        r["quantity"],
                        r["bridge"]["net_sales"],
                        r["bridge"]["contribution_profit"],
                        r["bridge"]["contribution_rate_display"],
                        r["source"],
                    )
                    for r in lines.values()
                ],
            )
        )
        chosen = st.selectbox(
            "核对订单行",
            list(lines),
            key="line_" + token(list(lines)),
            format_func=lambda k: lines[k]["order_no"] + " · " + k,
        )
        line = lines[chosen]
        allocations([line])
        origin = st.session_state.get("profit_back")
        for bill in report["statement_links"].get(line["order_no"], []):
            target = dict(
                store_id=shop["store_id"], month=bill["month"], find=line["order_no"], status="all"
            )
            back = origin and origin["month"] == bill["month"] and origin["batch"] == bill["batch"]
            with st.container(horizontal=True, vertical_alignment="center"):
                st.text("关联账单　" + bill["batch"])
                st.button(
                    "返回结算差异" if back else "核对结算账单",
                    key="goto_bill_" + token(bill),
                    on_click=jump,
                    args=(PROFIT, "结算对账", origin if back else target),
                )
    bridge = line["bridge"]
    _show_order(bridge)
    if any(
        d["item_name"] == "refund" and Decimal(d["amount"] or "0") > 0
        for d in bridge["deduction_scope"]["items"]
    ):
        _refund_check(client, shop, line)


def _selected_results(
    client: WorkbenchApiClient, report: Row, query: Row, can_link: bool, currency: str
) -> None:
    selected = query | {"skus": [p["sku"] for p in report["products"]]}
    if query["orders"]:
        selected["orders"] = sorted({r["order_no"] for r in report["lines"]})
    _product_bridge(report, selected, can_link, currency)
    if not report["total"]["missing"]:
        _trial(client, selected, currency)


def _portfolio(client: WorkbenchApiClient) -> None:
    source = catalog(client)
    data = filtered_catalog(source, "has_orders") if source else None
    if not data:
        return
    link = handoff("利润核算")
    with panel("portfolio_filters"):
        cols = st.columns([1.2, 1.55, 1.4, 1.2], vertical_alignment="bottom")
        with cols[0]:
            shop = choose_store(data, "profit", link)
        with cols[1]:
            query = period(shop, "profit", link)
        if link:
            st.session_state["profit_orders"] = link.get("order", "")
            st.session_state["profit_filter"] = link.get("filter", "all")
            st.session_state["profit_skus"] = [link["sku"]] if link.get("sku") else []
        raw = cols[2].text_input("订单号", placeholder="可输入多个订单号", key="profit_orders")
        filters = {"all": "全部商品", "loss": "仅亏损", "missing": "缺成本或费用"}
        condition = cols[3].selectbox(
            "核算状态", list(filters), key="profit_filter", format_func=filters.__getitem__
        )
        products = shop["products"]
        if set(st.session_state.get("profit_skus", [])) - products.keys():
            st.session_state.pop("profit_skus", None)
        left, right = st.columns([3, 1])
        skus = left.multiselect(
            "商品",
            list(products),
            format_func=lambda k: f"{products[k]} · {k}" if products[k] != k else k,
            key="profit_skus",
            placeholder="全店商品，可多选 SKU",
            label_visibility="collapsed",
        )
        sort = right.selectbox(
            "排序", ["亏损优先", "降幅优先", "净销售优先"], label_visibility="collapsed"
        )
        scope_note(data, shop)
    if not query:
        return
    orders = list(dict.fromkeys(x for x in re.split(r"[,，、\s]+", raw.strip()) if x))
    query.update(skus=skus, orders=orders, selection=condition)
    if link or query != st.session_state.get("profit_query"):
        st.session_state["profit_back"] = link.get("return_bill")
        st.session_state["profit_omitted"] = set()
        st.session_state["profit_query"] = query.copy()
        st.session_state.pop("profit_focus", None)
        for widget in list(st.session_state):
            if isinstance(widget, str) and widget.startswith("inc_"):
                st.session_state.pop(widget)
    omitted = st.session_state["profit_omitted"]
    picks = [sku for sku in products if sku not in omitted] if omitted else None
    can_link = data["advertising"] and shop["has_ads"]
    focus = st.session_state.get("profit_focus")
    report = client.operations("profit", **query, picked=[focus] if focus else picks)
    if focus:
        st.button(
            "返回商品列表",
            icon=":material/arrow_back:",
            on_click=_open_product,
            args=(None,),
        )
        if not report["products"]:
            st.info("所选商品已不在当前数据范围内。")
            return
        _details(client, shop, report, True)
        _selected_results(client, report, query, can_link, shop["currency"])
        return
    if report["unmatched_orders"]:
        st.warning(
            "未匹配订单　"
            + "、".join(report["unmatched_orders"])
            + "。请核对店铺、日期、商品和订单号。"
        )
    rows = report.get("available", report["products"])
    total = report["total"]
    if total:
        with panel("portfolio_totals"):
            st.html(
                numbers(
                    [
                        ("净销售", amount(total["net"])),
                        ("贡献利润", amount(total["profit"])),
                        ("贡献率", total["rate"]),
                        ("利润较上期", delta(total["delta"])),
                    ],
                    accent=1,
                )
            )
    if not rows:
        st.info("没有符合条件的订单，请调整商品、订单号或日期。")
    else:
        note = f"已选 {len(report['products'])} / {len(rows)} 款"
        if report["previous"]:
            note += "　·　" + comparison(query)
        with panel("portfolio_products", "商品利润", note):
            _product_table(rows, omitted, sort)
        if total:
            _selected_results(client, report, query, can_link, shop["currency"])
            _details(client, shop, report, bool(orders))
        else:
            st.info("勾选商品以查看合计和利润桥。")
    with st.expander("手工录入明细试算", icon=":material/edit_note:"):
        preview = _manual_bridge(client)
        if preview:
            _show_order(preview, manual=True)


def profit(client: WorkbenchApiClient) -> None:
    if active_section() == "结算对账":
        from jun_commerce.interfaces.web.view_statements import statements

        statements(client)
    else:
        _portfolio(client)
