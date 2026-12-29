"""Owner view. Summaries, reconciled causes and supporting evidence, without write controls."""

from decimal import Decimal
from html import escape

import streamlit as st

from .api_client import WorkbenchApiClient
from .charts import build_profit_change
from .labels import option
from .presentation import ADS, PROFIT, copy_field, grid, numbers, panel
from .view_followup import STATUS as TASKS
from .view_followup import VERDICTS
from .view_operations import (
    Row,
    allocations,
    amount,
    catalog,
    choose_store,
    comparison,
    delta,
    jump,
    period,
    sales_changes,
    scope_note,
    token,
    tone,
)
from .view_statements import STATUS as BILLS

IMPACTS = {"net": "净销售", "cost": "商品成本", "fees": "平台与履约", "ad": "广告费"}


def _compare(current: int | None, previous: int | None) -> str:
    if current is None or previous is None:
        return "暂无可比数据"
    if previous <= 0:
        return "较上期 " + delta(current - previous)
    change = (Decimal(current) - previous) * 100 / previous
    return f"较上期 {change:+.2f}%"


def _portfolio(summary: Row) -> None:
    st.subheader("全业务域汇总")
    st.caption("按授权店铺列示。销售和广告按所选期间统计，任务与供应链显示当前状态。")
    for item in summary["stores"]:
        with st.expander(item["name"] + " · " + item["currency"]):
            if item["status"] == "outside_coverage":
                st.caption("所选期间超出数据覆盖范围")
            else:
                st.text(
                    f"净销售 {amount(item['net'])}　贡献利润 {amount(item['profit'])}　"
                    f"未清差异 {item['unresolved_count']} 笔"
                )
                for group in item["ads"]:
                    st.text(
                        f"{group['currency']} · {group['window']} 天　"
                        f"花费 {amount(group['spend'])}　"
                        f"归因销售 {amount(group['sales'])}　ACOS {group['acos'] or '—'}　"
                        f"ROAS {group['roas'] or '—'}"
                    )
                if item["blocked_ads"]:
                    st.caption(
                        f"有 {item['blocked_ads']} 条广告记录缺少有效币种或归因窗口，未纳入统计。"
                    )
            st.text(
                f"广告待审批 {item['pending_approvals']} 项　待复盘 {item['pending_reviews']} 项"
            )
            stock = item["supply_chain"]
            st.text(
                f"活跃草稿 {stock['active_drafts']} 份　待审批采购单 {stock['pending_pos']} 份　"
                f"高断货风险 SKU {stock['high_risk_skus']} 个"
            )
    for key, label in (("research", "选品调研"), ("service", "客服合规")):
        data = summary[key]
        if data.get("status") == "not_connected":
            st.caption(label + " · 数据源未接入")
        else:
            st.write(label, data)


def _indicators(report: Row, query: Row) -> None:
    current = report["total"]
    if not current:
        st.info("所选期间没有可用的订单明细。")
        return
    prior = report["previous"] or {}
    items = []
    for field, label in (
        ("net", "净销售"),
        ("profit", "贡献利润"),
        ("rate", "贡献率"),
        ("ad", "广告费"),
    ):
        value = current.get(field)
        if field == "rate":
            text = value or "—"
            hint = report["rate_change"] + " 个百分点" if report["rate_change"] else "暂无可比数据"
        else:
            text = amount(value)
            hint = _compare(value, prior.get(field))
        items.append(
            f"<div><span>{label}</span><strong>{escape(text)}</strong><small>{hint}</small></div>"
        )
    st.html('<div class="jc-numbers op-summary">' + "".join(items) + "</div>")
    if current["missing"]:
        st.warning(
            "以下订单缺少核算数据，无法确认贡献利润和变化金额。" + "、".join(current["missing"])
        )
    if report["target"] and report["rate_gap"]:
        st.caption(
            f"贡献率目标 {report['target']}　·　与目标相差 {report['rate_gap']} 个百分点　·　"
            "贡献利润未扣除公司全部固定开支。"
        )
    if not prior:
        st.caption(comparison(query) + "，缺少完整的对比数据。")


def _bridge(report: Row, shop: Row) -> None:
    total = report["total"]
    prior = report["previous"] or {}
    if not total:
        return
    diff = total["delta"]
    title = "利润变化"
    if diff is not None:
        title = (
            "贡献利润"
            + ("减少 " if diff < 0 else "增加 ")
            + amount(abs(diff))
            + " "
            + shop["currency"]
            if diff
            else "贡献利润持平"
        )
    caption = "上期 " + amount(prior.get("profit")) + "　→　本期 " + amount(total["profit"])
    with panel("mg_bridge", title, caption):
        effects = report["effects"]
        if effects:
            cells = [
                f"<div><span>{label}</span>{tone(effects[key], change=True)}</div>"
                for key, label in IMPACTS.items()
            ]
            cells.append(f"<div><span>合计影响</span>{tone(diff, change=True)}</div>")
            st.html('<div class="op-change">' + "".join(cells) + "</div>")
            with st.expander("查看利润变化瀑布图"):
                st.plotly_chart(
                    build_profit_change(prior["profit"], effects, total["profit"]),
                    key="mg_chart",
                    theme=None,
                    config={"displayModeBar": False},
                )
        data = []
        for row in report["products"]:
            last = row["previous"] or {}
            change = row["delta"]
            if effects and not last:
                change = row["profit"]
            data.append(
                (
                    row["name"],
                    amount(last.get("profit")),
                    amount(row["profit"]),
                    delta(change),
                    amount(row["ad"]),
                    row["rate"],
                )
            )
        for row in report["prior_only"]:
            data.append(
                (
                    shop["products"].get(row["sku"], row["sku"]),
                    amount(row["profit"]),
                    "本期无订单",
                    delta(-row["profit"] if effects else None),
                    "—",
                    "—",
                )
            )
        st.html(grid(["商品", "上期利润", "本期利润", "利润变化", "本期广告费", "贡献率"], data))
        st.caption("费用与商品分别解释同一笔利润变化，请勿重复相加。")


def _order_evidence(report: Row, selected: Row, sku: str, query: Row) -> None:
    with st.expander("核对订单与扣费来源"):
        sales_changes([selected])
        lines = [r for r in report["lines"] if r["sku"] == sku]
        st.html(
            grid(
                ["订单号", "业务日", "件数", "净销售", "贡献利润", "单据来源"],
                [
                    (
                        r["order_no"],
                        r["bridge"]["business_date"],
                        r["quantity"],
                        r["bridge"]["net_sales"],
                        r["bridge"]["contribution_profit"],
                        r["source"],
                    )
                    for r in lines
                ],
            )
        )
        by_id = {r["id"]: r for r in lines}
        key = st.selectbox(
            "查看订单明细",
            list(by_id),
            key="mg_line_" + token(sku, query),
            format_func=lambda k: by_id[k]["order_no"] + " · " + k,
        )
        allocations([by_id[key]])
        bridge = by_id[key]["bridge"]
        st.html(
            grid(
                ["项目", "金额", "来源"],
                [
                    (option(r["item_name"]), r["amount"], r["source"])
                    for r in bridge["deduction_scope"]["items"]
                ],
            )
        )
        if fx := bridge.get("fx_metadata"):
            st.text(f"{fx['direction']}　·　{fx['rate']}　·　{fx['fx_date']}　·　{fx['fx_source']}")


def _product(report: Row, data: Row, query: Row, window: int) -> None:
    choices = {p["sku"]: p for p in report["products"]}
    ads = report["ads"]
    attention = []
    for campaign in ads.get("rows", []):
        product = choices.setdefault(
            campaign["sku"], dict(name=campaign["name"], orders=0, effects={})
        )
        flags = []
        if not product["orders"]:
            flags.append("暂无对应订单")
        elif not campaign["matched"]:
            flags.append("费用未核平")
        if not campaign["ready"]:
            flags.append("数据待核")
        elif (campaign["over"] or 0) > 0:
            flags.append("超过保本参考 " + amount(campaign["over"]))
        elif campaign["spend"] and not campaign["orders"]:
            flags.append("有花费未出单")
        if (campaign["stock"] or {}).get("risk") == "high":
            flags.append("断货风险")
        elif campaign["stock_note"]:
            flags.append(campaign["stock_note"].removesuffix("。"))
        if flags:
            attention.append(
                (
                    campaign["name"],
                    campaign["campaign"],
                    amount(campaign["spend"]),
                    "、".join(flags),
                )
            )
    if not choices:
        return
    if st.session_state.get("mg_sku") not in choices:
        st.session_state.pop("mg_sku", None)
    with panel("mg_sku_details", "商品与投放", "按商品利润降幅排序"):
        if attention:
            st.html(grid(["商品", "活动", "花费", "需关注"], attention))
        left, right = st.columns([1.6, 1], vertical_alignment="bottom")
        sku = left.selectbox(
            "查看商品",
            list(choices),
            key="mg_sku",
            format_func=lambda k: f"{choices[k]['name']} · {k}",
        )
        link = query | dict(sku=sku)
        selected = choices[sku]
        if not selected["orders"]:
            st.caption("所选期间暂无对应订单，不能计算商品利润或保本参考。")
        elif data["finance"]:
            right.button("查看商品利润", on_click=jump, args=(PROFIT, "利润核算", link))
        if selected["effects"]:
            st.text(
                "　 /　 ".join(
                    label + "影响 " + delta(selected["effects"][key])
                    for key, label in IMPACTS.items()
                )
            )
        if selected["orders"]:
            _order_evidence(report, selected, sku, query)
        rows = [r for r in ads.get("rows", []) if r["sku"] == sku]
        if not rows:
            st.caption("当前商品没有同币种、同归因窗口的广告记录。")
            return
        if ads["alerts"] or ads["blocked"] or not all(r["ready"] for r in rows):
            st.warning("数据不完整、样本偏少或归因期未满，仅作排查线索。")
        st.html(
            grid(
                ["活动", "广告费", "归因销售", "广告费率", "保本参考", "每单花费", "库存风险"],
                [
                    (
                        r["campaign"],
                        amount(r["spend"]),
                        amount(r["sales"]),
                        r["acos"],
                        r["margin"],
                        r["cost_per_order"],
                        (r["stock"] or {}).get("warning") or r["stock_note"],
                    )
                    for r in rows
                ],
            )
        )
        if selected["orders"] and not rows[0]["matched"]:
            st.warning("该商品的投放花费与订单广告费未核平，暂不提供保本参考。")
        index = (
            st.selectbox(
                "核对广告活动",
                range(len(rows)),
                format_func=lambda i: rows[i]["campaign"],
                key="mg_ad_" + token(query, sku, window),
            )
            if len(rows) > 1
            else 0
        )
        row = rows[index]
        prior = row["previous"]

        def display(key: str) -> str:
            value = row[key] or "—"
            return f"{prior[key] or '—'} → {value}" if prior else str(value)

        st.html(
            numbers(
                [
                    ("点击单价", display("cpc")),
                    ("转化率", display("cvr")),
                    ("每单广告费", display("cost_per_order")),
                    ("归因客单价", display("ticket")),
                ]
            )
        )
        if nonbrand := row.get("nonbrand"):
            st.text(
                f"非品牌词花费 {amount(nonbrand['spend'])}，广告费率 {nonbrand['acos'] or '—'}。"
            )
        if row.get("stock_note"):
            st.text(row["stock_note"])
        elif row["stock"]:
            stock = row["stock"]
            st.text(f"现货可售 {stock['cover']} 天，预计 {stock['eta']} 天后补货到达。")
        if row["ready"] and (row["over"] or 0) > 0:
            st.warning(
                f"该活动花费比保本参考值高 {amount(row['over'])}，建议"
                "先核对搜索词、促销和库存，再决定是否加投。"
            )
        st.caption("广告归因销售可能包含自然成交，不能与店铺净销售相加。")
        if data["advertising"]:
            st.button(
                "查看投放分析",
                on_click=jump,
                args=(
                    ADS,
                    "投放分析",
                    link
                    | {"window": window, "currency": row["currency"], "campaign": row["campaign"]},
                ),
            )
        else:
            with st.expander("搜索词与投放证据"):
                st.html(
                    grid(
                        ["搜索词", "花费", "点击", "归因订单", "广告费率"],
                        [
                            (r["label"], amount(r["spend"]), r["clicks"], r["orders"], r["acos"])
                            for r in row["terms"]
                        ],
                    )
                )
                st.text("原始记录　" + "、".join(row["fact_ids"]))


def _cash(cash: Row, shop: Row, finance: bool) -> None:
    with panel("mg_cash", "结算与回款", "按账单结束日归入本期"):
        if not cash["batches"]:
            st.caption("所选期间没有到期账单。")
            return
        st.html(
            numbers(
                [
                    ("应结", amount(cash["expected"])),
                    ("平台已结", amount(cash["actual"])),
                    ("银行已收", amount(cash["received"])),
                    ("未清差异", amount(cash["unresolved"])),
                    ("已收回", amount(cash["recovered"])),
                ]
            )
        )
        if cash["unknown"]:
            st.warning(
                f"{cash['unknown']} 笔无法确定金额方向，已知未清差异为 {amount(cash['known'])}。"
            )
        st.caption(
            f"{cash['count']} 笔未清，{cash['overdue']} 笔已超期。"
            "未清差异不直接计入利润损失。银行未提供回单时金额留空。"
        )
        if cash["issues"]:
            st.html(
                grid(
                    ["账单 / 订单", "费用", "差额", "状态", "负责人", "期限", "依据"],
                    [
                        (
                            i["batch"] + " / " + i["order"],
                            i["fee"],
                            amount(i["difference"]),
                            BILLS[i["status"]],
                            i["owner"],
                            i["due"],
                            "、".join(i["expected_ids"] + i["actual_ids"]),
                        )
                        for i in cash["issues"]
                    ],
                )
            )
        with st.expander("回单与差异证据"):
            st.html(
                grid(
                    ["账单", "银行回单", "入账日", "金额"],
                    [
                        (b["id"], r["id"], r["date"], amount(r["amount"]))
                        for b in cash["batches"]
                        for r in b["receipts"]
                    ],
                )
            )
            items = {i["key"]: i for i in cash["issues"]}
            if not items:
                return
            selected = st.selectbox(
                "账单差异",
                list(items),
                format_func=lambda k: " · ".join(
                    (items[k]["batch"], items[k]["order"], items[k]["fee"])
                ),
            )
            row = items[selected]
            st.text(row["hypothesis"] + "　·　" + row["reason"])
            for h in row["history"]:
                st.text(
                    h["at"][:10]
                    + "　"
                    + h["actor"]
                    + "　"
                    + h["note"]
                    + "　"
                    + (h.get("reference") or "")
                )
            if finance:
                st.button(
                    "核对这笔差异",
                    on_click=jump,
                    args=(
                        PROFIT,
                        "结算对账",
                        {
                            "store_id": shop["store_id"],
                            "issue": selected,
                            "month": row["end"][:7],
                            "status": "all",
                        },
                    ),
                )


def _follow(report: Row, shop: Row, advertising: bool) -> None:
    with panel("mg_tasks", "优化进度与结果", f"全店任务　·　{report['due_reviews']} 项到期未复盘"):
        tasks = sorted(
            report["tasks"], key=lambda t: (t["status"] in {"reviewed", "closed"}, t["due"])
        )
        if not tasks:
            st.caption("暂无优化任务。")
            return
        st.html(
            grid(
                [
                    "活动",
                    "商品",
                    "跟进目标",
                    "负责人",
                    "期限",
                    "进度",
                    "基准利润",
                    "观察期利润",
                    "结论",
                ],
                [
                    (
                        t["campaign"],
                        t["sku"],
                        t["goal"],
                        t["owner"],
                        t["due"],
                        TASKS[t["status"]],
                        amount(t["baseline"].get("profit")),
                        amount(t["after"]["profit"])
                        if (t.get("after") or {}).get("mature")
                        else "—",
                        VERDICTS.get(t.get("verdict", "")),
                    )
                    for t in tasks
                ],
            )
        )
        by_key = {t["key"]: t for t in tasks}
        selector, task_id, campaign_id = st.columns([3, 2, 2], vertical_alignment="bottom")
        focus = selector.selectbox(
            "查看处理记录",
            list(by_key),
            format_func=lambda k: " · ".join(
                [by_key[k]["campaign"], by_key[k]["goal"], by_key[k]["owner"], k[:6]]
            ),
            key="mg_task_" + token(shop["store_id"]),
        )
        row = by_key[focus]
        with task_id:
            copy_field("任务编号", focus)
        with campaign_id:
            copy_field("广告活动编号", row["campaign"])
        st.text(
            f"基准期 {row['start']} 至 {row['end']}　·　"
            f"{row['window']} 天归因　·　{row['currency']}"
        )
        if row["basis_changed"]:
            st.warning("送审依据已变化或资料不全，等待负责人核对。")
        if plan := row["plan"]:
            st.text(
                f"拟改内容　{plan['change']}　·　"
                f"观察期总预算 {amount(plan['cap'])} {row['currency']}"
            )
            st.caption(f"停止条件　{plan['stop']}　·　回退办法　{plan['rollback']}")
        if row.get("executed"):
            st.text(
                f"观察期 {row['executed']} 至 {row['observe_until']}　·　"
                f"执行回执 {row['reference']}"
            )
            after = row.get("after") or {}
            if after.get("mature"):
                st.html(
                    grid(
                        ["期间", "广告花费", "归因订单", "广告费率", "商品贡献利润"],
                        [
                            (label, amount(r["spend"]), r["orders"], r["acos"], amount(r["profit"]))
                            for label, r in (("基准期", row["baseline"]), ("观察期", after))
                        ],
                    )
                )
            else:
                st.caption("同口径观察期数据尚未齐全或归因窗口未满。")
        st.text(row["note"])
        if row.get("caution"):
            st.caption(row["caution"])
        st.html(
            grid(
                ["时间（UTC）", "处理人", "状态", "说明", "凭证"],
                [
                    (h["at"][:16], h["actor"], TASKS[h["status"]], h["note"], h.get("reference"))
                    for h in row["history"]
                ],
            )
        )
        if advertising:
            st.button(
                "查看优化任务",
                on_click=jump,
                args=(ADS, "优化跟进", {"store_id": shop["store_id"], "task": row["key"]}),
            )


def management(client: WorkbenchApiClient) -> None:
    source = catalog(client)
    if not source:
        return
    if source["sample"]:
        source["stores"] = [s for s in source["stores"] if s["store_id"] == "US-DEMO"]
    with panel("owner_filters", "经营概览", "按店铺查看"):
        left, middle, right = st.columns([1.2, 1.65, 1])
        with left:
            shop = choose_store(source, "mg", {})
        with middle:
            query = period(shop, "mg", {})
        windows = [window for currency, window in shop["ad_groups"] if currency == shop["currency"]]
        window = right.selectbox(
            "广告归因",
            windows or [7],
            format_func=lambda n: f"{n} 天" if windows else "无同币种广告",
            disabled=not windows,
            key="mg_window_" + token(shop["store_id"]),
        )
        scope_note(source, shop)
        if not query:
            return
        report = client.operations("management", **query, window=window)
        report["products"].sort(
            key=lambda p: (p["delta"] is None, p["delta"] or 0, p["profit"] or 0)
        )
        _indicators(report, query)
    _portfolio(report["business_summary"])
    _bridge(report, shop)
    _product(report, source, query, window)
    _cash(report["cash"], shop, source["finance"])
    _follow(report, shop, source["advertising"])
