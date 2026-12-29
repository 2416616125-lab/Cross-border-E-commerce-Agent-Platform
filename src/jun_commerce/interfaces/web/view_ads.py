"""From a store's campaign or product to an assigned investigation."""

from datetime import date, timedelta
from decimal import Decimal
from uuid import uuid4

import streamlit as st

from .api_client import WorkbenchApiClient
from .charts import build_ad_trend
from .presentation import (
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
from .view_followup import guardrails, tasks
from .view_operations import (
    Row,
    amount,
    catalog,
    choose_store,
    comparison,
    delta,
    filtered_catalog,
    handoff,
    jump,
    period,
    scope_note,
    submit_action,
    token,
)
from .view_term_review import search_policy_panel, term_reviews


def _sample_design() -> dict[str, object]:
    from jun_commerce.infrastructure.repositories.ads_operations_golden import load_ads_p1_cases

    case = load_ads_p1_cases().acc_036_single_variable_experiment
    design = case.model_dump(mode="json")["design"]
    design.pop("requested_by_role")
    return {**design, "idempotency_key": case.idempotency_key}


def _filters(data: Row, link: Row) -> Row | None:
    with panel("ad_filters"):
        left, middle, right = st.columns([1.2, 1.6, 1.2])
        with left:
            shop = choose_store(data, "ad", link)
        with middle:
            scope = period(shop, "ad", link)
        prefix = token(shop["store_id"])
        groups = [tuple(pair) for pair in shop["ad_groups"]] or [(shop["currency"], 7)]
        group_key = "ad_window_" + prefix
        groups.sort(key=lambda pair: (pair[0] != shop["currency"], pair[1] != 7, pair[0], pair[1]))
        option = (link.get("currency"), link.get("window"))
        if option in groups:
            st.session_state[group_key] = option
        currency, window = right.selectbox(
            "币种与归因",
            groups,
            key=group_key,
            format_func=lambda pair: f"{pair[0]} · {pair[1]} 天归因",
        )
        a, b, c = st.columns([1.2, 1.6, 1.2])
        products = shop["products"]
        if link:
            st.session_state["ad_sku_" + prefix] = link.get("sku")
            st.session_state["ad_campaign_" + prefix] = link.get("campaign")
            st.session_state["ad_group"] = "campaign"
        sku = a.selectbox(
            "商品",
            [None, *products],
            key="ad_sku_" + prefix,
            format_func=lambda k: (
                (products[k] + " · " + k if products[k] != k else k) if k else "全部商品"
            ),
            label_visibility="collapsed",
        )
        campaign = b.selectbox(
            "广告活动",
            [None, *shop["campaigns"]],
            key="ad_campaign_" + prefix,
            format_func=lambda k: k or "全部活动",
            label_visibility="collapsed",
        )
        group = c.selectbox(
            "查看维度",
            ["campaign", "sku"],
            key="ad_group",
            format_func={"campaign": "按活动与商品", "sku": "按商品汇总"}.__getitem__,
            label_visibility="collapsed",
        )
        scope_note(data, shop)
    if not scope:
        return None
    return scope | dict(currency=currency, window=window, sku=sku, campaign=campaign, group=group)


def _metrics_table(rows: list[Row], label: str) -> None:
    headers = [
        label,
        "曝光",
        "点击",
        "归因单",
        "花费",
        "归因销售",
        "点击率",
        "点击单价",
        "转化率",
        "广告费率",
        "广告回报",
    ]
    values = [
        [
            r["label"],
            r["impressions"],
            r["clicks"],
            r["orders"],
            amount(r["spend"]),
            amount(r["sales"]),
            r["ctr"],
            r["cpc"],
            r["cvr"],
            r["acos"],
            r["roas"],
        ]
        for r in rows
    ]
    st.html(grid(headers, values))
    download("导出" + label, label + ".csv", headers, values)


def _start(client: WorkbenchApiClient, row: Row, query: Row, owners: list[str], actor: str) -> None:
    key = token(query, row["campaign"], row["sku"])
    terms = {v["label"]: v for v in row["terms"] if v["label"] != "未标注"}
    pending = {t for t, v in terms.items() if v.get("review_detail", {}).get("handoff_required")}
    with st.expander("分派优化任务", icon=":material/assignment_add:"):
        st.caption("保留当前期间、商品、活动和归因口径。仅排查可直接记录结论，变更投放须先送审。")
        term = st.selectbox(
            "跟进对象",
            [None, *sorted(terms, key=lambda t: t not in pending)],
            format_func=lambda t: f"{t} · 待复核" if t in pending else t or "整个活动中的该商品",
            key="ad_term_" + key,
        )
        default = "核实花费与转化变化" if row["ready"] else "补齐证据并复查"
        if term:
            check = terms[term]
            st.text(check["review"])
            if term in pending:
                default = "人工复核搜索词合规及商品适配"
            if check["low"] or not check["mature"]:
                st.warning("该词样本不足或窗口未满，先观察并核验，不能直接作否定结论。")
        with st.form("create_task_" + key, border=False, enter_to_submit=False):
            a, b, c = st.columns([2, 1, 1])
            goal = a.text_input("跟进目标", value=default)
            owner = b.selectbox("负责人", owners, index=owners.index(actor))
            due = c.date_input("计划完成日", value=date.today() + timedelta(days=3))
            submit = st.form_submit_button("创建优化任务", type="primary")
        request_key = "new_task_" + key
        if submit:
            fields = query | dict(
                sku=row["sku"],
                campaign=row["campaign"],
                owner=owner,
                goal=goal,
                due=due.isoformat(),
                term=term,
                request_id=st.session_state.setdefault(request_key, uuid4().hex),
            )
            result = submit_action(
                client, "create-task", fields, problem="请确认活动、负责人、日期及任务目标。"
            )
            if result:
                st.session_state.pop(request_key, None)
                remember("已创建广告优化任务")
                st.session_state["jc_target"] = "优化跟进"
                st.session_state["op_jump"] = (
                    "优化跟进",
                    {"store_id": query["store_id"], "task": result["key"]},
                )
                st.session_state["opt_notice"] = "已创建广告优化任务。"
                st.rerun(scope="app")


def _diagnostic(
    client: WorkbenchApiClient, query: Row, row: Row, data: Row, owners: list[str]
) -> None:
    prior = row["previous"]
    title = row["name"] + " · " + (row["campaign"] or row["sku"])
    with panel("ad_diagnosis", title, comparison(query) if prior else "本期表现"):

        def change(key: str) -> str:
            latest = str(row[key] if row[key] is not None else "—")
            return (
                f"{prior[key] if prior[key] is not None else '—'} → {latest}" if prior else latest
            )

        st.html(
            numbers(
                [
                    ("点击单价", change("cpc")),
                    ("转化率", change("cvr")),
                    ("每归因订单花费", change("cost_per_order")),
                    ("广告费率", change("acos")),
                ]
            )
        )
        if not row["mature"]:
            st.warning(f"归因窗口未满，预计 {row['ready_date']} 后可复查。")
        if row["low"]:
            st.warning(row["low"])
        if not row["ready"]:
            st.caption("先核实缺失数据和归因窗口，仅供排查。")
        if row.get("nonbrand"):
            nonbrand = row["nonbrand"]
            st.text(
                f"非品牌词花费 {amount(nonbrand['spend'])}，归因销售 "
                f"{amount(nonbrand['sales'])}，广告费率 {nonbrand['acos'] or '—'}。"
            )
        if row["target_gap"]:
            st.text("广告费率与目标相差 " + row["target_gap"] + " 个百分点。")
        guardrails(row)
        if data["finance"] and row.get("profit") is not None:
            link = {k: query[k] for k in ("store_id", "start", "end")} | {"sku": row["sku"]}
            st.button(
                "查看商品利润",
                type="tertiary",
                icon=":material/trending_up:",
                on_click=jump,
                args=(PROFIT, "利润核算", link),
            )
        term_reviews(row)
        if row["campaign"]:
            _start(client, row, query, owners, data["actor"])
        else:
            st.button(
                "查看该商品的活动",
                on_click=jump,
                args=(ADS, "投放分析", query | {"sku": row["sku"]}),
            )
        with st.expander("排查线索与原始记录"):
            if prior and all(r[k] is not None for r in (row, prior) for k in ("cpc", "cvr")):
                if Decimal(row["cpc"]) > Decimal(prior["cpc"]):
                    st.text("点击变贵，先核对竞价、广告位和高价搜索词占比。")
                if Decimal(row["cvr"].rstrip("%")) < Decimal(prior["cvr"].rstrip("%")):
                    st.text("转化率下降，需核对促销、售价、详情页和缺货时段。")
            for check in row["checks"]:
                st.text(check["summary"])
                st.text("、".join(check["evidence"]))
            st.text("原始记录　" + "、".join(row["fact_ids"]))
            st.caption("平台归因销售可能与自然销售重叠，不能直接视为新增销售。")
        with st.expander("搜索词、关键词与广告位"):
            if row.get("brand_terms"):
                st.text(
                    "品牌词规则　"
                    + "、".join(row["brand_terms"])
                    + f"　·　未分类 {row['unclassified']} 条"
                )
                splits = [
                    v | {"label": k}
                    for k, v in (("品牌词", row["brand"]), ("非品牌词", row["nonbrand"]))
                    if v
                ]
                if splits:
                    _metrics_table(splits, "品牌分类")
            _metrics_table(row["terms"], "搜索词")
            _metrics_table(row["keywords"], "关键词")
            _metrics_table(row["placements"], "广告位")


def _status(row: Row) -> str:
    flags = []
    if not row["ready"]:
        flags.append("待核对")
    elif not row["matched"]:
        flags.append("待核分摊")
    elif (row["over"] or 0) > 0:
        flags.append("超保本线")
    elif row["spend"] and not row["orders"]:
        flags.append("有花费未出单")
    if (row["stock"] or {}).get("risk") == "high":
        flags.append("断货风险")
    elif row["stock_note"]:
        flags.append("待核库存")
    return "、".join(flags) or "已核对"


def analysis(client: WorkbenchApiClient, data: Row) -> None:
    link = handoff("投放分析")
    query = _filters(data, link)
    if not query:
        return
    ads_view = st.segmented_control(
        "投放视图", ["投放诊断", "品牌词与合规规则"], default="投放诊断", key="ads_view"
    )
    if ads_view == "品牌词与合规规则":
        shop = next(s for s in data["stores"] if s["store_id"] == query["store_id"])
        search_policy_panel(client, query["store_id"], shop["products"])
        return
    report = client.operations("ads", **query)
    total, rows = report["total"], report["rows"]
    if report["alerts"] or report["blocked"]:
        st.warning(f"数据待核，已排除 {len(report['blocked'])} 条异常记录。以下为可用部分。")
        with st.expander("查看数据问题"):
            for alert in report["alerts"]:
                st.text(
                    alert["detail"] + "　·　" + "、".join(alert["ids"]) + "　·　" + alert["step"]
                )
            for item in report["blocked"]:
                st.text(item["id"] + "　·　" + item["reason"])
    if not rows:
        st.info("当前范围没有可用的投放记录。")
        return
    if report["prior_incomplete"]:
        st.caption("上期数据不全，暂不比较。")
    with panel("ad_total"):
        st.html(
            numbers(
                [
                    ("花费", amount(total["spend"])),
                    ("归因销售", amount(total["sales"])),
                    ("广告费率 ACOS", total["acos"]),
                    ("广告回报 ROAS", total["roas"]),
                ],
                accent=2,
            )
        )
        with st.expander("投放趋势与漏斗"):
            if len(report["trend"]) > 1:
                st.plotly_chart(
                    build_ad_trend(report["trend"]), theme=None, config={"displayModeBar": False}
                )
            trend = report["trend"]
            _metrics_table(
                [total | {"label": "合计"}, *trend] if len(trend) > 1 else trend, "业务日"
            )
            st.caption(
                "广告费率按总花费除以总归因销售。各行费率简单平均为 "
                f"{total['naive'] or '—'}，仅作对照。"
            )
    with panel(
        "ad_campaigns", "活动表现" if query["group"] == "campaign" else "商品表现", "按花费从高到低"
    ):
        headers = [
            "商品",
            "广告活动",
            "花费",
            "较上期",
            "归因销售",
            "广告费率",
            "转化率",
            "归因订单",
            "待复核搜索词数",
            "状态",
        ]
        values = [
            [
                r["name"],
                r["campaign"] or "、".join(r["campaigns"]),
                amount(r["spend"]),
                delta(r["spend_change"]),
                amount(r["sales"]),
                r["acos"],
                r["cvr"],
                r["orders"],
                r.get("terms_for_review"),
                _status(r),
            ]
            for r in rows
        ]
        if query["group"] == "sku" and data["finance"]:
            headers.extend(["商品净销售", "商品贡献利润"])
            for v, r in zip(values, rows, strict=True):
                v.extend([amount(r["net"]), amount(r["profit"])])
        st.html(grid(headers, values))
        left, identity, right = st.columns([3, 2, 1], vertical_alignment="bottom")
        index = left.selectbox(
            "查看诊断",
            range(len(rows)),
            key="ad_focus_" + token(query),
            format_func=lambda n: rows[n]["sku"] + " · " + (rows[n]["campaign"] or rows[n]["name"]),
        )
        with identity:
            if campaign := rows[index]["campaign"]:
                copy_field("广告活动编号", campaign)
            else:
                copy_field("商品 SKU", rows[index]["sku"])
        with right:
            download("导出投放", "投放明细.csv", headers, values)
    focus = rows[index] | {"search_policy": report.get("search_policy", {})}
    _diagnostic(client, query, focus, data, report["owners"])


def ads(client: WorkbenchApiClient) -> None:
    source = catalog(client)
    if not source:
        return
    if active_section() == "优化跟进":
        stores = [s for s in source["stores"] if s["has_ads"] or s["has_tasks"]]
        if not stores:
            st.info("当前没有可查看的投放或跟进记录。")
            return
        tasks(client, source | {"stores": stores})
    elif data := filtered_catalog(source, "has_ads"):
        analysis(client, data)
