"""Inventory previews, planning and explicit procurement actions."""

from datetime import timedelta
from decimal import Decimal
from html import escape
from typing import Any, Literal

import httpx
import streamlit as st

from jun_commerce.domain.shared.control_plane import ActionType, ControlPlaneDecision
from jun_commerce.domain.shared.money import Money
from jun_commerce.domain.supply_chain.models import PurchaseReview
from jun_commerce.interfaces.api import schemas as s
from jun_commerce.interfaces.web import view_plans
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.charts import build_supply_audit_chart
from jun_commerce.interfaces.web.labels import option
from jun_commerce.interfaces.web.operations import operation
from jun_commerce.interfaces.web.presentation import (
    SUPPLY,
    active_section,
    copy_field,
    download,
    facts,
    go,
    grid,
    notify,
    numbers,
    panel,
    remember,
    sections,
    summary,
)
from jun_commerce.interfaces.web.purchase_charts import stock_analysis
from jun_commerce.interfaces.web.purchase_lists import clear_filters, date_span, in_span, paginate
from jun_commerce.interfaces.web.results import display
from jun_commerce.interfaces.web.view_home import available, cover, days, stock

_SCENARIOS = [
    "",
    "budget_insufficient",
    "sales_spike_promo",
    "sales_spike_unverified",
    "constraint_conflict_replan",
    "constraint_conflict_infeasible",
    "missing_data_mixed",
    "missing_data_all",
]
_SCENARIO_BUDGETS = {
    "sales_spike_promo": "20万",
    "sales_spike_unverified": "20万",
    "constraint_conflict_replan": "59900",
    "constraint_conflict_infeasible": "1900",
}
_STOCK_CASES = {
    "": "正常库存快照",
    "missing_sales_empty": "缺少销量记录",
    "missing_sales_promo_only": "仅有促销销量",
    "negative_inventory_direct": "单仓库存为负",
    "negative_inventory_cross_scope_masked": "汇总后掩盖单仓负库存",
    "invalid_carton_zero": "箱规为零",
    "invalid_carton_negative": "箱规为负",
    "budget_conflict_no_reduction": "补货货值超过预算",
    "idempotency_conflict_changed_qty": "同一请求编号变更数量",
}
_EXAMPLE = "未来30天 预算10万元 高利润 单位贡献利润"


def _severity(item: s.StockPreview) -> str:
    if item.stop_reason:
        return "已停止"
    value = cover(item)
    if value is not None and value < 7:
        return "紧急"
    if item.open_purchase_qty and item.suggested_qty == 0:
        return "采购中"
    return "需补货" if item.suggested_qty else "充足" if item.suggested_qty == 0 else "待确认"


def _reset_stock() -> None:
    st.session_state["stock_query"] = ""
    st.session_state["stock_filter"] = "全部"
    st.session_state.pop("stock_plan", None)
    st.session_state.pop("stock_sku", None)


def _stock_list(items: list[s.StockPreview], item: s.StockPreview | None) -> None:
    if not items:
        st.caption("没有匹配的库存快照，请调整 SKU 或库存状态。")
        return
    valid = [item for item in items if not item.stop_reason]
    transit = [i.in_transit for i in valid if i.in_transit is not None]
    planned = [i.suggested_qty for i in valid if i.suggested_qty is not None]
    with panel("stock_counts"):
        st.html(
            numbers(
                [
                    ("监控商品", f"{len(items)} 款"),
                    ("可售不足 7 天", f"{sum(_severity(i) == '紧急' for i in items)} 款"),
                    ("已确认在途", f"{sum(transit)} 件" if transit else None),
                    ("建议补货总量", f"{sum(planned)} 件" if planned else None),
                ]
            )
        )
    with panel(
        "stock_details", "补货明细", "、".join(dict.fromkeys(i.stock_source for i in items))
    ):
        visible = paginate(
            items,
            "stock",
            (
                st.session_state.get("stock_query"),
                st.session_state.get("stock_filter"),
                st.session_state.get("stock_case"),
            ),
        )

        columns = [
            "商品 / SKU",
            "日均销量",
            "可用库存",
            "确认在途",
            "可售天数",
            "净缺口",
            "采购中",
            "建议补货",
            "状态",
        ]
        data = [
            (
                f"{i.product_name} · {i.sku}" if i.product_name else i.sku,
                i.daily_avg,
                available(i),
                i.in_transit,
                days(i),
                i.net_gap,
                i.open_purchase_qty,
                f"{i.suggested_qty} 件"
                if i.suggested_qty is not None and not i.stop_reason
                else None,
                _severity(i),
            )
            for i in items
        ]
        visible_skus = {i.sku for i in visible}
        st.html(
            grid(
                columns,
                [r for r, i in zip(data, items, strict=True) if i.sku in visible_skus],
                products=True,
            )
        )
        download("导出明细", "补货明细.csv", columns, data)
        if not item:
            return
        st.text(f"{item.sku} 的计算依据")
        if item.unverified_inbound:
            st.caption(
                f"{item.stock_source} 另有在途 {item.unverified_inbound} 件，"
                "缺少逐批确认信息，未抵扣。"
            )
        st.html(
            numbers(
                [
                    ("库存日期", item.as_of),
                    ("目标到货日", item.arrival),
                    ("目标数量", item.target_qty),
                    (
                        "起订量 / 箱规",
                        f"{item.moq} / {item.carton}"
                        if item.moq is not None and item.carton is not None
                        else None,
                    ),
                    (
                        "规则成本估算",
                        f"{item.currency} {item.cargo_amount}" if item.cargo_amount else None,
                    ),
                ]
            )
        )
        if item.lead_time_days is not None and item.safety_days is not None:
            st.caption(
                f"目标库存按日均销量乘以交期 {item.lead_time_days} 天和安全期 "
                f"{item.safety_days} 天之和计算。扣除本地、平台可售库存与有效在途后，"
                "得到库存净缺口。扣除采购中数量后，剩余缺口按起订量和箱规向上取整。"
            )
        st.caption(
            "在途只抵扣已确认、去重且能按时到货的批次。"
            + (
                "本次抵扣货件 " + "、".join(item.deducted_shipment_ids)
                if item.deducted_shipment_ids
                else ""
            )
        )


def _quoted(money: Money) -> str:
    return f"{money.currency} {money.amount_decimal:,.2f}"


def _purchase_notice(
    review: PurchaseReview | None, supplier: str, *, actual: ControlPlaneDecision | None = None
) -> None:
    if not review:
        return
    policy = actual or review.projected_policy
    total = _quoted(review.total)
    if review.quantity < review.supplier_moq:
        route = (
            f"采购单需{'、'.join(policy.required_approvers)}审核。"
            if policy and policy.required_approvers
            else ""
        )
        st.warning(
            f"**低于供应商起订量**　建议量 {review.quantity} 件低于 {supplier} 起订量 "
            f"{review.supplier_moq} 件，相差 {review.supplier_moq - review.quantity} 件。"
            f"每箱 {review.carton} 件，按整箱补足需 {review.reference_quantity} 件，"
            f"合计 {_quoted(review.reference_total)}，增加 "
            f"{review.reference_quantity - review.quantity} 件和 {_quoted(review.extra_cost)}。"
            f"保留原量 {review.quantity} 件、{total}，不自动加量。"
            f"{route}请确认供应商能否接单。",
            icon=":material/warning:",
        )
    if policy:
        approvers = "、".join(policy.required_approvers) or option(policy.outcome.value)
        note = (
            f"{'采购单审批' if actual else '预计采购单审批'}　{total}　"
            f"{option(policy.risk_level.value)}风险　{approvers}（{policy.policy_version}）"
        )
        if policy.risk_level.value in {"medium", "high"}:
            st.warning(note, icon=":material/approval:")
        else:
            st.caption(note)


def _run_notice(run: dict[str, Any]) -> None:
    if not run.get("purchase_review"):
        return
    data = s.SupplyChainRunResponse.model_validate(run)
    policy = data.approval_policy
    _purchase_notice(
        data.purchase_review,
        data.selected_supplier_id or "",
        actual=policy if data.po_id else None,
    )
    if policy and not data.po_id and data.draft_amount:
        st.caption(
            f"当前为补货草稿审批，按规则货值 {_quoted(data.draft_amount)} 由"
            f"{'、'.join(policy.required_approvers)}审核。采购单按供应商报价另行审批。"
        )


def _stock_result(item: s.StockPreview, run: bool) -> None:
    policy = item.draft_policy
    with panel("stock_plan", f"计算结果 · {item.sku}", f"{item.as_of}　只读测算"):
        if item.stop_reason:
            action = {
                "missing_sales": "请补充剔除促销和取消订单后的自然销量。",
                "negative_inventory": "请逐仓核对库存，避免合计掩盖负值。",
                "invalid_carton": "请补充大于零的每箱件数。",
                "idempotency_conflict": "请核对原草稿和业务请求编号，避免重复采购。",
                "budget_conflict": "请先复核货值与预算，系统不会自动减量。",
            }.get(item.stop_reason, "请核对数据后再试。")
            st.warning(f"已停止计算 · {option(item.stop_reason)}。{action}")
            if item.stop_reason == "budget_conflict" and item.rule_budget:
                st.text(
                    f"规则货值 {item.currency} {item.cargo_amount}　"
                    f"预算 {item.rule_budget.currency} {item.rule_budget.amount_decimal:,.2f}"
                )
            return
        route = policy.outcome.value if policy else None
        if item.open_purchase_qty:
            st.caption(
                f"采购中 {item.open_purchase_qty} 件，其中待审批 {item.pending_approval_qty} 件。"
                f"剩余缺口 {item.remaining_gap} 件。采购中数量不计入可售库存或确认在途，"
                "请留意审批进度和到货时间。"
            )
        approval = {
            "approval": "是",
            "multi_approval": "多级审批",
            "auto": "否",
            "deny": "禁止提交",
        }
        metrics: list[tuple[str, object]] = [("净缺口", item.net_gap)]
        if item.open_purchase_qty:
            metrics.append(("采购中", item.open_purchase_qty))
        metrics.extend(
            [("建议补货量", item.suggested_qty), ("需要审批", approval.get(route or "", "—"))]
        )
        st.html(numbers(metrics))
        if policy:
            chain = "、".join(policy.required_approvers)
            st.caption(
                f"草稿策略 {policy.policy_version}　{option(policy.risk_level.value)}风险　"
                f"{option(policy.outcome.value)} {chain}。采购单另行审批。"
            )
        elif item.suggested_qty and run:
            st.caption("当前服务未返回草稿审批策略，请以发起采购时的结果为准。")
        if not item.suggested_qty:
            return
        _supplier_quote(item, run)


def _supplier_quote(item: s.StockPreview, run: bool) -> None:
    if item.stop_reason or not item.suggested_qty:
        st.info("当前商品的补货测算已停止或没有补货缺口，暂无采购建议。")
        return
    route = item.draft_policy.outcome.value if item.draft_policy else None
    selection = item.suppliers
    if not selection:
        st.caption("当前服务未返回供应商报价。")
        return
    winner = selection.selected
    view_plans.supplier_review(selection)
    if not winner:
        return
    quote = winner.unit_price.multiply(item.suggested_qty)
    st.text(f"按 {winner.supplier_id} 报价估算货值 {quote.currency} {quote.amount_decimal:,.2f}。")
    _purchase_notice(item.purchase_review, winner.supplier_id)
    if item.rule_budget and item.rule_budget.currency != quote.currency:
        st.warning("报价与预算的币种不一致，请核实汇率。")
    elif item.rule_budget and quote > item.rule_budget:
        st.warning("按供应商报价计算的货值超过预算，请先复核。")
    elif run and route and route != "deny":
        st.button(
            "带入采购表单",
            icon=":material/arrow_forward:",
            on_click=view_plans.prefill,
            args=(item.sku, item.suggested_qty, winner.supplier_id),
            help="带入商品、建议数量和推荐供应商，核对后提交采购计划。",
        )


def _plan(client: WorkbenchApiClient, run: bool) -> None:
    with panel("stock_search", "补货测算", "查看库存与测算不会生成草稿或下单"):
        case_id = ""
        if client.offline:
            case_id = st.selectbox(
                "库存场景（离线）",
                list(_STOCK_CASES),
                format_func=_STOCK_CASES.__getitem__,
                key="stock_case",
                on_change=_reset_stock,
            )
        items = client.stock_overview(case_id) if case_id else stock(client)
        query, state = "", "全部"
        if items and not case_id:
            with st.container(horizontal=True, vertical_alignment="bottom"):
                query = st.text_input(
                    "商品搜索",
                    key="stock_query",
                    placeholder="输入商品名称或 SKU",
                    icon=":material/search:",
                )
                state = st.selectbox(
                    "库存状态",
                    ["全部", "紧急", "需补货", "采购中", "充足", "已停止", "待确认"],
                    key="stock_filter",
                )
                st.button("重置", on_click=_reset_stock)
        filtered = [
            i
            for i in items
            if query.strip().casefold() in (i.sku + " " + i.product_name).casefold()
            and (state == "全部" or _severity(i) == state)
        ]
        if items:
            with st.container(horizontal=True, vertical_alignment="bottom"):
                skus = [i.sku for i in filtered]
                if skus and st.session_state.get("stock_sku") not in skus:
                    st.session_state["stock_sku"] = skus[0]
                names = {
                    i.sku: f"{i.product_name} · {i.sku}" if i.product_name else i.sku
                    for i in filtered
                }
                sku = st.selectbox(
                    "计算商品",
                    skus,
                    format_func=names.__getitem__,
                    key="stock_sku",
                    placeholder="没有匹配的商品",
                )
                item = next((i for i in filtered if i.sku == sku), None)
                with st.form("supply", border=False, enter_to_submit=False, width="content"):
                    calculate = st.form_submit_button(
                        "计算补货计划",
                        type="primary",
                        icon=":material/calculate:",
                        disabled=item is None,
                    )
            if calculate and item:
                st.session_state["stock_plan"] = item
                remember("已核对补货计划", attention=bool(item.stop_reason))
        else:
            st.info("暂无可用的库存快照，请核对数据源后重试。")
    if items:
        previous = st.session_state.get("stock_plan")
        if previous and previous != item:
            st.warning(f"{previous.sku} 的上次测算已过期，请重新计算后再带入采购表单。")
            _stock_result(previous, False)
        elif item and (item.stop_reason or previous == item):
            _stock_result(item, run)
        _stock_list(filtered, item)
    st.button(
        "查看采购分析",
        icon=":material/history:",
        on_click=go,
        args=(SUPPLY, "采购分析"),
    )


def _draft(client: WorkbenchApiClient) -> None:
    with panel("draft_request", "独立提交单品补货草稿（单 SKU）", "按商品规则计算，可能进入审批"):
        st.warning("这里单独记录补货请求。需要创建采购计划时，请在「补货计划」测算并带入采购表单。")
        with st.form("replenishment_draft", border=False, enter_to_submit=False):
            sku = st.text_input("SKU", placeholder="请输入商品编号", key="replenish_sku").strip()
            submit = st.form_submit_button("提交补货草稿", type="primary")
        if not submit:
            return
        if not sku:
            st.warning("请填写商品编号。")
            return
        with st.spinner("正在提交单品补货草稿..."):
            plan = client.supply_chain_replenish(sku)
        covered = plan.get("open_purchase_qty") and not plan["suggested_qty"]
        if covered and not plan["stop_reason"]:
            st.info("已有采购单覆盖当前缺口，未新增草稿或审批。")
        else:
            remember(
                "已提交补货请求", attention=bool(plan["stop_reason"] or plan["requires_approval"])
            )
        if plan["stop_reason"]:
            st.warning("已停止 · " + option(plan["stop_reason"]))
            return
        st.html(
            facts(
                [
                    ("商品", plan["sku"]),
                    ("测算日期", plan["as_of"]),
                    ("净缺口", plan["net_gap"]),
                    ("采购中", plan.get("open_purchase_qty", 0)),
                    ("建议补货量", plan["suggested_qty"]),
                    ("需要审批", "是" if plan["requires_approval"] else "否"),
                ]
            )
        )


def _amount(value: dict[str, Any]) -> str:
    return f"{value['currency']} {Decimal(value['cents']).scaleb(-2):,.2f}"


def _missing_detail(detail: str) -> str:
    sku, sep, gaps = detail.partition(": cannot assess profit, arrival or quantity; supply ")
    if not sep:
        return detail
    fields = {
        "unit_profit": "单位利润",
        "lead_time_days": "交期",
        "gross_margin_rate": "毛利率",
        "daily_sales": "日均销量",
        "available_qty": "可用库存",
        "unit_cost": "采购单价",
        "moq": "起订量",
        "carton_qty": "箱规",
    }
    required = "、".join(fields.get(field, field) for field in gaps.split(", "))
    return f"{sku} 未纳入本次规划。请补充{required}，再测算利润、到货日与采购量。"


def _validation_issue(issue: dict[str, Any]) -> str:
    details = {
        "budget_exceeded": "合计或整箱取整后超出预算",
        "carton_violation": "未满足整箱要求",
        "moq_violation": "低于起订量",
        "minimum_batch_unaffordable": "预算无法覆盖最小采购批次",
        "supplier_noncompliant": "供应商未通过合规筛选",
        "invalid_lead_time": "交期为负",
        "duplicate_sku": "存在重复库存快照",
        "invalid_cost": "采购单价须大于零",
        "invalid_input": "库存、销量或安全期存在负值",
        "invalid_date": "日期超出范围",
        "invalid_allocation": "商品或分配数量无效",
        "open_purchase_conflict": "原建议超过扣除采购中数量后的需求",
    }
    detail = details.get(issue["code"], issue["message"])
    if issue["code"] in {"carton_violation", "moq_violation", "minimum_batch_unaffordable"}:
        value = (
            issue["message"]
            .replace("MOQ", "起订量")
            .replace("Carton", "箱规")
            .replace(", carton", "，箱规")
            .removesuffix(" exceed budget")
        )
        detail += f"（{value}）"
    return f"{issue['sku_key']}　{detail}" if issue.get("sku_key") else detail


def _compare(client: WorkbenchApiClient, result: dict[str, Any]) -> None:
    goal = result["goal"]
    budget = goal["budget_limit"]
    recommended = result["recommended_plan_id"]
    plans = result["plans"]
    if goal["clarification_questions"]:
        st.info(" ".join(goal["clarification_questions"]))
        return
    for detail in result["missing_data_details"]:
        st.warning(_missing_detail(detail))
    if result["status"] == "infeasible":
        st.warning("没有可行采购方案。请核对以下约束后调整条件。")
        for plan in plans:
            for issue in plan["validation_issues"]:
                st.text(_validation_issue(issue))
        return
    if not plans:
        st.info("没有资料完整的商品，暂未生成方案。")
        return
    priority = {
        "high_profit": "高利润优先",
        "low_stockout_risk": "低缺货风险优先",
        "balanced": "兼顾利润和缺货风险",
    }.get(goal["priority"], "采购目标")
    with (
        panel("plan_summary"),
        st.container(horizontal=True, vertical_alignment="center"),
    ):
        st.html(
            summary(
                f"未来 {goal['horizon_days']} 天采购规划",
                f"{priority}　按{option(goal['profit_metric'])}规划",
                [
                    ("预算上限", _amount(budget) if budget else None),
                    ("已执行订单", result["executed_orders"]),
                ],
            )
        )
        st.button(
            "调整条件",
            icon=":material/tune:",
            on_click=st.session_state.update,
            args=({"purchase_editing": True},),
        )
    if result["investigations"]:
        with panel("spikes", "销量异常调查", "仅按已核实且有来源的证据调整假设"):
            for record in result["investigations"]:
                source = record["evidence_source"]
                if not record["verified"] or not source.strip():
                    st.text(f"{record['sku_key']} 销量突增，原因尚未核实。")
                else:
                    finding = record["finding"]
                    if finding == "promo_ending_soon":
                        finding = "促销即将结束，已比较近期销量延续与促销后回落两种假设"
                    st.text(
                        f"{record['sku_key']} 已核实 · {finding}。"
                        f"依据为{'促销日历' if source == 'campaign_calendar' else source}。"
                    )
    ids = [p["plan_id"] for p in plans]
    selected = st.session_state.get("plan_choice")
    if selected not in ids:
        selected = recommended if recommended in ids else ids[0]
    with st.container(key="jc_candidates", horizontal=True):
        for index, plan in enumerate(plans):
            name = plan["plan_id"]
            marker = (
                "推荐"
                if name == recommended
                else "可选"
                if plan["validation_passed"]
                else "未通过校验"
            )
            with panel(f"choice_{index}"):
                if st.button(
                    f"方案 {chr(65 + index)}　{view_plans.plan_name(plan)}",
                    key=f"plan_pick_{index}",
                    icon=":material/radio_button_checked:"
                    if name == selected
                    else ":material/radio_button_unchecked:",
                    type="tertiary",
                    width="stretch",
                    on_click=st.session_state.update,
                    args=({"plan_choice": name},),
                ):
                    selected = name
                ratio = (
                    Decimal(plan["total_cost"]["cents"]) / budget["cents"]
                    if budget and budget["cents"]
                    else None
                )
                selected_class = " is-selected" if name == selected else ""
                st.html(
                    f'<div class="jc-candidate{selected_class}"><b>'
                    f"{escape(_amount(plan['total_cost']))}</b><span>{marker}</span></div>"
                )
                if ratio is not None:
                    st.progress(max(0.0, min(1.0, float(ratio))))
                stockouts = sum(bool(row["estimated_stockout_date"]) for row in plan["lines"])
                st.html(
                    facts(
                        [
                            ("预算占用", f"{ratio:.2%}" if ratio is not None else None),
                            ("剩余预算", _amount(plan["remaining_budget"])),
                            ("保障利润", _amount(plan["total_protected_profit"])),
                            ("预计缺货商品", f"{stockouts} 款"),
                            ("延后采购", f"{sum(row['deferred_qty'] for row in plan['lines'])} 件"),
                        ]
                    )
                )
    chosen = plans[ids.index(selected)]
    if recommended in ids:
        winner = plans[ids.index(recommended)]
        st.caption(
            f"推荐方案 {chr(65 + ids.index(recommended))}（{view_plans.plan_name(winner)}）。"
            f"按{priority}比较同一销量假设下的可保障利润与缺货风险，条件相同时选择低成本方案。"
        )
    with panel("order_lines", view_plans.plan_name(chosen) + "　采购明细", "仅作规划，未下单"):
        if not chosen["validation_passed"]:
            st.error("当前方案没有通过约束校验，不能导出。")
            return
        if chosen["replan_rounds"]:
            reasons = "、".join(_validation_issue(issue) for issue in chosen["validation_issues"])
            st.caption(
                f"已重新规划 {chosen['replan_rounds']} 次并通过校验。"
                + (f"原方案问题为{reasons}。" if reasons else "")
            )
        columns = [
            "商品 / SKU",
            "供应商",
            "采购中",
            "采购数量",
            "下单日",
            "到货日",
            "采购金额",
            "保障利润",
            "延后采购量",
            "预计缺货日",
        ]
        rows = [
            (
                line["sku_key"],
                line["supplier_id"],
                line.get("open_purchase_qty", 0),
                line["order_qty"],
                line["order_date"] if line["order_qty"] else None,
                line["expected_arrival_date"] if line["order_qty"] else None,
                _amount(line["line_cost"]),
                _amount(line["expected_profit"]),
                line["deferred_qty"],
                line["estimated_stockout_date"],
            )
            for line in chosen["lines"]
        ]
        if rows:
            if any(line.get("open_purchase_qty") for line in chosen["lines"]):
                st.caption("采购数量已扣除采购中的批次。待审批数量不计入可售库存和确认在途。")
            st.html(grid(columns, rows, products=True))
            download(
                "导出方案",
                "采购方案.csv",
                [*columns, "方案", "剩余预算", "执行状态"],
                [
                    (
                        *row,
                        view_plans.plan_name(chosen),
                        _amount(chosen["remaining_budget"]),
                        "仅规划，未下单",
                    )
                    for row in rows
                ],
            )
        if chosen["deferred_skus"]:
            st.warning("仍有采购缺口的商品　" + "、".join(chosen["deferred_skus"]))
        if any(line["estimated_stockout_date"] for line in chosen["lines"]):
            st.caption("已安排采购的商品在到货前仍可能缺货。请结合预计缺货日和到货日核对。")
        with st.expander("查看计算依据与原始记录"):
            st.html(
                grid(
                    ["商品", "原可售天数", "补货后可售天数", "数据更新时间"],
                    [
                        (
                            line["sku_key"],
                            line["days_of_cover_before"],
                            line["days_of_cover_after"],
                            line["evidence"][0] if line["evidence"] else None,
                        )
                        for line in chosen["lines"]
                    ],
                )
            )
            for line in chosen["lines"]:
                if line["evidence"]:
                    st.text(line["sku_key"] + "　" + "　".join(line["evidence"][1:]))
            st.caption("服务端推荐依据（金额以分计）")
            st.text(result["recommendation_reason"])
            for risk in chosen["uncovered_risk_summary"]:
                st.text(risk)
    view_plans.save_smart(
        client,
        result,
        chosen,
        f"方案 {chr(65 + ids.index(selected))} · {view_plans.plan_name(chosen)}",
    )


def _scenario_name(value: str) -> str:
    if not value:
        return "按采购目标规划"
    if value == "sales_spike_unverified":
        return "销量突增，原因待核实"
    return option(value)


def _fill_scenario(scenario: str) -> None:
    amount = _SCENARIO_BUDGETS.get(scenario, "10万")
    st.session_state["purchase_goal"] = f"未来30天 预算{amount}元 高利润 单位贡献利润"
    st.session_state["purchase_currency"] = ""
    st.session_state["purchase_metric"] = ""


def _procurement_v2(client: WorkbenchApiClient) -> None:
    latest = st.session_state.get("purchase_preview")
    planned = isinstance(latest, dict) and latest.get("status") == "planned"
    if isinstance(latest, dict) and planned:
        if not st.session_state.get("purchase_editing"):
            _compare(client, latest)
            return
        st.button(
            "返回已有方案",
            icon=":material/arrow_back:",
            on_click=st.session_state.update,
            args=({"purchase_editing": False},),
        )
    previous = st.session_state.get("purchase_inputs")
    inputs = previous if isinstance(previous, dict) else {}
    currencies = ["", "CNY", "USD"]
    metrics = ["", "unit_contribution_margin", "gross_margin_rate"]
    with panel("goal", "采购目标", "规划使用示例数据，不会创建订单或付款"):
        with st.container(horizontal=True, vertical_alignment="bottom"):
            scenario = st.selectbox(
                "模拟场景（可选）",
                _SCENARIOS,
                index=_SCENARIOS.index(inputs.get("scenario", "")),
                format_func=_scenario_name,
                key="purchase_scenario",
            )
            if scenario:
                st.button(
                    "填入场景示例",
                    on_click=_fill_scenario,
                    args=(scenario,),
                    help="将替换当前目标和币种、利润指标选项，不会自动提交。",
                )
        if scenario in _SCENARIO_BUDGETS:
            st.caption(
                f"建议用 30 天、人民币 {_SCENARIO_BUDGETS[scenario]} 元复现此场景。"
                "实际规划以填写的目标为准。"
            )
        with st.form("procurement_v2", border=False):
            query = st.text_area(
                "采购目标",
                value=inputs.get("query", _EXAMPLE if client.offline else ""),
                height=74,
                placeholder=_EXAMPLE,
                key="purchase_goal",
            )
            with st.container(horizontal=True, vertical_alignment="bottom"):
                currency = st.selectbox(
                    "预算币种（可选）",
                    currencies,
                    index=currencies.index(inputs.get("currency", "")),
                    format_func=lambda v: v or "按采购目标确定",
                    key="purchase_currency",
                )
                metric = st.selectbox(
                    "利润指标（可选）",
                    metrics,
                    index=metrics.index(inputs.get("metric", "")),
                    format_func=lambda v: option(v) if v else "按采购目标确定",
                    key="purchase_metric",
                )
                submitted = st.form_submit_button(
                    "生成采购方案", type="primary", icon=":material/auto_awesome:"
                )
    if submitted:
        if not query.strip():
            st.warning("请输入采购目标。")
            return
        try:
            with st.status("正在测算多商品预算方案...", expanded=False):
                result = client.procurement_v2_plan(
                    query.strip(),
                    scenario_id=scenario or None,
                    budget_currency=currency or None,
                    profit_metric=metric or None,
                )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 422:
                raise
            st.warning("无法生成方案。请核对采购条件及预算币种，跨币种测算需要有效汇率。")
            return
        st.session_state["purchase_preview"] = result
        st.session_state["purchase_inputs"] = {
            "query": query.strip(),
            "scenario": scenario,
            "currency": currency,
            "metric": metric,
        }
        st.session_state["purchase_editing"] = False
        st.session_state.pop("plan_choice", None)
        status = result["status"]
        event = {
            "planned": "已完成采购规划",
            "needs_clarification": "采购条件待确认",
            "incomplete_data": "采购资料待补充",
            "infeasible": "采购约束冲突",
        }.get(status, "采购规划待核对")
        remember(event, attention=status != "planned" or bool(result["missing_data_details"]))
        if status == "planned":
            st.rerun()
    latest = st.session_state.get("purchase_preview")
    if planned and not submitted:
        st.caption("修改条件后请重新生成方案。返回已有方案会放弃本次修改。")
    elif isinstance(latest, dict) and (submitted or inputs.get("scenario") == scenario):
        _compare(client, latest)
    else:
        st.html(
            '<div class="jc-notice">请提供采购周期、预算金额与币种、利润指标。'
            "生成后可比较方案和核查剩余缺口。</div>"
        )


def _ticket_type(run: s.SupplyChainRunResponse) -> str:
    return "采购单" if run.po_id else "补货草稿"


def _ticket_risk(run: s.SupplyChainRunResponse) -> str:
    return (
        option(run.approval_policy.risk_level.value) + "风险" if run.approval_policy else "未评估"
    )


def _ticket_amount(run: s.SupplyChainRunResponse) -> str:
    if run.po_id and run.supplier_unit_price and run.suggested_qty is not None:
        return _quoted(run.supplier_unit_price.multiply(run.suggested_qty))
    if not run.po_id and run.draft_amount:
        return _quoted(run.draft_amount)
    return "—"


@st.dialog("采购审批意见")
def _decision_dialog(
    client: WorkbenchApiClient,
    item: s.PendingPurchase,
    decision: Literal["approve", "reject"],
) -> None:
    run = item.run
    ticket = run.approval_id
    if not ticket:
        return
    reject = decision == "reject"
    label = "驳回" if reject else "批准"
    st.text(f"{label}{_ticket_type(run)}　·　{run.sku_key}")
    st.html(
        facts(
            [
                ("审批编号", ticket),
                ("采购单" if run.po_id else "运行编号", run.po_id or run.run_id),
                ("供应商", run.selected_supplier_id),
                ("采购数量", run.suggested_qty),
                (
                    "单价",
                    _quoted(run.supplier_unit_price)
                    if run.po_id and run.supplier_unit_price
                    else None,
                ),
                ("审批金额", _ticket_amount(run)),
                ("业务日", run.as_of),
                (
                    "预计到货",
                    run.as_of + timedelta(days=run.supplier_lead_time_days)
                    if run.po_id and run.supplier_lead_time_days is not None
                    else None,
                ),
                ("所需审批人", "、".join(item.required_approvers)),
                ("已审批", "、".join(item.approvals_received) or "—"),
            ]
        )
    )
    copy_field("审批编号", ticket)
    copy_field("运行编号", run.run_id)
    _run_notice(run.model_dump(mode="json"))
    with st.form(f"decision_{decision}_{ticket}", border=False, enter_to_submit=False):
        reason = st.text_area(
            "审批意见",
            placeholder="请填写驳回原因" if reject else "填写审批说明（选填）",
            max_chars=500,
            key=f"comment_{decision}_{ticket}",
        ).strip()
        with st.container(horizontal=True):
            confirm = st.form_submit_button("确认" + label, type="primary")
            if st.form_submit_button("取消"):
                st.rerun()
    if not confirm:
        return
    if reject and not reason:
        st.warning("请填写驳回原因。")
        return
    try:
        result = client.approve_or_reject(ticket, decision, reason)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in (401, 403, 404, 409):
            st.session_state["approval_stale"] = "审批状态或权限已变化，请核对当前待办。"
            st.rerun()
        st.warning("未能确认审批结果，请先核对最新待办。")
        return
    except httpx.RequestError:
        st.warning("连接中断，请先核对最新待办，避免重复提交。")
        return
    message = (
        "已记录批准意见，仍需其他审批人处理。"
        if result["state"] == "pending"
        else "已" + label + _ticket_type(run) + "。"
    )
    remember(message)
    st.session_state["approval_notice"] = message
    st.rerun()


def _ticket_row(client: WorkbenchApiClient, item: s.PendingPurchase) -> None:
    run = item.run
    ticket = run.approval_id
    risk = _ticket_risk(run)
    tone = {"高风险": "alert", "中风险": "warn"}.get(risk, "")
    done = len(item.approvals_received)
    total = len(item.required_approvers)
    qty = f"{run.suggested_qty} 件" if run.suggested_qty is not None else "—"
    with st.container(key=f"jc_ticket_{ticket}"):
        left, right = st.columns([5, 1.55], vertical_alignment="center")
        left.html(
            '<div class="jc-ticket">'
            f"<div><b>{escape(run.sku_key)}</b>"
            f"<span>{_ticket_type(run)} · {escape(ticket or '')}</span></div>"
            f"<div><b>{escape(run.selected_supplier_id or '—')}</b>"
            f"<span>{run.as_of} · {qty}</span></div>"
            f"<div><b>{_ticket_amount(run)}</b><span>已审批 {done} / {total}</span></div>"
            f'<span class="jc-tag {tone}">{escape(risk)}</span></div>'
        )
        with right.container(horizontal=True, horizontal_alignment="right"):
            if st.button("批准", key=f"approve-{ticket}", type="primary"):
                _decision_dialog(client, item, "approve")
            if st.button("驳回", key=f"reject-{ticket}"):
                _decision_dialog(client, item, "reject")


def _approvals(client: WorkbenchApiClient, grants: set[str]) -> None:
    if "approval:decide" not in grants:
        return
    with panel("decide", "我的待审批采购"):
        if stale := st.session_state.pop("approval_stale", None):
            st.warning(stale)
        if notice := st.session_state.pop("approval_notice", None):
            notify(notice)
        try:
            pending = client.pending_purchases()
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in (403, 404):
                raise
            st.warning("待办暂不可用，请核对审批权限与服务版本。")
            return
        a, b, c, d, e = st.columns([2.2, 1.1, 1.1, 1.65, 0.7], vertical_alignment="bottom")
        keyword = (
            a.text_input(
                "搜索待办",
                placeholder="SKU、供应商、单号",
                icon=":material/search:",
                key="approvals_keyword",
            )
            .strip()
            .casefold()
        )
        category = b.selectbox("单据类型", ["全部", "采购单", "补货草稿"], key="approvals_type")
        risk = c.selectbox(
            "风险等级", ["全部", "高风险", "中风险", "低风险", "未评估"], key="approvals_risk"
        )
        with d:
            span = date_span("approvals", "业务日期")
        e.button("重置", key="approvals_reset", on_click=clear_filters, args=("approvals",))
        matches = [
            item
            for item in pending
            if (run := item.run).approval_id
            and category in ("全部", _ticket_type(run))
            and risk in ("全部", _ticket_risk(run))
            and in_span(run.as_of, span)
            and keyword
            in " ".join(
                (
                    run.sku_key,
                    run.selected_supplier_id or "",
                    run.po_id or "",
                    run.approval_id,
                    run.run_id,
                )
            ).casefold()
        ]
        rows = paginate(matches, "approvals", (keyword, category, risk, span))
        for item in rows:
            _ticket_row(client, item)
        if not rows:
            st.caption(
                "没有匹配的待办，请调整查询条件。" if pending else "当前没有分配给你的待审批采购。"
            )


def _audit_log(client: WorkbenchApiClient) -> None:
    records = client.supply_chain_audit_dashboard()["records"]
    if not isinstance(records, list) or not records:
        st.caption("尚未找到对应的采购记录。")
        return
    st.html(
        grid(
            ["记录时间", "业务动作", "审批编号", "风险", "策略判定", "策略版本"],
            [
                (
                    (r.get("created_at") or "")[:19].replace("T", " "),
                    option(r["action_type"]),
                    r.get("approval_id"),
                    option(r["risk_level"]),
                    option(r["outcome"]),
                    r["policy_version"],
                )
                for r in records
            ],
        )
    )
    st.caption("策略判定反映动作发起时的审批要求，实际执行结果请查看采购状态。")


class _PurchaseFilters(s.AuditDashboardRequest):
    action_type: Literal[ActionType.DRAFT, ActionType.PURCHASE_ORDER] | None = None


def _audit(client: WorkbenchApiClient) -> None:
    stock_analysis(stock(client))
    suggested = view_plans.analysis_view(client)
    with st.expander("审批与策略记录"):
        _audit_log(client)
        dashboard = operation("审计看板", _PurchaseFilters, client.supply_chain_audit_dashboard)
        if isinstance(dashboard, dict):
            st.plotly_chart(build_supply_audit_chart(dashboard), theme=None)
    with st.expander("决策解释"):
        ref = st.text_input(
            "解释运行编号",
            value=suggested,
            placeholder="留空解释默认场景",
        )
        if st.button("决策解释"):
            result = client.supply_chain_explain(ref.strip() or None)
            if run_id := result.get("run_id") or ref.strip():
                copy_field("运行编号", str(run_id))
            subjects = {
                "replenishment": "库存补货",
                "purchase_plan": "采购计划",
                "run_checkpoint": "采购进度",
            }
            subject = result.get("subject_type")
            subject_label = subjects.get(subject, subject) if isinstance(subject, str) else None
            fields = {
                "sku": "商品",
                "cargo_value": "货值",
                "total": "采购总额",
                "used_fallback": "使用备用解释",
                "fallback_reason": "回退原因",
            }
            details = [
                (label, display(key, result[key]))
                for key, label in fields.items()
                if result.get(key) is not None
            ]
            st.html(facts([("决策类型", subject_label), *details]))
            st.text(display("summary", result["summary"]))
            if evidence := result.get("grounded_facts"):
                st.caption("已核实事实")
                st.text(display("grounded_facts", evidence))


def _sync_legacy_section() -> None:
    selected = st.session_state.get("supply_ops_selection")
    for section, label in view_plans.OPERATIONS.items():
        if label == selected:
            go(SUPPLY, section)
            return


def _operations(client: WorkbenchApiClient, grants: set[str], section: str, run: bool) -> None:
    tabs = view_plans.OPERATIONS
    if not run and "supply_chain:view" not in grants:
        return
    allowed = [title for legacy, title in tabs.items() if run or legacy in ("采购计划", "采购状态")]
    key = "supply_ops_selection"
    target = st.session_state.pop("supply_ops_tab", None)
    legacy = section in tabs
    if legacy and tabs[section] not in allowed:
        return
    current = tabs[section] if legacy else tabs.get(target, target)
    if current not in allowed:
        current = st.session_state.get(key)
    if current not in allowed:
        current = allowed[0]
    if st.session_state.get(key) != current:
        st.session_state[key] = current
    selected = (
        st.segmented_control(
            "采购作业", allowed, key=key, on_change=_sync_legacy_section if legacy else None
        )
        or current
    )
    if selected not in allowed:
        return
    if selected == "计划编制":
        view_plans.plans_view(client, run)
    elif selected == "待执行与撤回":
        view_plans.execute_view(client)
    elif selected == "在途与到货":
        view_plans.status_view(client, grants)
    elif selected == "补货草稿":
        _draft(client)


def supply(client: WorkbenchApiClient, grants: set[str]) -> None:
    section = active_section()
    run = bool(grants & {"supply_chain:plan", "supply_chain:buy"})
    if section == "采购作业" or section in view_plans.OPERATIONS:
        _operations(client, grants, section, run)
        return
    if section not in sections(SUPPLY, grants):
        return
    if section == "补货计划":
        can_view = "supply_chain:view" in grants
        can_plan = "supply_chain:plan" in grants
        modes = ["单品库存补货", "预算方案规划（V2）"]
        if can_view and can_plan:
            mode = st.segmented_control("补货方式", modes, default=modes[0], key="stock_mode")
        else:
            mode = modes[1] if can_plan else modes[0]
            if can_plan or can_view:
                st.caption(mode)
        if can_plan and mode == modes[1]:
            _procurement_v2(client)
        elif can_view:
            _plan(client, run)
    elif section == "采购审批":
        _approvals(client, grants)
    elif section == "采购分析":
        _audit(client)
