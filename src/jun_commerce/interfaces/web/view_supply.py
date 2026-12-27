import streamlit as st

from jun_commerce.interfaces.api import schemas as s
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.app import operation
from jun_commerce.interfaces.web.charts import build_supply_audit_chart


def _plan(client: WorkbenchApiClient) -> None:
    with st.form("supply"):
        sku = st.text_input("SKU", placeholder="留空使用主金样")
        calculate = st.form_submit_button("计算补货计划")
    if calculate:
        plan = client.supply_chain_replenish(sku.strip() or None)
        st.caption(f"{plan['sku']} · {plan['as_of']} · {plan['status']}")
        if plan["stop_reason"]:
            st.warning(f"停止原因 · {plan['stop_reason']}")
        a, b, c = st.columns(3)
        a.metric("净缺口", plan["net_gap"])
        b.metric("建议补货量", plan["suggested_qty"])
        c.metric("需要审批", "是" if plan["requires_approval"] else "否")


def _ledger(client: WorkbenchApiClient) -> None:
    st.subheader("控制面动作账本")
    ledger = client.audit_ledger()
    if ledger:
        st.dataframe(ledger, hide_index=True)
    else:
        st.info("暂无动作记录。")


def _procurement_v2(client: WorkbenchApiClient) -> None:
    with st.form("procurement_v2"):
        query = st.text_area(
            "采购目标",
            placeholder=(
                "帮我检查未来 30 天的库存风险，采购预算控制在 10 万人民币以内，"
                "优先保障高利润商品，给我一个采购方案。"
            ),
        )
        scenario = st.selectbox(
            "模拟场景（可选）",
            [
                "",
                "budget_insufficient",
                "sales_spike_promo",
                "constraint_conflict_replan",
                "constraint_conflict_infeasible",
                "missing_data_mixed",
                "missing_data_all",
            ],
        )
        left, right = st.columns(2)
        currency = left.selectbox("预算币种（可选）", ["", "CNY", "USD"])
        metric = right.selectbox(
            "利润指标（可选）", ["", "unit_contribution_margin", "gross_margin_rate"]
        )
        if not st.form_submit_button("生成 V2 采购方案"):
            return
    if not query.strip():
        st.warning("请输入采购目标")
        return
    result = client.procurement_v2_plan(
        query.strip(),
        scenario_id=scenario or None,
        budget_currency=currency or None,
        profit_metric=metric or None,
    )
    goal = result["goal"]
    st.subheader(f"规划状态 · {result['status']}")
    st.caption(
        f"预算币种 · {goal['budget_currency'] or '待确认'}"
        f"　利润指标 · {goal['profit_metric'] or '待确认'}"
    )
    st.metric("已执行订单（executed_orders）", result["executed_orders"])
    for question in goal["clarification_questions"]:
        st.info(question)
    for detail in result["missing_data_details"]:
        st.warning(detail)
    recommended = result["recommended_plan_id"]
    if recommended:
        st.subheader(f"推荐方案 · {recommended}")
    st.write(result["recommendation_reason"])
    plans = result["plans"]
    if plans:
        st.subheader("方案对比")
        st.dataframe(
            [
                {
                    "方案": plan["plan_id"],
                    "采购金额（分）": plan["total_cost"]["cents"],
                    "预算余额（分）": plan["remaining_budget"]["cents"],
                    "保障利润（分）": plan["total_protected_profit"]["cents"],
                    "通过校验": plan["validation_passed"],
                }
                for plan in plans
            ],
            hide_index=True,
        )
        for plan in plans:
            with st.expander(
                plan["plan_id"], expanded=plan["plan_id"] == recommended or not recommended
            ):
                st.write(plan["tradeoff_note"])
                if plan["lines"]:
                    st.dataframe(plan["lines"], hide_index=True)
                for risk in plan["uncovered_risk_summary"]:
                    st.warning(risk)
                for issue in plan["validation_issues"]:
                    st.write(issue["message"])
    if result["investigations"]:
        st.subheader("销量异常调查")
        st.dataframe(result["investigations"], hide_index=True)
    st.caption(result["next_step_note"])


def supply(client: WorkbenchApiClient, grants: set[str]) -> None:
    run = bool(grants & {"supply_chain:plan", "supply_chain:buy"})
    view = "supply_chain:view" in grants
    decide = "approval:decide" in grants
    titles = ["补货计算与动作账本", "运行与分级审批闭环", "审计看板与决策解释", "V2 智能采购规划"]
    visible = [
        title
        for title, allowed in zip(
            titles, (run or view, run or decide, view, "supply_chain:plan" in grants), strict=True
        )
        if allowed
    ]
    for title, tab in zip(visible, st.tabs(visible), strict=True):
        with tab:
            if title == titles[0]:
                if run:
                    _plan(client)
                if view:
                    _ledger(client)
            elif title == titles[1]:
                if run:
                    with st.form("run"):
                        sku = st.text_input("运行 SKU")
                        key = st.text_input("幂等键", help="重试同一采购时沿用原键")
                        if st.form_submit_button("启动运行"):
                            if not key.strip():
                                st.warning("请输入幂等键")
                            else:
                                st.json(client.supply_chain_run(sku or None, idempotency_key=key))
                if decide:
                    with st.form("decide"):
                        approval = st.text_input("审批编号")
                        decision = st.radio("审批意见", ["reject", "approve"])
                        reason = st.text_input("理由")
                        if st.form_submit_button("提交审批意见"):
                            st.json(client.approve_or_reject(approval, decision, reason))
                if "supply_chain:plan" in grants:
                    with st.form("resume"):
                        run_id = st.text_input("运行编号")
                        if st.form_submit_button("恢复运行"):
                            st.json(client.supply_chain_resume(run_id))
            elif title == titles[3]:
                _procurement_v2(client)
            else:
                dashboard = operation(
                    "审计看板", s.AuditDashboardRequest, client.supply_chain_audit_dashboard
                )
                if isinstance(dashboard, dict):
                    st.plotly_chart(build_supply_audit_chart(dashboard))
                ref = st.text_input("解释运行编号", placeholder="留空解释默认场景")
                if st.button("决策解释"):
                    st.json(client.supply_chain_explain(ref or None))
