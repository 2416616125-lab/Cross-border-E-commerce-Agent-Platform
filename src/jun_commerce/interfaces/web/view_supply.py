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


def supply(client: WorkbenchApiClient, grants: set[str]) -> None:
    run = bool(grants & {"supply_chain:plan", "supply_chain:buy"})
    view = "supply_chain:view" in grants
    decide = "approval:decide" in grants
    titles = ["补货计算与动作账本", "运行与分级审批闭环", "审计看板与决策解释"]
    visible = [
        title
        for title, allowed in zip(titles, (run or view, run or decide, view), strict=True)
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
            else:
                dashboard = operation(
                    "审计看板", s.AuditDashboardRequest, client.supply_chain_audit_dashboard
                )
                if isinstance(dashboard, dict):
                    st.plotly_chart(build_supply_audit_chart(dashboard))
                ref = st.text_input("解释运行编号", placeholder="留空解释默认场景")
                if st.button("决策解释"):
                    st.json(client.supply_chain_explain(ref or None))
