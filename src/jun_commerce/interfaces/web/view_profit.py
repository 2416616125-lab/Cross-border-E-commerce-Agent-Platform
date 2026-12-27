import streamlit as st

from jun_commerce.interfaces.api import schemas as s
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.app import operation
from jun_commerce.interfaces.web.charts import (
    build_profit_bridge_waterfall,
    build_profit_sensitivity_chart,
)


def _bridge(client: WorkbenchApiClient) -> None:
    with st.form("order"):
        order = st.text_input("订单号", value="P1")
        st.form_submit_button("查询利润桥")
    bridge = client.profit_bridge(order.strip() or None)
    st.caption(
        f"{bridge['order_no']} · {bridge['currency']} · {bridge['caliber_version']} · "
        f"业务日 {bridge['business_date']} · 截至 {bridge['as_of']}"
    )
    for note in (bridge["stop_reason"], bridge["note"]):
        if note:
            st.warning(note)
    a, b, c = st.columns(3)
    a.metric("净实收", bridge["net_sales"])
    b.metric("贡献利润", bridge["contribution_profit"] or "N/A")
    c.metric("贡献率", bridge["contribution_rate_display"] or "N/A")
    st.plotly_chart(build_profit_bridge_waterfall(bridge))
    st.subheader("扣费范围表")
    st.dataframe(bridge["deduction_scope"]["items"], hide_index=True)


def profit(client: WorkbenchApiClient) -> None:
    single, multi, dispute, refresh = st.tabs(
        ["单单利润桥与扣费范围表", "多 SKU 汇总与敏感性分析", "费用争议预审", "月末回刷与归因解释"]
    )
    with single:
        _bridge(client)
    with multi:
        operation(
            "多 SKU 汇总",
            s.MultiSkuProfitRequest,
            client.profit_multi_sku,
            {"order_nos": ["P1", "P2"]},
        )
        rows = operation("敏感性分析", s.SensitivityRequest, client.profit_sensitivity)
        if isinstance(rows, list) and rows:
            st.plotly_chart(build_profit_sensitivity_chart(rows))
    with dispute:
        operation("争议预审", s.FeeDisputeRequest, client.profit_dispute)
    with refresh:
        operation("月末回刷", s.MonthEndRefreshRequest, client.profit_month_end_refresh)
        operation(
            "归因解释", s.FinancialExplanationRequest, client.profit_explain, {"order_nos": ["P1"]}
        )
        operation("差异假设", s.DiscrepancyHypothesesRequest, client.profit_hypotheses)
