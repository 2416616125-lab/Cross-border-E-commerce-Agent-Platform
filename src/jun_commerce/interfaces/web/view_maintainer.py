import streamlit as st

from jun_commerce.interfaces.api import schemas as s
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.app import operation


def maintainer(client: WorkbenchApiClient) -> None:
    overview, policy = st.tabs(["系统运行监控与健康总览", "供应链策略治理"])
    with overview:
        st.json(client.maintainer_overview())
        health = client.health()
        st.metric("服务状态", health["status"])
        st.metric("工具总数", health["tools_count"])
        module = st.selectbox("模块筛选", ["全部", *health["modules"]])
        st.dataframe(
            client.list_tools(None if module == "全部" else module)["tools"], hide_index=True
        )
    with policy:
        operation("设置自主级别", s.AutonomyRequest, client.supply_chain_autonomy)
        operation("多版本复算", s.PolicyReplayRequest, client.supply_chain_policy_replay)
        with st.form("rollback"):
            version = st.text_input("目标策略版本")
            if st.form_submit_button("回滚策略"):
                st.json(client.supply_chain_policy_rollback(version))
