"""Run with streamlit run src/jun_commerce/interfaces/web/app.py."""

from collections.abc import Callable, Mapping
from functools import partial
from hashlib import sha256

import httpx
import streamlit as st

from jun_commerce.interfaces.api.schemas import (
    ProductResearchChatRequest,
    ProductResearchChatResponse,
)
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient, golden_service_key
from jun_commerce.interfaces.web.charts import (
    build_ads_funnel_bar,
    build_competitor_price_chart,
    build_composite_score_radar,
    build_profit_bridge_waterfall,
    build_research_stages_chart,
    build_review_sentiment_chart,
    build_trend_series_chart,
)


def _research_chart(data: object) -> None:
    if not isinstance(data, Mapping):
        return
    if "competitors" in data:
        fig = build_competitor_price_chart(data["competitors"])
    elif "trend_data" in data:
        fig = build_trend_series_chart(data["trend_data"])
    elif "positive_ratio" in data:
        fig = build_review_sentiment_chart(data)
    elif "dimension_scores" in data:
        fig = build_composite_score_radar(data)
    else:
        return
    if fig.data:
        st.plotly_chart(fig)


def _research_chat(client: WorkbenchApiClient, query: str) -> ProductResearchChatResponse:
    # 使用完整响应契约，避免精简的 Chat 类型过滤阶段数据。
    return client._request(
        "/api/v1/product-research/chat",
        ProductResearchChatResponse,
        ProductResearchChatRequest(query=query),
    )


def research(client: WorkbenchApiClient) -> None:
    query = st.chat_input("例如：无线鼠标 完整调研")
    if not query:
        return
    st.chat_message("user").text(query)
    with st.chat_message("assistant"):
        with st.spinner("正在调研…"):
            chat = _research_chat(client, query)
        st.caption(f"{chat.intent} · {chat.mode}")
        stop = chat.early_stop_reason
        if stop:
            st.warning(f"提前停止 · {stop}")
        if stages := chat.pipeline_stage_results:
            labels = {"completed": "完成", "failed": "失败", "skipped": "跳过"}
            st.plotly_chart(
                build_research_stages_chart(
                    [
                        {"stage": row["stage"], "status": labels[str(row["status"])]}
                        for row in stages
                    ]
                )
            )
            for row in stages:
                if row["status"] == "completed" and row["stage"] in (
                    "trend",
                    "competitor",
                    "review",
                    "score",
                ):
                    data = row["data"]
                    if row["stage"] == "review" and isinstance(data, Mapping):
                        data = data.get("analysis", data)
                    _research_chart(data)
        if tool := chat.tool_result:
            st.text(f"来源 {tool['source']} · 置信度 {tool['confidence']}")
            _research_chart(tool.get("data"))
            st.json(tool)
        else:
            st.markdown(chat.report_markdown or chat.answer)


def supply(client: WorkbenchApiClient, *, endpoint: str | None = None) -> None:
    scope = sha256(endpoint.encode()).hexdigest() if endpoint is not None else "local"
    with st.form("supply"):
        sku = st.text_input("SKU", placeholder="留空使用主金样")
        api_key = st.text_input(
            "补货 X-API-Key",
            value="planner-key",
            type="password",
            key=f"supply-credential-{scope}",
            help="演示凭据可选 planner-key、buyer-key 或 viewer-key。",
        )
        calculate = st.form_submit_button("计算补货计划")
    if calculate:
        plan = client.supply_chain_replenish(sku.strip() or None, api_key=api_key)
        st.caption(f"{plan['sku']} · {plan['as_of']} · {plan['status']}")
        if plan["stop_reason"]:
            st.warning(f"停止原因 · {plan['stop_reason']}")
        a, b, c = st.columns(3)
        a.metric("净缺口", plan["net_gap"])
        b.metric("建议补货量", plan["suggested_qty"])
        c.metric("需要审批", "是" if plan["requires_approval"] else "否")
    st.subheader("控制面动作账本")
    ledger = client.audit_ledger()
    if ledger:
        st.dataframe(ledger, hide_index=True)
    else:
        st.info("暂无动作记录。")


def profit(client: WorkbenchApiClient) -> None:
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


def ads(client: WorkbenchApiClient) -> None:
    cases = {
        "加权汇总": None,
        "币种与归因窗口": "acc_035_grouping_and_blocking",
        "零分母": "acc_042_zero_denominators",
    }
    case = st.selectbox("广告场景", list(cases))
    result = client.ads_funnel(cases[case])
    groups = result["groups"]
    st.caption(f"观察截止日 {result['observation_cutoff']} · 零分母指标显示 N/A")
    if result["blocked_records"]:
        st.warning("部分记录已阻断，不参与汇总。")
        st.dataframe(result["blocked_records"], hide_index=True)
    st.plotly_chart(build_ads_funnel_bar(groups))
    st.dataframe(
        [{k: "N/A" if v is None else v for k, v in group.items()} for group in groups],
        hide_index=True,
    )


def service(client: WorkbenchApiClient, *, endpoint: str | None) -> None:
    scope = sha256(endpoint.encode()).hexdigest() if endpoint is not None else "local"
    key = st.text_input(
        "X-API-Key",
        type="password",
        key=f"credential-{scope}",
        help="离线留空使用只读客服角色，远程请填写对应服务端凭据。",
    )
    if not key and endpoint is None:
        key = golden_service_key()
    if not key:
        st.info("请先输入服务端凭据。")
        return
    message = st.text_area("买家消息", key=f"message-{scope}")
    if st.button("检查消息", disabled=not message.strip()):
        result = client.service_inquiry(message, key)
        if result.get("route"):
            st.write(
                "咨询意图",
                result.get("intent") or "本地分流",
                result.get("secondary_intents") or [],
                "处理路径",
                result.get("route"),
                "下一步",
                result.get("next_action"),
            )
        if result["safety_escalated"]:
            st.error("3C 安全告警 · 立即升级至产品安全负责人")
        if result["handoff_required"]:
            st.warning(result["handoff_reason"] or "需要人工转交")
        st.write(
            "消息已隔离",
            bool(result["isolated_message"]),
            "检测到注入",
            result["injection_detected"],
            "规则命中数",
            result["hits_count"],
        )
        st.write("规则冲突", result["rule_conflicts"] or "无")
    query = st.text_input("知识检索", key=f"search-{scope}")
    if st.button("检索规则", disabled=not query.strip()):
        search = client.knowledge_search(query, key)
        st.write("规则冲突", search["rule_conflicts"] or "无")
        st.dataframe(search["hits"], hide_index=True)


def platform(client: WorkbenchApiClient) -> None:
    health = client.health()
    st.caption(
        f"{health['status']} · {len(health['modules'])} 个模块 · {health['tools_count']} 个工具"
    )
    st.json(health["settings"])
    st.dataframe(client.list_tools()["tools"], hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Jun Commerce 工作台", layout="wide")
    st.sidebar.title("Jun Commerce")
    mode = st.sidebar.radio("后端", ["进程内离线金样", "远程 FastAPI"])
    offline = mode == "进程内离线金样"
    url = "" if offline else st.sidebar.text_input("FastAPI URL", "http://127.0.0.1:8000")
    pages: dict[str, Callable[[WorkbenchApiClient], None]] = {
        "选品调研": research,
        "供应链计划与审批审计": partial(supply, endpoint=None if offline else url),
        "利润与对账": profit,
        "广告与经营": ads,
        "客服、退货与合规": partial(service, endpoint=None if offline else url),
        "平台工具与健康自检": platform,
    }
    page = st.sidebar.radio("工作台", list(pages))
    st.title(page)
    try:
        if offline:
            if "local_client" not in st.session_state:
                st.session_state.local_client = WorkbenchApiClient()
            pages[page](st.session_state.local_client)
        else:
            with WorkbenchApiClient(url) as client:
                pages[page](client)
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        st.error("无权限，请检查访问凭据。" if code == 403 else f"请求失败（{code}），请检查参数。")
    except (httpx.HTTPError, httpx.InvalidURL, ValueError):
        st.error("请求未完成，请检查后端地址、输入和服务状态。")


if __name__ == "__main__":
    main()
