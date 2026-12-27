import streamlit as st

from jun_commerce.interfaces.api import schemas as s
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.app import operation
from jun_commerce.interfaces.web.charts import build_returns_four_metrics_chart


def _inquiry(client: WorkbenchApiClient) -> None:
    message = st.text_area("买家消息")
    if st.button("检查消息", disabled=not message.strip()):
        result = client.service_inquiry(message)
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
    query = st.text_input("知识检索")
    if st.button("检索规则", disabled=not query.strip()):
        search = client.knowledge_search(query)
        st.write("规则冲突", search["rule_conflicts"] or "无")
        st.dataframe(search["hits"], hide_index=True)


def service(client: WorkbenchApiClient, grants: set[str]) -> None:
    support = "service:support" in grants
    safety = "service:safety_compliance" in grants
    titles = [
        "买家消息分流与双路知识检索",
        "对客草稿与合规预审",
        "退货归因与尺码诊断",
        "隐私、历史版本、多语言与效能审计",
    ]
    if not (support or safety):
        return
    if not safety:
        titles[1] = "对客草稿"
        titles[3] = "隐私与多语言"
    visible = titles if support else ["合规预审", "历史版本与效能审计"]
    for title, tab in zip(visible, st.tabs(visible), strict=True):
        with tab:
            if title == titles[0]:
                _inquiry(client)
            elif title in (titles[1], "合规预审"):
                if support:
                    with st.form("draft", clear_on_submit=True):
                        message = st.text_area("待回复消息")
                        order = st.text_input("关联订单号")
                        if st.form_submit_button("生成待审核草稿"):
                            draft = client.service_draft(message, order_facts={"order_no": order})
                            if draft.get("handoff_reason"):
                                st.error("需人工接管，安全事件立即升级至产品安全负责人")
                            st.json(draft)
                if safety:
                    operation(
                        "合规预审", s.CompliancePrecheckRequest, client.service_compliance_precheck
                    )
            elif title == titles[2]:
                report = operation(
                    "退货归因", s.RootCauseRequest, client.service_returns_root_cause
                )
                if isinstance(report, dict):
                    for index, row in enumerate(report["slices"]):
                        st.text(row["slice_value"])
                        st.plotly_chart(build_returns_four_metrics_chart(row), key=f"slice-{index}")
                operation("尺码诊断", s.ApparelSizingRequest, client.service_apparel_sizing)
            else:
                if support:
                    operation("隐私检查", s.PrivacyCheckRequest, client.service_privacy_check)
                    operation("多语言回复", s.MultilingualRequest, client.service_multilingual)
                if safety:
                    operation("历史版本审计", s.HistoryAuditRequest, client.service_history_audit)
                    operation("效能审计", s.ServiceMetricsRequest, client.service_metrics)
