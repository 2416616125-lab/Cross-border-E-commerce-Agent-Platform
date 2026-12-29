"""Historical rule audits and service quality metrics."""

from decimal import Decimal
from typing import Any

import streamlit as st

from jun_commerce.infrastructure.repositories.service_compliance_golden import load_service_p2_cases
from jun_commerce.interfaces.api import schemas as s

from .api_client import WorkbenchApiClient
from .operations import request_form
from .presentation import facts, grid, numbers, panel, remember


def history_audit(client: WorkbenchApiClient) -> None:
    examples = load_service_p2_cases() if client.offline else None
    with panel("service_history_check", "历史规则复核"):
        st.caption("按原记录日期与新任务日期分别核对规则。原结论保留，仅提供复核建议。")
        defaults = (
            examples.acc_046_knowledge_version_history.model_dump(
                mode="json", include={"historical_record", "raw_query", "new_task_date"}
            )
            if examples
            else None
        )
        body = request_form("历史版本审计", s.HistoryAuditRequest, defaults)
        if body:
            st.session_state.pop("service_history", None)
            with st.spinner("正在核对历史规则版本…"):
                report = client.service_history_audit(**body)
            st.session_state["service_history"] = report
            remember("已核对历史规则版本", attention=bool(report["re_review_recommended"]))
        if current := st.session_state.get("service_history"):
            old = current["historical_record"]
            rows = [
                (
                    "历史结论",
                    old["recorded_at"],
                    old["rule_version"],
                    old["rule_source"] + " / " + old["rule_section"],
                    old["conclusion_text"],
                )
            ]
            for rule in current["active_rules_for_new_task"]:
                rows.append(
                    (
                        "新任务",
                        current["new_task_date"],
                        rule["version"],
                        rule["source"] + " / " + rule["section"],
                        rule["text"],
                    )
                )
            st.html(grid(["适用任务", "核对日期", "版本", "来源与条款", "内容"], rows))
            st.text(current["audit_note"])
            if current["re_review_recommended"]:
                st.warning("请人工复核新旧规则对本次答复的影响。")


def service_metrics(client: WorkbenchApiClient) -> None:
    examples = load_service_p2_cases() if client.offline else None
    with panel("service_metrics", "服务质量与风险指标"):
        body = request_form(
            "效能审计",
            s.ServiceMetricsRequest,
            examples.effectiveness_metrics_case.model_dump(mode="json", include={"records"})
            if examples
            else None,
        )
        if body:
            with st.spinner("正在统计服务指标…"):
                result: dict[str, Any] = client.service_metrics(**body)

            def percentage(field: str) -> str:
                value = result[field]
                return "暂无样本" if value is None else f"{Decimal(str(value)):.2%}"

            st.html(
                numbers(
                    [
                        ("会话总数", result["total_interactions"]),
                        ("事实准确率", percentage("fact_accuracy_rate")),
                        ("引用支持率", percentage("citation_support_rate")),
                        ("安全升级准确率", percentage("safety_escalation_accuracy")),
                    ]
                )
            )
            st.html(
                facts(
                    [
                        ("平均处理时长（秒）", result["avg_handling_seconds"]),
                        ("人工修改率", percentage("human_edit_rate")),
                        ("越权承诺数", result["unauthorized_commitment_count"]),
                        ("敏感信息泄露数", result["sensitive_data_leak_count"]),
                    ]
                )
            )
            risks = bool(
                result["unauthorized_commitment_count"] or result["sensitive_data_leak_count"]
            )
            if risks:
                st.warning("存在越权承诺或敏感信息泄露记录，请逐条复核。")
            remember("已核对客服效能", attention=risks)
