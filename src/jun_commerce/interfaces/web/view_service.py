"""Review-only customer support, return analysis and compliance controls."""

import re
import string
from collections import Counter
from decimal import Decimal
from html import escape
from typing import Any

import httpx
import streamlit as st
from pydantic import ValidationError

from jun_commerce.application.service_cases import CaseQuery, ChatTurn, Context, Event
from jun_commerce.domain.service_compliance.models import RMARecord, RMAStage
from jun_commerce.domain.service_compliance.p2_governance import SupportedLanguage
from jun_commerce.domain.service_compliance.privacy import redact_outbound_text
from jun_commerce.domain.service_compliance.returns_and_rma import (
    compute_return_rate,
)
from jun_commerce.domain.shared.money import Money
from jun_commerce.infrastructure.knowledge.service_compliance_golden import (
    load_golden_service_cases,
)
from jun_commerce.infrastructure.repositories.service_compliance_golden import (
    load_service_p1_cases,
    load_service_p2_cases,
)
from jun_commerce.interfaces.api import schemas as s
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.charts import build_returns_four_metrics_chart
from jun_commerce.interfaces.web.labels import option
from jun_commerce.interfaces.web.operations import request_form
from jun_commerce.interfaces.web.presentation import (
    SERVICE,
    active_section,
    bars,
    download,
    facts,
    go,
    grid,
    numbers,
    panel,
    remember,
    sections,
    svg_uri,
)
from jun_commerce.interfaces.web.service_records import (
    links,
    page_controls,
    queue,
    request_id,
    reset_search,
    saved,
    search_box,
    stamp,
)

_ACTIONS = {
    "unknown_language": "未识别到支持的语言",
    "review_draft": "请人工复核退款执行回执",
    "no_applicable_rules": "缺少适用规则",
    "rule_conflict": "适用规则存在冲突",
    "ambiguous_private_number": "请人工核查敏感号码",
    "ask_order": "请补充订单号",
    "ask_return": "请补充退货单号",
    "return_no": "退货单号",
    "verify_receipt": "核对平台退款回执",
    "review_compensation": "提交人工复核赔偿申请",
    "report_execution": "核对退款执行状态",
    "report_actual_amount": "核对实际退款金额",
    "unsupported_draft": "草稿内容缺少充分依据",
}


def _label(value: str) -> str:
    return _ACTIONS.get(value, option(value))


def _safety_notice() -> None:
    st.error("产品安全告警，请立即升级至产品安全负责人。")
    st.caption(
        "请先人工上报，随后补齐型号、批次、地区、使用情境及排查记录。"
        "禁止拆机指导或自行判定安全。工作台不会自动发送消息或创建工单。"
    )


def _references(draft: dict[str, Any]) -> None:
    with panel("order_facts", "订单信息"):
        st.text(draft["order_facts_summary"] or "尚无已核实的订单信息。")
        missing = draft["missing_evidence"]
        if missing:
            st.caption("待补充　" + "、".join(_label(key) for key in missing))
        else:
            st.caption("当前核验所需的订单信息已提供。")
    claims = draft["claims"]
    checks = draft["citation_results"]
    with panel("citations", "引用规则", f"通过 {sum(c['passed'] for c in checks)} / {len(claims)}"):
        if not claims:
            st.caption("没有可引用的适用规则，请人工复核。")
        for i, claim in enumerate(claims):
            passed = i < len(checks) and checks[i]["passed"]
            st.html(
                f'<div class="jc-rule"><b>{escape(claim["source"])}　{escape(claim["section"])}</b>'
                f"<span>{'核验通过' if passed else '待核实'}</span></div>"
            )
            st.text(claim["quoted_text"])
            if i < len(checks):
                check = checks[i]
                st.text("核验依据　" + check["reason"])
                if check.get("matched_rule_id"):
                    st.text("规则编号　" + check["matched_rule_id"])
        if draft["resolution_path"]:
            st.caption(draft["resolution_path"])


def _return_example() -> dict[str, Any]:
    case = load_service_p1_cases().return_root_cause_case.model_dump(mode="json")
    return {
        "dimension": "size",
        "records": case["records"],
        "window_label": case["window_label"],
        "fulfilled_by_slice": case["fulfilled_by_dimension"]["size"],
    }


def _reason_counts(records: list[dict[str, Any]]) -> list[tuple[str, int]]:
    counts: Counter[str] = Counter()
    for record in records:
        counts[record["reason_tag"]] += record["returned_qty"]
    return counts.most_common()


def _return_report(report: dict[str, Any], counts: list[tuple[str, int]]) -> None:
    slices = report["slices"]
    total = sum(n for _, n in counts)
    rates = [row["return_rate"] for row in slices]
    missing = sum(not r["fulfilled_qty"] for r in rates)
    small = sum(bool(r["low_sample_warning"]) for r in rates)
    dimension = option(report["dimension"])
    with panel("return_summary"):
        st.html(
            numbers(
                [
                    ("退货记录", f"{len(report['evidence_chains'])} 笔"),
                    ("退货数量", f"{total} 件"),
                    ("样本不足", f"{small} 组"),
                    ("退货率未知", f"{missing} 组"),
                ]
            )
        )
    a, b = st.columns([1.75, 1])
    with a, panel("reasons", "退货原因分布", "按退货件数统计　·　" + report["window_label"]):
        if total:
            st.html(
                bars(
                    [
                        (tag, float(Decimal(n) * 100 / total), f"{n} 件　{Decimal(n) / total:.1%}")
                        for tag, n in counts
                    ]
                )
            )
        else:
            st.caption("当前退货数为零，无法计算占比。")
        st.caption("占比按本次提交的退货件数计算。退货率另按各组履约量计算。")
    with b, panel("checks", "优先排查", "待质检确认"):
        for direction in report["next_checks"][:4]:
            st.text(direction)
        for note in report["cautions"]:
            st.caption(note)
    with panel("return_rates", "分组退货率", "按" + dimension + "分组"):
        headers = [dimension, "退货量", "履约量", "退货率", "判断依据"]
        rows = [
            (
                r["label"],
                r["returned_qty"],
                r["fulfilled_qty"],
                r["return_rate_display"],
                r["low_sample_warning"]
                or (
                    "履约量未知"
                    if r["fulfilled_qty"] is None
                    else "履约量为零"
                    if not r["fulfilled_qty"]
                    else option(r["confidence"]) + "置信度"
                ),
            )
            for r in rates
        ]
        st.html(grid(headers, rows))
        download(
            "导出分组明细",
            "退货分组.csv",
            ["统计期间", *headers],
            [(report["window_label"], *row) for row in rows],
        )
    with st.expander("查看质检与评价证据"):
        headers = ["记录编号", "原因标签", "评价摘要", "质检记录", "排查方向"]
        details = [
            (
                r["record_id"],
                r["reason_tag"],
                r["review_excerpt"],
                r["inspection_note"],
                r["inferred_direction"],
            )
            for r in report["evidence_chains"]
        ]
        st.html(grid(headers, details))
        for direction in report["next_checks"][4:]:
            st.text(direction)
    with st.expander("分组指标对照"):
        index = st.selectbox(
            "查看分组", list(range(len(slices))), format_func=lambda i: slices[i]["slice_value"]
        )
        st.plotly_chart(build_returns_four_metrics_chart(slices[index]), theme=None)
        st.caption("未提供的退款、回补或缺陷指标显示 N/A。")


def _rate_check(offline: bool) -> None:
    with panel("rate_check", "按同一期间核对退货率", "随输入重新计算"):
        st.caption("每组只填一行。履约量未知可留空，退货件数请按同一统计期间填写。")
        defaults = (
            [
                {
                    "分组": c.label,
                    "退货件数": str(c.returned_qty),
                    "履约件数": "" if c.fulfilled_qty is None else str(c.fulfilled_qty),
                }
                for c in load_golden_service_cases().return_rate_cases
            ]
            if offline
            else [{"分组": "", "退货件数": "", "履约件数": ""}]
        )
        rows = st.data_editor(
            defaults, num_rows="dynamic", hide_index=True, key="service_rates", width="stretch"
        )
        immature = st.checkbox("观察期尚未结束")
        threshold = st.number_input("最低履约样本量", min_value=1, value=30)
        output = []
        seen: set[str] = set()
        for i, row in enumerate(rows, 1):
            if not any(row.values()):
                continue
            label = str(row.get("分组") or "").strip()
            if not label or label in seen:
                st.warning(f"请填写第 {i} 行的分组，并确保组名不重复。")
                return
            seen.add(label)
            try:
                value = row.get("履约件数")
                fulfilled = int(str(value)) if value else None
                if fulfilled is not None and fulfilled < 0:
                    raise ValueError
                rate = compute_return_rate(
                    redact_outbound_text(label)[0],
                    int(str(row.get("退货件数"))),
                    fulfilled,
                    min_fulfilled_sample=threshold,
                    observation_mature=not immature,
                )
            except ValueError:
                st.warning(f"请核对第 {i} 行。退货件数必填，件数应为非负整数。")
                return
            note = rate.low_sample_warning or (
                "履约量缺失或为零" if not fulfilled else "样本量达到门槛"
            )
            output.append(
                (rate.label, rate.return_rate_display, option(rate.confidence.value), note)
            )
        if output:
            st.html(grid(["分组", "退货率", "置信度", "样本说明"], output))
            st.caption(
                "退货率只反映数量比例。停售、退款或追责前，请核查评论与质检记录并提交人工确认。"
            )


_STAGES = dict(zip(("申请", "授权", "收货", "检验", "处置"), RMAStage, strict=True))


def _rma_row(row: dict[str, Any], currency: str) -> RMARecord:
    execution = row["已退款"]
    closed = row["工单关闭"]
    if type(execution) is not bool or type(closed) is not bool:
        raise ValueError
    cents = row.get("退款金额（分）")
    amount = None if cents in (None, "") else Money(int(str(cents)), currency)
    if amount is not None and amount.cents < 0:
        raise ValueError
    return RMARecord(
        rma_id=row["申请编号"],
        order_no=row["订单号"],
        return_no=row["退货单号"],
        sku=row["SKU"],
        stage=_STAGES[row["阶段"]],
        requested_qty=int(str(row["申请件数"])),
        received_qty=int(str(row["实收件数"])),
        restock_qty=int(str(row["回补件数"])),
        refund_executed=execution,
        refund_amount=amount,
        ticket_closed=closed,
        inspection_record=str(row.get("检验记录") or ""),
    )


def _reset_sizing() -> None:
    for field in s.ApparelSizingRequest.model_fields:
        st.session_state.pop("尺码诊断-" + field, None)


def _sizing(client: WorkbenchApiClient, seed: dict[str, Any] | None = None) -> None:
    with panel("sizing", "纺织取证与尺码诊断", "建议须由运营复核"):
        defaults = seed
        if client.offline and not seed:
            case = load_service_p1_cases().apparel_sizing_case
            scenario = st.radio(
                "取证示例",
                ["尺码表与实测不一致", "买家偏好"],
                horizontal=True,
                on_change=_reset_sizing,
            )
            defaults = case.model_dump(mode="json")[
                "preference" if scenario == "买家偏好" else "mismatch"
            ]
        if defaults and seed:
            signature = repr(seed)
            if st.session_state.get("sc_sizing_seed") != signature:
                _reset_sizing()
                st.session_state["sc_sizing_seed"] = signature
        body = request_form("尺码诊断", s.ApparelSizingRequest, defaults)
        if not body:
            return
        decision: dict[str, Any] = client.service_apparel_sizing(**body)
        rate = decision["return_rate"]
        card = decision["evidence_card"]
        st.html(
            facts(
                [
                    ("数量退货率", rate["return_rate_display"]),
                    ("一致性问题", "、".join(decision["consistency_issues"]) or "未发现"),
                    ("排查结论", decision["conclusion"]),
                ]
            )
        )
        if rate["low_sample_warning"]:
            st.warning(rate["low_sample_warning"])
        st.text("取证清单　" + "、".join(card["required_evidence_fields"]))
        st.text(card["prohibited_pii_note"])
        st.text("待复核草稿　" + decision["draft_reply"])
        st.caption(
            "买家偏好不能作为质量缺陷结论。请在「智能客服」核对适用规则，修改商品描述需另行审批。"
        )
        remember("已核对尺码证据", attention=decision["requires_ops_approval"])


def _returns(client: WorkbenchApiClient) -> None:
    with panel("return_input", "退货明细与履约量", "输入数据，仅作分析"):
        st.caption("每行一条记录。请使用匿名编号，分组名称与所选维度一致，未知履约量可留空。")
        body = request_form(
            "退货归因", s.RootCauseRequest, _return_example() if client.offline else None
        )
        if body:
            st.session_state.pop("return_report", None)
            body = s.RootCauseRequest.model_validate(body).model_dump(mode="json")
            records = body["records"]
            if len({r["record_id"] for r in records}) != len(records):
                st.warning("记录编号重复。请核实重复行后重新分析。")
                return
            groups = {row[body["dimension"]] for row in records}
            labels = [body["window_label"], *groups, *(r["record_id"] for r in records)]
            if any(redact_outbound_text(label)[1] for label in labels):
                st.warning("请移除统计期间、分组或记录编号中的个人信息。")
                return
            for record in records:
                for field in ("reason_tag", "review_text", "inspection_note"):
                    record[field] = redact_outbound_text(record[field])[0]
            if set(body["fulfilled_by_slice"]) - groups:
                st.warning("履约量表含有当前维度以外的分组。请按所选维度调整名称，未知数量可留空。")
                return
            result = client.service_returns_root_cause(**body)
            st.session_state["return_report"] = (result, _reason_counts(records))
            remember("已分析退货原因")
    if current := st.session_state.get("return_report"):
        st.caption("最近一次成功分析的结果。修改数据后，请重新点击「退货归因」。")
        _return_report(*current)


def _precheck(client: WorkbenchApiClient) -> None:
    with panel("precheck", "销售前材料核对", "需人工确认"):
        st.caption("按地区、类目和产品特征核对适用规则。没有材料时可直接预审，结果不构成认证结论。")
        defaults = None
        if client.offline:
            example = load_service_p1_cases().acc_039_compliance_precheck_case
            defaults = example.model_dump(
                mode="json", include={"product_name", "region", "category", "product_features"}
            )
            st.caption("离线示例为欧盟 3C 充电器。可先留空材料查看缺项，再填入证据编号重新核对。")
        body = request_form("合规预审", s.CompliancePrecheckRequest, defaults)
        if body:
            st.session_state.pop("service_precheck", None)
            report = client.service_compliance_precheck(**body)
            st.session_state["service_precheck"] = report
            remember("已完成合规预审", attention=True)
    if current := st.session_state.get("service_precheck"):
        with panel("precheck_result", "最近一次预审", current["as_of"]):
            st.html(
                facts(
                    [
                        ("商品", current["product_name"]),
                        ("地区", current["region"]),
                        ("类目", current["category"]),
                    ]
                )
            )
            st.text(current["summary"])
            if not current["items"]:
                st.warning(
                    "当前没有可供预审的适用条款。请核对地区、类目、日期与规则访问权限，交合规负责人确认。"
                )
            else:
                status = {
                    "present": "已提供",
                    "missing": "缺失",
                    "expired": "已过期",
                    "conflicting": "冲突",
                }
                st.html(
                    grid(
                        ["所需材料", "状态", "证据来源", "责任人", "补齐期限", "核对说明"],
                        [
                            (
                                item["requirement_name"],
                                status.get(item["status"], "待确认"),
                                item["evidence_source"] or "待补充",
                                item["owner"],
                                item["remediation_deadline"],
                                item["detail"],
                            )
                            for item in current["items"]
                        ],
                    )
                )
            for note in current["applicability_notes"]:
                st.text(note)
            st.caption("材料不足时请补证。补齐后仍需人工确认适用性。")


def _history(client: WorkbenchApiClient) -> None:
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


def _metrics(client: WorkbenchApiClient) -> None:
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


def _answer(event: Event, *, latest: bool) -> None:
    answer = event.answer
    if not answer:
        return
    draft = answer.draft
    with st.chat_message("user", avatar=":material/person:"):
        st.caption("买家消息　" + stamp(event.at) + ("　已脱敏" if answer.redacted else ""))
        st.text(event.note)
    with st.chat_message("assistant", avatar=":material/support_agent:"):
        intent = {"safety": "产品安全", "malfunction": "产品故障", "compatibility": "兼容性"}.get(
            answer.triage, _label(answer.intent)
        )
        language = (
            "语言待确认"
            if draft.handoff_reason == "unknown_language"
            else option(answer.context.language.value)
        )
        st.caption(f"{intent}　·　{language}　·　{event.status}")
        if draft.prompt_injection_detected:
            st.warning("买家文本中含有可疑指令，已隔离处理。")
        if answer.safety:
            _safety_notice()
            ctx = answer.context
            missing = [
                k
                for k, v in (
                    ("型号", ctx.model),
                    ("批次", ctx.batch),
                    ("地区", ctx.region),
                    ("使用情境及排查记录", ctx.usage_context),
                )
                if not v
            ]
            if missing:
                st.text("待补充　" + "、".join(missing))
        elif draft.handoff_reason or draft.status.value != "ready_to_send":
            st.warning("请人工处理，以下内部提示请勿直接发送。")
            if draft.handoff_reason:
                st.text(_label(draft.handoff_reason))
            st.text(draft.draft_text)
        elif not answer.translation and answer.context.language != SupportedLanguage.ZH:
            st.warning("当前条款缺少已核验的译文，请人工复核原文。")
        elif latest:
            st.code(answer.translation or draft.draft_text, language=None, wrap_lines=True)
        else:
            st.text(answer.translation or draft.draft_text)
        if answer.next_steps and not answer.safety:
            st.text("下一步　" + answer.next_steps)
        if latest and not answer.safety:
            with st.expander("查看订单、引用与承诺核验"):
                if answer.references:
                    st.text("依据　" + "、".join(answer.references))
                if not draft.commitment_result.compliant:
                    for note in draft.commitment_result.rewrite_suggestions:
                        st.warning(note)
                _references(event.model_dump(mode="json")["answer"]["draft"])
                if draft.commitment_result.compliant and not draft.handoff_reason:
                    st.caption("承诺检查通过。退款、换货和赔偿以平台实际回执为准。")


_CHAT_ICON = svg_uri(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48" fill="none">'
    '<path d="M7 25v-3a17 17 0 0 1 34 0v6M41 29v3a8 8 0 0 1-8 8h-8" '
    'stroke="#1677ff" stroke-width="3.2" stroke-linecap="round"/>'
    '<rect x="4" y="21" width="10" height="14" rx="4" fill="#1677ff"/>'
    '<rect x="34" y="21" width="10" height="14" rx="4" fill="#1677ff"/>'
    '<rect x="20" y="37" width="9" height="6" rx="3" fill="#1677ff"/>'
    '<path d="M20 28q4 4 8 0" stroke="#1677ff" stroke-width="2.5" stroke-linecap="round"/>'
    "</svg>"
)


def _fresh_chat() -> None:
    reset_search("chat")
    st.session_state["sc_select_chat"] = ""
    # Reusing the same widget keys restores unsent browser values, even if the
    # server-side fields have been deleted. Give each empty draft a new identity.
    current = st.session_state.get("sc_draft", 0)
    st.session_state.pop(f"sc_id_turn_new{current}_0", None)
    st.session_state["sc_draft"] = current + 1


def _conversations(client: WorkbenchApiClient) -> str:
    if st.session_state.pop("sc_reset_chat", False):
        reset_search("chat")
    if target := st.session_state.pop("sc_open_chat", None):
        st.session_state["sc_select_chat"] = target[0]
    selected = str(st.session_state.get("sc_select_chat", ""))
    with panel("sc_history"):
        with st.container(horizontal=True, vertical_alignment="center", key="sc_history_head"):
            st.html("<h3>会话记录</h3>")
            st.button("新对话", icon=":material/add:", type="tertiary", on_click=_fresh_chat)
        keyword = search_box("chat")
        page = client.service_page(
            CaseQuery(
                kind="chat",
                page=st.session_state.get("sc_page_chat", 1),
                keyword=keyword,
            )
        )
        with st.container(key="sc_threads"):
            if not page.items:
                st.caption("未找到匹配的会话" if keyword else "暂无会话记录")
            for row in page.items:
                # Button labels accept Markdown. Buyer text must stay literal.
                title = re.sub(
                    f"([{re.escape(string.punctuation)}])", r"\\\1", " ".join(row.title.split())
                )
                meta = f"{stamp(row.updated)[5:]}　{row.status}"
                st.button(
                    f"**{title}**  \n*{meta}*",
                    key="sc_thread_" + row.case_id,
                    width="stretch",
                    type="primary" if row.case_id == selected else "secondary",
                    on_click=st.session_state.update,
                    args=({"sc_select_chat": row.case_id},),
                )
        page_controls("chat", page)
    return selected


def _order_fields(selected: str, ctx: Context) -> dict[str, object]:
    with (
        st.popover("订单信息", icon=":material/receipt_long:", key="sc_context_" + selected),
        st.container(key="sc_order_fields"),
    ):
        with st.container(horizontal=True):
            order = st.text_input(
                "关联订单号",
                ctx.order_no or "",
                key="sc_order_" + selected,
                disabled=bool(ctx.order_no),
                placeholder="可选",
            )
            number = st.text_input(
                "退货单号",
                ctx.return_no or "",
                disabled=bool(ctx.return_no),
                key="sc_return_" + selected,
            )
        with st.container(horizontal=True):
            sku = st.text_input("SKU", ctx.sku or "", key="sc_sku_" + selected)
            quantity = st.number_input(
                "数量",
                min_value=1,
                max_value=1_000_000,
                value=ctx.quantity,
                key="sc_qty_" + selected,
            )
        purchased = st.date_input("购买日期", value=ctx.purchased_on, key="sc_day_" + selected)
        with st.container(horizontal=True):
            region = st.text_input("销售地区", ctx.region, key="sc_region_" + selected)
            category = st.text_input("商品类目", ctx.category, key="sc_cat_" + selected)
        with st.container(horizontal=True):
            model = st.text_input("产品型号", ctx.model, key="sc_model_" + selected)
            batch = st.text_input("产品批次", ctx.batch, key="sc_batch_" + selected)
        usage = st.text_area(
            "使用情境及已有排查记录",
            ctx.usage_context,
            max_chars=160,
            key="sc_usage_" + selected,
        )
        st.caption("随下一条消息保存。请勿填写联系方式或住址。")
    return dict(
        order_no=order.strip() or None,
        return_no=number.strip() or None,
        sku=sku.strip() or None,
        quantity=quantity,
        purchased_on=purchased,
        region=region,
        category=category,
        model=model,
        batch=batch,
        usage_context=usage,
    )


def _chat(client: WorkbenchApiClient) -> None:
    with st.container(horizontal=True, key="sc_workspace"):
        selected = _conversations(client)
        editor = selected or f"new{st.session_state.get('sc_draft', 0)}"
        case = client.service_case(selected) if selected else None
        last = case.events[-1].answer if case else None
        ctx = last.context if last else Context()
        with panel("sc_chat"):
            with st.container(horizontal=True, vertical_alignment="center", key="sc_chat_head"):
                title = "新对话"
                if case:
                    title = (
                        "订单 " + ctx.order_no if ctx.order_no else f"会话 {selected[:8].upper()}"
                    )
                st.html(
                    f'<div class="jc-sc-title"><b>{escape(title)}</b>'
                    "<span>自动识别语言</span></div>"
                )
                fields = _order_fields(editor, ctx)
            with st.container(
                height=400,
                border=False,
                autoscroll=True,
                key="sc_messages_" + selected,
            ):
                if case:
                    for event in case.events:
                        _answer(event, latest=event is case.events[-1])
                    links(case.summary, client.service_links(selected))
                else:
                    st.html(
                        f'<div class="jc-question-start"><img src="{_CHAT_ICON}" alt="">'
                        "<h2>这位买家遇到了什么问题？</h2>"
                        "<p>粘贴买家原话，按原语言生成回复草稿。</p></div>"
                    )
            revision = case.summary.revision if case else 0
            name = "turn_" + editor + "_" + str(revision)
            prompt = st.chat_input(
                "粘贴买家消息或继续补充情况…",
                key=name,
                max_chars=4096,
                height=72,
            )
            st.html('<div class="jc-sc-note">草稿仅供人工复核，不会自动发信或执行退款。</div>')
            if prompt and prompt.strip():
                with st.spinner("正在核对订单和适用规则…"):
                    command = ChatTurn(
                        message=prompt,
                        case_id=selected or None,
                        revision=revision,
                        request_id=request_id(name),
                        context=Context.model_validate(fields),
                    )
                    result = client.service_turn(command)
                saved(result.summary, name, "已保存客服对话")


def _record_analysis(client: WorkbenchApiClient) -> None:
    rows = [i for i in client.service_cases() if i.rma and i.rma.received_qty and i.received_at]
    if not rows:
        st.info("尚无实收退货。退货单登记收货后可按实际收货件数分析，或选择手工录入明细。")
        st.button("查看退货处理记录", on_click=go, args=(SERVICE, "退货处理"))
        return
    with panel("sc_sample", "实收退货样本", "按登记收货日期统计，每张退货单仅计一次"):
        dates = [i.received_at.astimezone().date() for i in rows if i.received_at]
        with st.container(horizontal=True):
            start = st.date_input("起始日期", value=min(dates))
            end = st.date_input("截止日期", value=max(dates))
            sku = st.selectbox("筛选 SKU", ["全部", *sorted({i.rma.sku for i in rows if i.rma})])
            dim = st.selectbox(
                "分析维度",
                ["style", "size", "batch", "region"],
                format_func=lambda key: {
                    "style": "款式",
                    "size": "尺码",
                    "batch": "批次",
                    "region": "站点",
                }[key],
            )
        if not start or not end or end < start:
            st.warning("请核对统计日期范围。")
            return
        window = f"{start} 至 {end}"
        records: list[dict[str, Any]] = [
            {
                "record_id": i.rma.return_no,
                "sku": i.rma.sku,
                "style": i.style or "未知",
                "size": i.size or "未知",
                "batch": i.batch or "未知",
                "region": i.region or "未知",
                "returned_qty": i.rma.received_qty,
                "reason_tag": i.title,
                "review_text": i.review,
                "inspection_note": i.rma.inspection_record,
            }
            for i in rows
            if i.rma
            and i.received_at
            and start <= i.received_at.astimezone().date() <= end
            and sku in ("全部", i.rma.sku)
        ]
        if not records:
            st.info("此范围没有实收退货记录。")
            return
        groups = sorted({r[dim] for r in records})
        st.caption("请按相同日期、商品和分组补充履约量。缺少分母时退货率显示未知。")
        inputs = st.data_editor(
            [
                {
                    "分组": g,
                    "实收退货件数": sum(r["returned_qty"] for r in records if r[dim] == g),
                    "履约件数": "",
                }
                for g in groups
            ],
            disabled=["分组", "实收退货件数"],
            hide_index=True,
            width="stretch",
            key="sc_sample_" + dim + window + sku,
        )
        try:
            denominators = {
                str(row["分组"]): int(str(row["履约件数"])) if row["履约件数"] else None
                for row in inputs
            }
        except ValueError:
            st.warning("履约件数请输入非负整数，缺失时留空。")
            return
        if any(q is not None and q < 0 for q in denominators.values()):
            st.warning("履约件数不能为负数。")
            return
        immature = st.checkbox("观察期尚未结束")
        threshold = st.number_input("最低履约样本量", min_value=1, value=30)
        if st.button("分析退货根因", type="primary"):
            report: dict[str, Any] = client.service_returns_root_cause(
                records,
                dim,
                dict(denominators),
                window,
                min_fulfilled_sample=threshold,
                observation_mature=not immature,
            )
            st.session_state["sc_report"] = (
                records,
                dim,
                denominators,
                window,
                threshold,
                immature,
                report,
            )
            remember("已分析实收退货根因")
    previous = st.session_state.get("sc_report")
    if previous and previous[:-1] == (records, dim, denominators, window, threshold, immature):
        _return_report(previous[-1], _reason_counts(records))
    if any(r["size"] != "未知" for r in records):
        with st.expander("按同款同尺码取证"):
            options = sorted(
                {(r["sku"], r["style"], r["size"]) for r in records if r["size"] != "未知"}
            )
            group = st.selectbox(
                "商品、款式与尺码", options, format_func=lambda row: " / ".join(row)
            )
            selected = [r for r in records if (r["sku"], r["style"], r["size"]) == group]
            _sizing(
                client,
                {
                    "sku": group[0],
                    "style": group[1],
                    "size": group[2],
                    "window_label": window,
                    "buyer_reasons": [r["review_text"] or r["reason_tag"] for r in selected],
                    "returned_qty": sum(r["returned_qty"] for r in selected),
                    "fulfilled_qty": denominators.get(group[2])
                    if dim == "size"
                    and len(selected) == sum(r["size"] == group[2] for r in records)
                    else None,
                    "min_fulfilled_sample": threshold,
                },
            )


def service(client: WorkbenchApiClient, grants: set[str]) -> None:
    section = active_section()
    if section not in sections(SERVICE, grants):
        return
    if message := st.session_state.pop("sc_message", None):
        st.toast(message)
    try:
        if section == "智能客服":
            _chat(client)
        elif section == "客诉处理":
            queue(client, "complaint")
        elif section == "退货处理":
            queue(client, "return")
        elif section == "退货根因分析":
            source = st.radio("分析数据", ["退货处理记录", "手工录入明细"], horizontal=True)
            if source == "退货处理记录":
                _record_analysis(client)
            else:
                _returns(client)
                with st.expander("补充尺码取证"):
                    _sizing(client)
                with st.expander("核对退货率和样本量"):
                    _rate_check(client.offline)
        elif section == "合规预审":
            _precheck(client)
    except ValidationError:
        st.warning("请核对必填内容、订单号和退货单号，避免在编号中使用个人信息。")
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code != 409:
            raise
        st.warning("记录已更新、退货单号重复或关联订单不一致。请重新选择记录后核对。")
