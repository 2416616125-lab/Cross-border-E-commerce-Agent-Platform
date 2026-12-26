"""ACC-038/039/044. Classification guides routing. Only an authenticated receipt supplies facts."""

from dataclasses import replace
from datetime import date
from unittest.mock import Mock

import pytest

from jun_commerce.application.service_compliance_graph import ServiceComplianceGraphRunner
from jun_commerce.domain.service_compliance import (
    DraftStatus,
    OrderFactSnapshot,
    ServiceIntent,
    ServiceRoute,
    ServiceTopic,
    SupportedLanguage,
)
from jun_commerce.domain.service_compliance.refund_evidence import RefundEvidence
from jun_commerce.domain.shared.control_plane import Role
from jun_commerce.domain.shared.money import Money
from jun_commerce.infrastructure.knowledge import build_service_compliance_from_golden
from jun_commerce.infrastructure.llm.stub import StubLLMAdapter

DAY = date(2026, 2, 2)
ACCESS = dict(as_of=DAY, api_key="key-cs-agent")
ORDER = OrderFactSnapshot("O-25", "耳机", DAY, "", False)
EVIDENCE = RefundEvidence(
    "O-25",
    "R-84",
    "Store",
    "refunded",
    "matched",
    "rcpt-374",
    Money(50000, "CAD"),
    Money(46000, "CAD"),
    Money(1525, "CAD"),
)
INTENT = (
    '{"intent":"after_sales","secondary_intents":["refund_progress","refund_amount",'
    '"refund_amount","invented"],"model":"fake","order_no":"fake","amount":999}'
)


@pytest.mark.parametrize("lang", tuple(SupportedLanguage))
@pytest.mark.parametrize("tone", ['{"tone":"warm"}', '{"tone":"warm","text":"到账999"}', "错误"])
def test_execution_uses_only_matched_actual_and_no_model_text(lang, tone):
    llm = StubLLMAdapter(responses=[INTENT, tone])
    reader, store = Mock(), Mock()
    reader.lookup.return_value = EVIDENCE
    app = replace(
        build_service_compliance_from_golden(llm), refund_evidence=reader, knowledge_store=store
    )
    draft = app.generate_customer_draft(
        "我问的是那笔 500 CAD。buyer@example.com",
        order_facts=ORDER,
        return_no="R-84",
        language=lang,
        **ACCESS,
    )
    assert draft.status is DraftStatus.HANDOFF_REQUIRED and draft.handoff_reason == "review_draft"
    assert draft.commitment_result.compliant and draft.commitment_result.action == "review_draft"
    assert "15.25 CAD" in draft.draft_text
    assert not any(x in repr(draft) for x in ("500", "460", "999", "rcpt-374", "已到账", "buyer@"))
    assert not draft.missing_evidence and not draft.claims
    assert len(llm.calls) == 2 and not store.mock_calls
    assert "buyer@" not in repr(llm.calls)
    assert not any(x in repr(llm.calls[-1]) for x in ("15.25", "500", "R-84", "O-25", "rcpt-374"))
    if lang is SupportedLanguage.ZH:
        assert ("感谢" in draft.draft_text) is (tone == '{"tone":"warm"}')
    reader.lookup.assert_called_once_with(
        order_no="O-25", return_no="R-84", actor_role=Role.CS_AGENT
    )


@pytest.mark.parametrize("graph", [True, False])
@pytest.mark.parametrize(
    ("message", "order", "case", "reply"),
    [
        ("订单 O-25 的退款金额呢", None, None, "ask_order"),
        ("退款进度", "O-25", None, "ask_return"),
        ("我要求赔偿500元", "O-25", "R-84", "review_compensation"),
        ("退款金额", "O-25", "R-84", "report_actual_amount"),
        ("退款进度", "O-25", "R-84", "report_execution"),
    ],
)
def test_graph_serial_and_standalone_draft_agree(graph, message, order, case, reply):
    reader = Mock()
    reader.lookup.return_value = EVIDENCE
    service = replace(build_service_compliance_from_golden(), refund_evidence=reader)
    invoke = (
        ServiceComplianceGraphRunner(service).invoke if graph else service.handle_customer_inquiry
    )
    state = invoke(message, session_id="golden", order_no=order, return_no=case, **ACCESS)
    assert state.next_action == reply and state.handoff_required
    assert state.parsed_intent.used_fallback and state.retrieval_trace is None
    result = service.generate_customer_draft(
        message, order_facts=replace(ORDER, order_no=order or ""), return_no=case, **ACCESS
    )
    assert result.draft_text == state.draft_text and result.status is DraftStatus.HANDOFF_REQUIRED
    assert ("15.25" in state.draft_text) is (reply == "report_actual_amount")
    assert "500" not in state.draft_text
    assert reader.lookup.call_count == (2 if reply.startswith("report") else 0)


def test_recognized_model_taxonomy_overrides_fallback_but_not_order_selection():
    llm = StubLLMAdapter(INTENT)
    reader = Mock()
    service = replace(build_service_compliance_from_golden(llm), refund_evidence=reader)
    state = ServiceComplianceGraphRunner(service).invoke("退货政策", session_id="golden", **ACCESS)
    assert state.route is ServiceRoute.CLARIFY and state.next_action == "ask_order"
    assert state.parsed_intent.intent is ServiceIntent.AFTER_SALES
    assert set(state.parsed_intent.secondary_intents) == {
        ServiceTopic.REFUND_AMOUNT,
        ServiceTopic.REFUND_PROGRESS,
    }
    assert state.parsed_intent.extracted_order_no is state.parsed_intent.extracted_model is None
    assert not state.parsed_intent.used_fallback and len(llm.calls) == 1 and not reader.mock_calls


@pytest.mark.parametrize("message", ["发热并冒烟，赔偿500元", "退款金额 联系电话：138-123-45678"])
def test_local_stop_before_tools(message):
    reader, store, llm = Mock(), Mock(), Mock()
    service = replace(
        build_service_compliance_from_golden(llm), refund_evidence=reader, knowledge_store=store
    )
    state = ServiceComplianceGraphRunner(service).invoke(
        message, session_id="stop", order_no="O-25", return_no="R-84", **ACCESS
    )
    assert state.route is (ServiceRoute.SAFETY if "冒烟" in message else ServiceRoute.PRIVACY)
    assert state.handoff_required and state.parsed_intent is None
    assert "138-123" not in repr(state)
    result = service.generate_customer_draft(message, order_facts=ORDER, return_no="R-84", **ACCESS)
    assert result.status is DraftStatus.HANDOFF_REQUIRED
    assert not reader.mock_calls and not llm.mock_calls and not store.mock_calls
