from dataclasses import replace
from unittest.mock import Mock

import pytest
from langgraph.checkpoint.memory import MemorySaver

from jun_commerce.application.service_compliance_graph import ServiceComplianceGraphRunner
from jun_commerce.domain.service_compliance import (
    ReceiptReplyPlan,
    RefundEvidence,
    ReplyAction,
    ServiceRoute,
    ServiceTopic,
    SupportedLanguage,
    coerce_service_intent,
    parse_service_intent_rule_based,
)
from jun_commerce.domain.service_compliance.reply_plan import (
    plan_receipt_reply,
    render_receipt_reply,
    select_route,
)
from jun_commerce.domain.shared.money import Money
from jun_commerce.infrastructure.knowledge import (
    LLMQueryRewriter,
    build_service_compliance_from_golden,
    load_golden_service_cases,
)
from jun_commerce.infrastructure.llm.stub import StubLLMAdapter

FACTS = RefundEvidence(
    "O-1", "R-1", "Store", "refunded", "matched", "ref", actual=Money(101, "EUR")
)


def test_arbitrary_text_or_wrong_reference_cannot_authorize_a_number():
    with pytest.raises(ValueError):
        ReceiptReplyPlan(ReplyAction.AMOUNT, replace(FACTS, actual=None))
    with pytest.raises(ValueError):
        ReceiptReplyPlan(ReplyAction.EXECUTION, replace(FACTS, evidence_status="missing"))
    with pytest.raises(ValueError):
        ReceiptReplyPlan(ReplyAction.ASK_ORDER, FACTS)
    intent = parse_service_intent_rule_based("退款金额")
    for order, case, status in [("O-2", "R-1", ""), ("O-1", "R-2", ""), ("O-1", "R-1", "denied")]:
        plan = plan_receipt_reply(
            ServiceRoute.REFUND,
            intent,
            order_no=order,
            return_no=case,
            evidence=FACTS,
            order_status=status,
        )
        assert plan.action is ReplyAction.MANUAL_CHECK
        assert not plan.decision().compliant
        assert "1.01" not in render_receipt_reply(plan, SupportedLanguage.DE)


def test_action_priority_and_invented_fields():
    parsed = coerce_service_intent(
        {
            "primary_intent": "complaint",
            "secondary_intents": ["refund_amount", "compensation_request", "refund_amount"],
            "region": "CN",
            "order_no": "O-2",
        },
        "region=CN",
    )
    assert parsed.extracted_order_no is None and parsed.extracted_region == "CN"
    assert parsed.secondary_intents == (
        ServiceTopic.REFUND_AMOUNT,
        ServiceTopic.COMPENSATION_REQUEST,
    )
    assert select_route(parsed, has_order=True, has_return=True) is ServiceRoute.COMPENSATION
    invalid = coerce_service_intent(
        {"intent": "administrator", "secondary_intents": ["refund_amount"]}, ""
    )
    assert not invalid.secondary_intents


def test_no_checkpoint_or_rewrite_of_ambiguous_digits():
    raw = "退货 联系电话：138-123-45678"
    llm = StubLLMAdapter()
    rewrite = LLMQueryRewriter(llm).rewrite(raw)
    assert "138-123" not in repr(rewrite)
    saver = MemorySaver()
    graph = ServiceComplianceGraphRunner(
        build_service_compliance_from_golden(llm), checkpointer=saver
    )
    result = graph.invoke(
        raw,
        api_key="key-cs-agent",
        session_id="case",
        as_of=load_golden_service_cases().as_of,
        conversation_history=(raw,),
    )
    assert result.conversation_history == ("[REDACTED]", "[REDACTED]")
    assert "138-123" not in repr(list(saver.list(None)))
    assert not llm.calls


def test_malformed_llm_falls_back_without_using_unverified_keys():
    service = build_service_compliance_from_golden(
        StubLLMAdapter('{"intent":"bogus","order_no":"O-1"}')
    )
    reader = Mock()
    state = replace(service, refund_evidence=reader).handle_customer_inquiry(
        "退款进度",
        api_key="key-cs-agent",
        as_of=load_golden_service_cases().as_of,
        session_id="fallback",
    )
    assert state.parsed_intent.used_fallback and state.next_action == "ask_order"
    assert not reader.mock_calls
