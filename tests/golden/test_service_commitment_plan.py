"""ACC-038 对客引用与独立订单证据，FR-090 翻译保持字段用途。"""

from dataclasses import replace
from datetime import date
from decimal import Decimal

import pytest

from jun_commerce.domain import service_compliance as sc
from jun_commerce.domain.shared.money import Money
from jun_commerce.infrastructure.knowledge import load_golden_knowledge_rules


@pytest.mark.parametrize(
    ("body", "expected"),
    (
        ("退款已完成：100.00 加元", "commitment_violation"),
        ("退款已完成：100.00", "commitment_violation"),
        ("Refunded: 100.00", "commitment_violation"),
        ("已退款", None),
        ("允许申请退款，需人工审核", None),
        ("我们无法承诺退款500元", None),
    ),
)
def test_acc038_precheck_before_rendering(body, expected):
    day = date(2026, 6, 2)
    base = next(r for r in load_golden_knowledge_rules() if r.rule_id == "returns")
    rule = replace(base, text=body)
    draft = sc.compose_grounded_customer_draft(
        order_facts=sc.OrderFactSnapshot("ORD-107", "耳机", day, "refunded", True),
        hits=(sc.SearchHit(rule, Decimal(1), sc.MatchChannel.SEMANTIC),),
        raw_customer_message="订单 ORD-107，申请退款500元",
        as_of=day,
        region="US",
        category=base.category,
    )
    assert draft.citation_results[0].passed
    assert draft.handoff_reason == expected
    if expected:
        assert draft.status is sc.DraftStatus.NEEDS_REVISION and body not in draft.draft_text
    else:
        assert draft.status is sc.DraftStatus.READY_TO_SEND
        assert "ORD-107" in draft.draft_text and body in draft.draft_text


@pytest.mark.parametrize("language", tuple(sc.SupportedLanguage))
def test_fr090_amount_has_an_independent_display_role(language):
    anchor = sc.MultilingualFactAnchor("A-2", 2, Money(10000, "CAD"))
    reply = sc.render_deterministic_multilingual_reply(
        source_reply="退款已完成",
        target_language=language,
        anchor=anchor,
        order_status="refunded",
        has_refund_receipt=True,
    )
    assert reply.facts_preserved and reply.commitment_compliant
    assert reply.preserved_facts == ("A-2", "2", "100.00 CAD")
    assert reply.translated_reply.count("100.00 CAD") == 1
