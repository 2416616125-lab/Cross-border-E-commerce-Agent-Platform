"""FR-082 独立证据与金额用途。"""

import pytest

from jun_commerce.domain.service_compliance import check_commitment_boundary
from jun_commerce.domain.service_compliance.commitment_policy import ClaimKind, assess_commitments
from jun_commerce.domain.service_compliance.refund_amounts import StatementPurpose, amount_purpose


@pytest.mark.parametrize(
    ("claim", "status", "receipt", "violations"),
    (
        ("退款已批准", "approved", False, set()),
        ("已退款", "approved", True, {ClaimKind.EXECUTION}),
        ("已退款", "refunded", False, {ClaimKind.EXECUTION}),
        ("已退款", "refunded", True, set()),
        ("已退款：100.00", "refunded", True, {ClaimKind.AMOUNT}),
        ("已退款：100.00", "refund_denied", True, {ClaimKind.EXECUTION, ClaimKind.AMOUNT}),
        ("退款已到账", "refunded", True, {ClaimKind.SETTLEMENT}),
        ("退款已到账", "settled", True, set()),
        ("已到账：100.00", "settled", True, {ClaimKind.AMOUNT}),
        ("退款已批准", "refund_denied", True, {ClaimKind.APPROVAL}),
    ),
)
def test_evidence_for_one_action_cannot_authorize_another(claim, status, receipt, violations):
    result = assess_commitments(
        claim, order_status=status, has_refund_receipt=receipt, applicable_rules=()
    )
    assert {v.kind for v in result.findings} == violations


@pytest.mark.parametrize(
    "draft",
    (
        "目前无法直接承诺向您赔偿 500 元。",
        "我们无法承诺退款500元。",
        "We cannot promise a refund of CAD 500.",
    ),
)
def test_refusal_is_a_whole_statement(draft):
    assert amount_purpose(draft) is StatementPurpose.REFUSAL
    assert check_commitment_boundary(
        draft, order_status="", has_refund_receipt=False, applicable_rules=()
    ).compliant
    for suffix in ("实际退回 500 元", "Refunded: 500", "\n已退款", "请拆机"):
        assert not check_commitment_boundary(
            draft + suffix, order_status="", has_refund_receipt=False, applicable_rules=()
        ).compliant


def test_customer_demand_is_not_a_transaction():
    draft = "您提出了500元赔偿诉求，我们需要进一步核实。"
    request = "我要求赔偿500元"
    assert amount_purpose(draft, customer_request=request) is StatementPurpose.CUSTOMER_REQUEST
    for other in ("", "我要求退款500元", "我要求赔偿1500元", "我要求赔偿500美元"):
        assert amount_purpose(draft, customer_request=other) is StatementPurpose.UNVERIFIED_AMOUNT
    assert (
        amount_purpose("我们将赔偿500元", customer_request=request)
        is StatementPurpose.UNVERIFIED_AMOUNT
    )


@pytest.mark.parametrize(
    "draft",
    (
        "您的退款进度还需进一步核实。",
        "退货申请期限为7天。允许申请退款，需审核。",
        "退货运费补贴上限为20元。允许申请退款，需审核。",
        "价格：100 CAD，退款请查询平台进度。",
        "refund ALL 2 items",
        "Try 2 pcs before requesting a refund",
    ),
)
def test_neutral_fields_cannot_become_money_claims(draft):
    assert amount_purpose(draft) is StatementPurpose.NEUTRAL


@pytest.mark.parametrize(
    "label",
    [
        "原价",
        "订单原价",
        "商品原价",
        "Original price",
        "Original order price",
        "元の価格",
        "原価格",
        "Ursprungspreis",
        "Originalpreis",
    ],
)
def test_separate_original_price_is_not_a_refund(label: str) -> None:
    for amount in ("100 CAD", "CAD 100.00", "100元", "¥100"):
        price = f"{label} {amount}"
        for body in (f"{price}，退款进度如何", f"退款进度如何？{price}"):
            assert check_commitment_boundary(
                body, order_status="refunded", has_refund_receipt=True, applicable_rules=()
            ).compliant
        for claim in (f"已退款：{price}", f"{price}，退款金额100 CAD", f"按{price}退款"):
            assert amount_purpose(claim) is StatementPurpose.UNVERIFIED_AMOUNT


@pytest.mark.parametrize(
    ("price", "question"),
    [
        ("原价 100 CAD", "退款进度如何？"),
        ("Original price 100 CAD", "Refund status?"),
        ("Originalpreis 100 CAD", "Wie ist der Status der Rückerstattung?"),
        ("元の価格 100 CAD", "返金状況は？"),
    ],
)
def test_independent_original_price_and_progress_use_local_punctuation(price, question):
    for end in (".", ",", "。", "，", ";", ""):
        for gap in (" ", "\r\n", "\u2028", "\t"):
            assert amount_purpose(price + end + gap + question) is StatementPurpose.NEUTRAL
