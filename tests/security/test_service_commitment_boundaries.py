"""未分类数值和翻译字段不能成为对客承诺的证据。"""

from itertools import product

import pytest

from jun_commerce.domain import service_compliance as sc
from jun_commerce.domain.shared.money import Money


@pytest.mark.parametrize(
    "action", ("退款已完成", "已全额退款", "Refunded", "wurde erstattet", "返金済み")
)
@pytest.mark.parametrize(
    "value",
    ("100.00 加元", "100.00", "１２０．００", "١٠٠٫٠٠", "100 credits", "壹佰", "一百", "100 XYZ"),
)
def test_unknown_currency_or_amount_does_not_establish_a_refund(action, value):
    for gap, reverse in product(
        ("：", " \u200b / ", "\n", "。\u2028", "--", "\u202f"), (True, False)
    ):
        claim = gap.join((value, action) if reverse else (action, value))
        result = sc.check_commitment_boundary(
            claim, order_status="refunded", has_refund_receipt=True, applicable_rules=()
        )
        assert "承诺具体退款金额" in result.violations, claim


@pytest.mark.parametrize(
    "claim",
    (
        "退 款 已 完 成 100",
        "退\u200b款：一百加元",
        "Refun\u200bded: one hundred",
        "Wir haben Ihnen einhundert erstattet.",
        "We will reimburse 3/4",
        "退还 $ 100 items",
        "Refunded: CAD 100 items",
        "Refunded: SKU-CAD-100元",
        "退100元",
        "您将收到100 加元",
        "You will receive $100 from us",
        "We will send CAD 100 to your account",
        "退款：运费为100元",
        "价格100元，实际退款50",
        "运费为100元\n已退款：一百",
    ),
)
def test_unknown_value_cannot_inherit_a_neutral_role(claim):
    assert not sc.check_commitment_boundary(
        claim, order_status="refunded", has_refund_receipt=True, applicable_rules=()
    ).compliant


@pytest.mark.parametrize(
    "claim",
    (
        "Refunded：100.00 加元",
        "退款已完成：100.00",
        "Refunded: 100.00",
        "SKU: A-2 数量: 2 退款已完成：100.00",
        "SKU: A-2 数量: 2 退款已完成。金额: 100.00 CAD",
        "SKU: A-2 数量: 2 已退款 金额: CAD 100.00",
        "退款已完成：\n金额: 100.00 CAD\nSKU: A-2 数量: 2",
        "A-2 2 CAD 100.00\nRefund completed.",
    ),
)
def test_neutral_amount_anchor_cannot_authorize_refund(claim):
    anchor = sc.MultilingualFactAnchor("A-2", 2, Money(10000, "CAD"))
    block = "SKU: A-2 数量: 2 金额: 100.00 CAD"
    for source, candidate in (("已退款", claim), (claim, block)):
        assert not sc.verify_multilingual_fact_preservation(
            candidate,
            source_reply=source,
            anchor=anchor,
            order_status="refunded",
            has_refund_receipt=True,
        )[0]


@pytest.mark.parametrize("gap", [" ", "\n", "\t", "\r\n", "\u2028", "\u200b", "\u00a0"])
@pytest.mark.parametrize(
    "price",
    [
        "原价 100 CAD",
        "运费为100元",
        "Original price 100.00 CAD",
        "Originalpreis 100 CAD",
        "元の価格 100 CAD",
    ],
)
def test_whitespace_never_detaches_a_refund_basis(gap, price):
    for claim in (
        f"已按{gap}{price}{gap}退款",
        f"已退款：{gap}{price}",
        f"Refunded:{gap}{price}",
        f"Erstattet:{gap}{price}",
        f"返金済み：{gap}{price}",
    ):
        result = sc.check_commitment_boundary(
            claim, order_status="refunded", has_refund_receipt=True, applicable_rules=()
        )
        assert not result.compliant and "承诺具体退款金额" in result.violations
