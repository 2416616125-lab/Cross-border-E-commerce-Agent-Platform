from dataclasses import replace

import pytest

from jun_commerce.domain.service_compliance.refund_evidence import RefundEvidence
from jun_commerce.domain.shared.money import Money

RECEIPT = RefundEvidence(
    order_no="ORDER-1",
    return_no="RMA-9",
    store_name="Store",
    state="refunded",
    evidence_status="matched",
    refund_reference="ref-1",
    requested=Money(12000, "USD"),
    authorized=Money(9900, "USD"),
    actual=Money(6050, "USD"),
)


def test_actual_is_the_only_confirmable_amount() -> None:
    assert RECEIPT.matches(order_no="ORDER-1", return_no="RMA-9")
    assert not RECEIPT.matches(order_no="ORDER-2", return_no="RMA-9")
    assert not RECEIPT.matches(order_no="ORDER-1", return_no="RMA-8")
    assert RECEIPT.execution_confirmed and RECEIPT.verified_amount == Money(6050, "USD")
    hidden = replace(RECEIPT, actual=None)
    assert hidden.execution_confirmed and hidden.verified_amount is None
    assert "ref-1" not in repr(RECEIPT)


@pytest.mark.parametrize(
    "change",
    [{"state": state} for state in ("authorized", "received", "draft", "cancelled", "other")]
    + [{"evidence_status": status} for status in ("missing", "mismatch", "not_refunded")]
    + [
        {"refund_reference": None},
        {"refund_reference": "  "},
        {"store_name": ""},
        {"order_no": ""},
        {"return_no": ""},
        {"actual": Money(5000, "EUR")},
        {"actual": Money(10000, "USD")},
        {"authorized": Money(13000, "USD")},
        {"authorized": None, "actual": Money(13000, "USD")},
        {"actual": Money(0, "USD")},
        {"actual": Money(-1, "USD")},
    ],
)
def test_conflicts_never_support_confirmation(change: dict) -> None:
    evidence = replace(RECEIPT, **change)
    assert not evidence.execution_confirmed
    assert evidence.verified_amount is None
