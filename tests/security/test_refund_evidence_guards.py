from unittest.mock import Mock

import pytest

from jun_commerce.domain.shared.control_plane import Role
from jun_commerce.infrastructure.erp import ERPAdapterError
from jun_commerce.infrastructure.erp.refund_evidence import ERPRefundEvidenceAdapter


def _page() -> dict:
    row = {
        "return_no": "RMA-2",
        "state": "refunded",
        "refund_reference": "ref-2",
        "currency": "USD",
        "refund_amount": "50.00",
        "local_only": False,
        "refund_view": {
            "order_sn": "O1",
            "store_name": "Store",
            "requested": {"amount": "50.00", "currency": "USD"},
            "authorized": {"amount": "45.00", "currency": "USD"},
            "actual": {"amount": "40.00", "currency": "USD"},
            "evidence_status": "matched",
        },
    }
    return {"items": [row], "limit": 100, "offset": 0, "total": 1}


def _lookup(response: dict):
    client = Mock(spec=["list_sales_returns"])
    client.list_sales_returns.return_value = response
    return ERPRefundEvidenceAdapter(client, store_name="Store").lookup(
        order_no="O1", return_no="RMA-2", actor_role=Role.CS_AGENT
    )


def test_invalid_authority_and_search_tokens_never_reach_transport() -> None:
    client = Mock(spec=["list_sales_returns"])
    reader = ERPRefundEvidenceAdapter(client, store_name="Store")
    for role in (Role.VIEWER, Role.BUYER, "cs_agent", "admin"):
        assert reader.lookup(order_no="O1", return_no="RMA-2", actor_role=role) is None
    for number in ("", "a@example.test", "RMA-1\n", "x" * 101):
        assert reader.lookup(order_no="O1", return_no=number, actor_role=Role.CS_AGENT) is None
    client.list_sales_returns.assert_not_called()
    client.list_sales_returns.side_effect = ERPAdapterError("sensitive")
    assert reader.lookup(order_no="O1", return_no="RMA-2", actor_role=Role.CS_AGENT) is None


def test_ambiguous_receipt_is_never_selected() -> None:
    page = _page()
    row = page["items"][0]
    for change in ({"total": 2}, {"offset": 1}, {"total": True}, {"limit": 0}):
        assert _lookup(page | change) is None
    assert _lookup(page | {"items": [row, row], "total": 2}) is None
    for change in (
        {"local_only": True},
        {"refund_view": None},
        {"return_no": "RMA-2-a"},
        {"currency": "EUR"},
    ):
        assert _lookup(page | {"items": [row | change]}) is None
    for change in ({"order_sn": "O2"}, {"store_name": "Other"}, {"store_name": None}):
        bad = row | {"refund_view": row["refund_view"] | change}
        assert _lookup(page | {"items": [bad]}) is None


def test_no_amount_fallback_when_role_cannot_read_it() -> None:
    page = _page()
    del page["items"][0]["refund_view"]["actual"]["amount"]
    result = _lookup(page)
    assert result is not None and result.execution_confirmed
    assert result.verified_amount is None and result.actual is None


@pytest.mark.parametrize("raw", [True, 40, 40.0, "40.999", "4e1", "NaN", "40.0", "-40.00"])
def test_receipt_never_rounds_malformed_facts(raw: object) -> None:
    page = _page()
    page["items"][0]["refund_view"]["actual"]["amount"] = raw
    assert _lookup(page) is None
