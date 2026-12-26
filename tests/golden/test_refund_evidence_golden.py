from unittest.mock import Mock

from jun_commerce.domain.service_compliance.ports import RefundEvidencePort
from jun_commerce.domain.shared.control_plane import Role
from jun_commerce.domain.shared.money import Money
from jun_commerce.infrastructure.erp.refund_evidence import ERPRefundEvidenceAdapter
from jun_commerce.infrastructure.knowledge import load_golden_service_cases


def test_acc_037_acc_038_matched_receipt_uses_only_actual_amount() -> None:
    paid, restocked, _ = load_golden_service_cases().rma_records
    assert paid.refund_amount is not None and paid.refund_executed
    assert restocked.restock_qty > 0 and not restocked.refund_executed
    client = Mock(spec=["list_sales_returns"])
    evidence: RefundEvidencePort = ERPRefundEvidenceAdapter(client, store_name="Store")
    for record in (paid, restocked):
        number = f"RMA-{record.return_no}"
        row = {
            "return_no": number,
            "state": "refunded" if record.refund_executed else "received",
            "refund_reference": "matched-reference" if record.refund_executed else None,
            "currency": "USD",
            "refund_amount": "40.00",
            "local_only": False,
            "refund_view": {
                "order_sn": record.order_no,
                "store_name": "Store",
                "requested": {"amount": "40.00", "currency": "USD"},
                "authorized": {"amount": "30.00", "currency": "USD"},
                "actual": {
                    "amount": paid.refund_amount.to_display_str()
                    if record.refund_executed
                    else None,
                    "currency": "USD",
                },
                "evidence_status": "matched" if record.refund_executed else "not_refunded",
            },
        }
        client.list_sales_returns.return_value = {
            "total": 2,
            "limit": 100,
            "offset": 0,
            "items": [{"return_no": number + "-partial"}, row],
        }
        result = evidence.lookup(
            order_no=record.order_no, return_no=number, actor_role=Role.CS_AGENT
        )
        assert result is not None
        assert result.requested == Money(4000, "USD")
        assert result.authorized == Money(3000, "USD")
        assert result.execution_confirmed is record.refund_executed
        assert result.verified_amount == (Money(2599, "USD") if record.refund_executed else None)
        client.list_sales_returns.assert_called_with(q=number, offset=0, limit=100)
    assert client.list_sales_returns.call_count == 2
