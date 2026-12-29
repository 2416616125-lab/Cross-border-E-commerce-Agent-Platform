import re
from collections.abc import Callable, Iterable
from threading import Lock

from jun_commerce.domain.shared.money import Money
from jun_commerce.domain.supply_chain import (
    ERPReceipt,
    ERPReceiptStatus,
    PurchaseOrder,
    PurchaseOrderStatus,
)

_Confirmed = dict[str, tuple[tuple[str, str, int, int, str], ERPReceipt]]


def _confirmation(order: PurchaseOrder, owns: Callable[[str], bool]) -> tuple[ERPReceipt, int]:
    receipt = order.erp_receipt
    if (
        order.status is not PurchaseOrderStatus.CONFIRMED
        or order.erp_submission_attempted is not True
        or receipt is None
        or receipt.status is not ERPReceiptStatus.CONFIRMED
        or receipt.idempotency_key != order.idempotency_key
        or not isinstance(receipt.po_number, str)
    ):
        raise ValueError("Expected ERP confirmation")
    if not owns(receipt.po_number):
        raise ValueError("Foreign ERP confirmation")
    return receipt, int(receipt.po_number.rsplit("-", 1)[1])


class ERPStubAdapter:
    def __init__(
        self, valid_suppliers: Iterable[str], year: int = 2026, prefix: str = "PO"
    ) -> None:
        self._suppliers = frozenset(valid_suppliers)
        self._prefix = f"{prefix}-{year}"
        self._lock = Lock()
        self._confirmed: _Confirmed = {}
        self._sequence = 0

    def include_suppliers(self, ids: Iterable[str]) -> None:
        """Register the local workbench catalog before accepting any requests."""
        with self._lock:
            self._suppliers = self._suppliers.union(ids)

    def owns_receipt_number(self, po_number: str) -> bool:
        return (
            isinstance(po_number, str)
            and re.fullmatch(re.escape(self._prefix) + r"-0*[1-9][0-9]*", po_number) is not None
        )

    def restore_confirmation(self, order: PurchaseOrder) -> None:
        receipt, seq = _confirmation(order, self.owns_receipt_number)
        with self._lock:
            payload = (
                order.sku_key,
                order.supplier_id,
                order.qty,
                order.unit_price.cents,
                order.unit_price.currency,
            )
            existing = self._confirmed.get(order.idempotency_key)
            if existing is not None:
                if existing == (payload, receipt):
                    return
                raise ValueError("Conflicting ERP confirmation")
            if any(saved.po_number == receipt.po_number for _, saved in self._confirmed.values()):
                raise ValueError("Duplicate ERP confirmation number")
            self._confirmed[order.idempotency_key] = (payload, receipt)
            self._sequence = max(self._sequence, seq)

    def snapshot_state(self) -> tuple[int, _Confirmed]:
        with self._lock:
            return self._sequence, self._confirmed.copy()

    def restore_state(self, snapshot: tuple[int, _Confirmed]) -> None:
        with self._lock:
            self._sequence, self._confirmed = snapshot[0], snapshot[1].copy()

    def create_purchase_order(self, po: PurchaseOrder) -> ERPReceipt:
        return self.submit_raw(
            sku_key=po.sku_key,
            supplier_id=po.supplier_id,
            qty=po.qty,
            unit_price=po.unit_price,
            idempotency_key=po.idempotency_key,
        )

    def submit_raw(
        self, *, sku_key: str, supplier_id: str, qty: int, unit_price: Money, idempotency_key: str
    ) -> ERPReceipt:
        def reject(reason: str) -> ERPReceipt:
            return ERPReceipt(None, ERPReceiptStatus.REJECTED, reason, idempotency_key)

        if type(qty) is not int or qty <= 0:
            return reject("Invalid quantity")
        if not isinstance(unit_price, Money) or unit_price.cents < 0:
            return reject("Invalid unit price")
        if not sku_key.strip() or not idempotency_key.strip():
            return reject("Missing SKU or key")
        payload = (sku_key, supplier_id, qty, unit_price.cents, unit_price.currency)
        with self._lock:
            existing = self._confirmed.get(idempotency_key)
            if existing is not None:
                if existing[0] != payload:
                    return reject("idempotency_conflict")
                return existing[1]
            if supplier_id not in self._suppliers:
                return reject("Unknown supplier")
            self._sequence += 1
            number = f"{self._prefix}-{self._sequence:04d}"
            receipt = ERPReceipt(number, ERPReceiptStatus.CONFIRMED, "Confirmed", idempotency_key)
            self._confirmed[idempotency_key] = (payload, receipt)
            return receipt
