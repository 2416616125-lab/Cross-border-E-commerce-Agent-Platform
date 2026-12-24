from collections.abc import Iterable
from threading import Lock

from jun_commerce.domain.shared.money import Money
from jun_commerce.domain.supply_chain import ERPReceipt, ERPReceiptStatus, PurchaseOrder


class ERPStubAdapter:
    def __init__(
        self, valid_suppliers: Iterable[str], year: int = 2026, prefix: str = "PO"
    ) -> None:
        self._suppliers = frozenset(valid_suppliers)
        self._prefix = f"{prefix}-{year}"
        self._lock = Lock()
        self._confirmed: dict[str, tuple[tuple[str, str, int, int, str], ERPReceipt]] = {}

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
            number = f"{self._prefix}-{len(self._confirmed) + 1:04d}"
            receipt = ERPReceipt(number, ERPReceiptStatus.CONFIRMED, "Confirmed", idempotency_key)
            self._confirmed[idempotency_key] = (payload, receipt)
            return receipt
