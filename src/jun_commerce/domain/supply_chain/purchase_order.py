from dataclasses import dataclass, replace
from enum import Enum

from jun_commerce.domain.shared.control_plane import (
    ActionIntent,
    ActionType,
    ControlPlaneDecision,
    Role,
)
from jun_commerce.domain.shared.money import Money

from .models import _require_ints, _require_money


class PurchaseOrderStatus(str, Enum):  # noqa: UP042
    PENDING_APPROVAL = "pending_approval"
    CONFIRMED = "confirmed"
    REJECTED = "rejected"
    FAILED = "failed"


class ERPReceiptStatus(str, Enum):  # noqa: UP042
    CONFIRMED = "confirmed"
    REJECTED = "rejected"


class PurchaseOrderError(Exception): ...


class PurchaseOrderConflictError(PurchaseOrderError): ...


class PurchaseOrderStateError(PurchaseOrderError): ...


@dataclass(frozen=True)
class ERPReceipt:
    po_number: str | None
    status: ERPReceiptStatus
    message: str
    idempotency_key: str

    def __post_init__(self) -> None:
        if not isinstance(self.status, ERPReceiptStatus):
            raise TypeError("Invalid receipt status")
        if self.status is ERPReceiptStatus.CONFIRMED and (
            not self.po_number or not self.po_number.strip()
        ):
            raise ValueError("Confirmation requires a PO number")


def _total(
    po_id: str, sku_key: str, supplier_id: str, qty: int, unit_price: Money, key: str
) -> Money:
    if not all(value.strip() for value in (po_id, sku_key, supplier_id, key)):
        raise ValueError("Missing purchase order identifier")
    _require_ints(qty)
    _require_money(unit_price)
    if qty <= 0:
        raise ValueError("Quantity must be positive")
    return unit_price.multiply(qty)


@dataclass(frozen=True)
class PurchaseOrder:
    po_id: str
    sku_key: str
    supplier_id: str
    qty: int
    unit_price: Money
    total: Money
    idempotency_key: str
    status: PurchaseOrderStatus
    approval_id: str | None = None
    erp_receipt: ERPReceipt | None = None
    failure_reason: str | None = None
    control_plane_decision: ControlPlaneDecision | None = None
    erp_submission_attempted: bool = False

    def matches(self, sku_key: str, supplier_id: str, qty: int, unit_price: Money) -> bool:
        return (
            type(qty) is int
            and isinstance(unit_price, Money)
            and self.sku_key == sku_key
            and self.supplier_id == supplier_id
            and self.qty == qty
            and self.unit_price.currency == unit_price.currency
            and self.unit_price == unit_price
        )

    def __post_init__(self) -> None:
        if not isinstance(self.erp_submission_attempted, bool):
            raise TypeError("Expected boolean ERP submission flag")
        if self.erp_submission_attempted and self.status is PurchaseOrderStatus.REJECTED:
            raise PurchaseOrderStateError("Cannot reject an order already submitted to ERP")
        expected = _total(
            self.po_id,
            self.sku_key,
            self.supplier_id,
            self.qty,
            self.unit_price,
            self.idempotency_key,
        )
        _require_money(self.total)
        if self.total != expected:
            raise ValueError("Incorrect purchase order total")
        if not isinstance(self.status, PurchaseOrderStatus):
            raise PurchaseOrderStateError("Invalid status")
        receipt = self.erp_receipt
        if receipt is not None and receipt.idempotency_key != self.idempotency_key:
            raise PurchaseOrderStateError("Receipt key mismatch")
        if self.status is PurchaseOrderStatus.CONFIRMED:
            if receipt is None or receipt.status is not ERPReceiptStatus.CONFIRMED:
                raise PurchaseOrderStateError("ERP confirmation required")
        elif self.status is PurchaseOrderStatus.FAILED:
            if receipt is None:
                if not (self.failure_reason or "").strip():
                    raise PurchaseOrderStateError("Failure reason required")
            elif receipt.status is not ERPReceiptStatus.REJECTED:
                raise PurchaseOrderStateError("Expected ERP rejection")
        elif receipt is not None:
            raise PurchaseOrderStateError("Unexpected receipt")
        if (
            self.status in (PurchaseOrderStatus.PENDING_APPROVAL, PurchaseOrderStatus.CONFIRMED)
            and self.failure_reason is not None
        ):
            raise PurchaseOrderStateError("Unexpected failure reason")


def build_purchase_order_intent(
    *,
    intent_id: str,
    po_id: str,
    sku_key: str,
    supplier_id: str,
    qty: int,
    unit_price: Money,
    idempotency_key: str,
    actor_role: Role,
) -> ActionIntent:
    return ActionIntent(
        intent_id=intent_id,
        action_type=ActionType.PURCHASE_ORDER,
        object_ref=po_id,
        amount=_total(po_id, sku_key, supplier_id, qty, unit_price, idempotency_key),
        reversibility=False,
        idempotency_key=idempotency_key,
        actor_role=actor_role,
    )


def mark_erp_submission_attempted(po: PurchaseOrder) -> PurchaseOrder:
    if po.status is not PurchaseOrderStatus.PENDING_APPROVAL:
        raise PurchaseOrderStateError("Pending purchase order required")
    return po if po.erp_submission_attempted else replace(po, erp_submission_attempted=True)


def transition_purchase_order(
    po: PurchaseOrder,
    target: PurchaseOrderStatus,
    *,
    erp_receipt: ERPReceipt | None = None,
    failure_reason: str | None = None,
) -> PurchaseOrder:
    if (
        po.status is not PurchaseOrderStatus.PENDING_APPROVAL
        or target is PurchaseOrderStatus.PENDING_APPROVAL
    ):
        raise PurchaseOrderStateError("Illegal purchase order transition")
    return replace(po, status=target, erp_receipt=erp_receipt, failure_reason=failure_reason)
