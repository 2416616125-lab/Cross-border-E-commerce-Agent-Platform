from collections.abc import Callable, Iterable, Mapping
from datetime import date
from threading import RLock

from jun_commerce.domain.supply_chain import (
    PurchaseOrder,
    PurchaseOrderConflictError,
    PurchaseOrderStateError,
    PurchaseOrderStatus,
)
from jun_commerce.domain.supply_chain.models import (
    InTransitShipment,
    InventorySnapshot,
    ReplenishmentDraft,
    ReplenishmentRule,
    SalesWindow,
)


class InMemorySalesRepository:
    def __init__(self, data: Mapping[tuple[str, date], Iterable[SalesWindow]]) -> None:
        self._data = {key: tuple(rows) for key, rows in data.items()}

    def get_sales_windows(self, sku_key: str, as_of: date) -> tuple[SalesWindow, ...]:
        return self._data.get((sku_key, as_of), ())


class InMemoryInventoryRepository:
    def __init__(self, data: Mapping[tuple[str, date], InventorySnapshot]) -> None:
        self._data = dict(data)

    def get_inventory(self, sku_key: str, as_of: date) -> InventorySnapshot | None:
        return self._data.get((sku_key, as_of))


class InMemoryInTransitRepository:
    def __init__(self, data: Mapping[tuple[str, date], Iterable[InTransitShipment]]) -> None:
        self._data = {key: tuple(rows) for key, rows in data.items()}

    def list_in_transit(self, sku_key: str, as_of: date) -> tuple[InTransitShipment, ...]:
        return self._data.get((sku_key, as_of), ())


class InMemoryRuleRepository:
    def __init__(self, data: Mapping[str, ReplenishmentRule]) -> None:
        self._data = dict(data)

    def get_rule(self, sku_key: str) -> ReplenishmentRule | None:
        return self._data.get(sku_key)


class InMemoryDraftRepository:
    def __init__(self) -> None:
        self._lock = RLock()
        self._data: dict[str, ReplenishmentDraft] = {}

    def _purchase_rollback(self) -> Callable[[], None]:
        with self._lock:
            _data = self._data.copy()

        def rollback() -> None:
            with self._lock:
                self._data = _data

        return rollback

    def get_by_idempotency_key(self, idempotency_key: str) -> ReplenishmentDraft | None:
        with self._lock:
            return self._data.get(idempotency_key)

    def save(self, draft: ReplenishmentDraft) -> None:
        with self._lock:
            previous = self._data.get(draft.idempotency_key)
            if previous is not None and not previous.matches(
                draft.sku_key, draft.suggested_qty, draft.cargo_value
            ):
                raise ValueError("Draft key already in use")
            self._data[draft.idempotency_key] = draft


class InMemoryPurchaseOrderRepository:
    def __init__(self) -> None:
        self._lock = RLock()
        self._orders: dict[str, PurchaseOrder] = {}
        self._ids: dict[str, str] = {}

    def _purchase_rollback(self) -> Callable[[], None]:
        with self._lock:
            _orders = self._orders.copy()
            _ids = self._ids.copy()

        def rollback() -> None:
            with self._lock:
                self._orders = _orders
                self._ids = _ids

        return rollback

    def get(self, po_id: str) -> PurchaseOrder | None:
        with self._lock:
            return self._orders.get(po_id)

    def get_by_idempotency_key(self, idempotency_key: str) -> PurchaseOrder | None:
        with self._lock:
            po_id = self._ids.get(idempotency_key)
            return self.get(po_id) if po_id is not None else None

    def save(self, po: PurchaseOrder) -> None:
        with self._lock:
            previous = self.get(po.po_id)
            if self._ids.get(po.idempotency_key, po.po_id) != po.po_id:
                raise PurchaseOrderConflictError("Key already in use")
            if previous is not None:
                if (
                    previous.idempotency_key != po.idempotency_key
                    or previous.approval_id != po.approval_id
                    or previous.control_plane_decision != po.control_plane_decision
                    or not previous.matches(po.sku_key, po.supplier_id, po.qty, po.unit_price)
                ):
                    raise PurchaseOrderConflictError("Order details changed")
                if previous.erp_submission_attempted and not po.erp_submission_attempted:
                    raise PurchaseOrderStateError("Cannot clear ERP submission flag")
                if previous.status is not PurchaseOrderStatus.PENDING_APPROVAL and previous != po:
                    raise PurchaseOrderStateError("Order already closed")
            self._orders[po.po_id] = po
            self._ids[po.idempotency_key] = po.po_id
