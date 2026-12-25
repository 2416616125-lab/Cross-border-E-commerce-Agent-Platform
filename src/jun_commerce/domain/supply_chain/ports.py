from collections.abc import Sequence
from datetime import date
from typing import Protocol

from .models import (
    InTransitShipment,
    InventorySnapshot,
    ReplenishmentDraft,
    ReplenishmentRule,
    SalesWindow,
    WorkflowCheckpoint,
)
from .purchase_order import ERPReceipt, PurchaseOrder
from .supplier_scoring import SupplierCandidate


class CheckpointRepository(Protocol):
    def get(self, run_id: str) -> WorkflowCheckpoint | None: ...

    def get_by_idempotency_key(self, idempotency_key: str) -> WorkflowCheckpoint | None: ...

    def save(self, checkpoint: WorkflowCheckpoint) -> None: ...

    def list_all(self) -> tuple[WorkflowCheckpoint, ...]: ...


class SalesRepository(Protocol):
    def get_sales_windows(self, sku_key: str, as_of: date) -> Sequence[SalesWindow]: ...


class InventoryRepository(Protocol):
    def get_inventory(self, sku_key: str, as_of: date) -> InventorySnapshot | None: ...


class InTransitRepository(Protocol):
    def list_in_transit(self, sku_key: str, as_of: date) -> Sequence[InTransitShipment]: ...


class RuleRepository(Protocol):
    def get_rule(self, sku_key: str) -> ReplenishmentRule | None: ...


class DraftRepository(Protocol):
    def get_by_idempotency_key(self, idempotency_key: str) -> ReplenishmentDraft | None: ...

    def save(self, draft: ReplenishmentDraft) -> None: ...


class PurchaseOrderRepository(Protocol):
    def get(self, po_id: str) -> PurchaseOrder | None: ...

    def get_by_idempotency_key(self, idempotency_key: str) -> PurchaseOrder | None: ...

    def save(self, po: PurchaseOrder) -> None: ...


class ERPPort(Protocol):
    def create_purchase_order(self, po: PurchaseOrder) -> ERPReceipt: ...


class SupplierRepository(Protocol):
    def exists(self, supplier_id: str) -> bool: ...


class SupplierCatalogRepository(Protocol):
    def list_candidates(self, sku_key: str) -> Sequence[SupplierCandidate]: ...
