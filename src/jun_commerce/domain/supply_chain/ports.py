from collections.abc import Sequence
from datetime import date
from typing import Protocol

from .models import (
    InTransitShipment,
    InventorySnapshot,
    ReplenishmentDraft,
    ReplenishmentRule,
    SalesWindow,
)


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
