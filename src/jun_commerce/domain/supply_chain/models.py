from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta
from decimal import Decimal
from enum import Enum

from jun_commerce.domain.shared.control_plane import ControlPlaneDecision, PolicyReplayResult, Role
from jun_commerce.domain.shared.evidence import StopReason
from jun_commerce.domain.shared.money import CurrencyMismatchError, Money


class CheckpointStatus(str, Enum):  # noqa: UP042
    PENDING_APPROVAL = "pending_approval"
    COMPLETED = "completed"
    STOPPED = "stopped"
    REJECTED = "rejected"
    FAILED = "failed"


@dataclass(frozen=True)
class ArrivalTracking:
    po_id: str
    erp_po_no: str
    sku_key: str
    supplier_id: str
    quantity: int
    order_date: date
    lead_time_days: int
    eta_date: date
    status: str = "scheduled"

    def observe(self, observed_date: date) -> ArrivalTracking:
        if self.status == "scheduled" and observed_date >= self.eta_date:
            return replace(self, status="arrived")
        return self

    def __post_init__(self) -> None:
        _require_ints(self.quantity, self.lead_time_days)
        if self.quantity <= 0 or self.lead_time_days <= 0:
            raise ValueError("Quantity and lead time must be positive")
        if self.eta_date != self.order_date + timedelta(days=self.lead_time_days):
            raise ValueError("ETA differs from order date plus lead time")


@dataclass(frozen=True)
class PurchaseReview:
    """Capture the original quote and a non-binding MOQ comparison at planning time."""

    quantity: int
    supplier_moq: int
    carton: int
    total: Money
    reference_quantity: int
    reference_total: Money
    extra_cost: Money
    projected_policy: PolicyReplayResult | None


@dataclass(frozen=True)
class WorkflowCheckpoint:
    run_id: str
    sku_key: str
    as_of: date
    idempotency_key: str
    status: CheckpointStatus
    initiator_role: Role
    suggested_qty: int | None = None
    selected_supplier_id: str | None = None
    supplier_rationale: str = ""
    po_id: str | None = None
    approval_id: str | None = None
    erp_po_no: str | None = None
    arrival_tracking: ArrivalTracking | None = None
    stop_reason: StopReason | None = None
    detail: str = ""
    supplier_lead_time_days: int | None = None
    supplier_unit_price: Money | None = None
    purchase_review: PurchaseReview | None = None
    approval_policy: ControlPlaneDecision | None = None
    draft_amount: Money | None = None


class ReplenishmentStatus(str, Enum):  # noqa: UP042
    OK = "ok"
    STOP = "stop"


class ApprovalRoute(str, Enum):  # noqa: UP042
    AUTO = "auto"
    APPROVAL = "approval"
    MULTI_APPROVAL = "multi_approval"


def _require_ints(*values: int) -> None:
    if any(type(value) is not int for value in values):
        raise TypeError("Expected integer quantities and days")


def _require_money(value: Money) -> None:
    if not isinstance(value, Money):
        raise TypeError("Expected Money")
    if value.cents < 0:
        raise ValueError("Negative amount")


@dataclass(frozen=True)
class SalesWindow:
    window_days: int
    qty_sold: int
    qty_cancelled: int = 0
    is_promo: bool = False

    def __post_init__(self) -> None:
        _require_ints(self.window_days, self.qty_sold, self.qty_cancelled)
        if not isinstance(self.is_promo, bool):
            raise TypeError("Expected boolean promotion flag")

    @property
    def net_qty(self) -> int:
        return self.qty_sold - self.qty_cancelled


@dataclass(frozen=True)
class WarehouseStockBalance:
    scope: str
    available: int | None = None
    quantity: int | None = None
    defective: int = 0
    unavailable_other: int = 0

    def __post_init__(self) -> None:
        if self.scope not in ("local", "fba"):
            raise ValueError("Unknown warehouse scope")
        _require_ints(self.defective, self.unavailable_other)
        for value in (self.available, self.quantity):
            if value is not None:
                _require_ints(value)
        if self.available is None and self.quantity is None:
            raise ValueError("Missing warehouse balance")

    @property
    def sellable(self) -> int:
        if self.available is not None:
            return self.available
        assert self.quantity is not None
        return self.quantity

    @property
    def reserved(self) -> int:
        return 0 if self.quantity is None else self.quantity - self.sellable

    @property
    def has_negative_values(self) -> bool:
        return (
            (self.available is not None and self.available < 0)
            or (self.quantity is not None and self.quantity < 0)
            or min(self.reserved, self.defective, self.unavailable_other) < 0
        )


@dataclass(frozen=True)
class InventorySnapshot:
    on_hand: int
    fba: int
    reserved: int = 0
    unavailable: int = 0
    snapshot_at: datetime | None = None
    has_negative_source: bool = False

    def __post_init__(self) -> None:
        _require_ints(self.on_hand, self.fba, self.reserved, self.unavailable)
        if not isinstance(self.has_negative_source, bool):
            raise TypeError("Expected boolean negative source flag")

    @property
    def has_negative_inventory(self) -> bool:
        return (
            self.has_negative_source
            or min(self.on_hand, self.fba, self.reserved, self.unavailable) < 0
        )

    @classmethod
    def from_scope_balances(
        cls,
        local: WarehouseStockBalance,
        fba: WarehouseStockBalance,
        *,
        snapshot_at: datetime | None = None,
    ) -> InventorySnapshot:
        if (local.scope, fba.scope) != ("local", "fba"):
            raise ValueError("Expected local and FBA balances")
        return cls(
            on_hand=local.sellable,
            fba=fba.sellable,
            reserved=local.reserved + fba.reserved,
            unavailable=sum(b.defective + b.unavailable_other for b in (local, fba)),
            snapshot_at=snapshot_at,
            has_negative_source=local.has_negative_values or fba.has_negative_values,
        )


@dataclass(frozen=True)
class InTransitShipment:
    shipment_id: str
    qty: int
    eta_available: date
    confirmed: bool

    def __post_init__(self) -> None:
        if type(self.eta_available) is not date:
            raise TypeError("Expected date for eta_available")
        _require_ints(self.qty)
        if not isinstance(self.confirmed, bool):
            raise TypeError("Expected boolean confirmation")
        if not self.shipment_id.strip():
            raise ValueError("Missing shipment ID")


@dataclass(frozen=True)
class OpenPurchase:
    """An outstanding purchase order reserves demand, never sellable stock."""

    po_id: str
    qty: int
    pending_approval: bool
    erp_po_no: str | None = None

    def __post_init__(self) -> None:
        _require_ints(self.qty)
        if not isinstance(self.pending_approval, bool):
            raise TypeError("Expected boolean approval status")
        if self.qty <= 0 or not self.po_id.strip():
            raise ValueError("Missing purchase order or nonpositive quantity")
        if self.pending_approval and self.erp_po_no:
            raise ValueError("Pending approval cannot have an ERP confirmation")


@dataclass(frozen=True)
class ReplenishmentRule:
    lead_time_days: int
    safety_days: int
    moq: int
    carton: int
    unit_cost: Money
    budget: Money
    season_end: date | None = None

    def __post_init__(self) -> None:
        if self.season_end is not None and type(self.season_end) is not date:
            raise TypeError("Expected date for season_end")
        _require_ints(self.lead_time_days, self.safety_days, self.moq, self.carton)
        if min(self.lead_time_days, self.safety_days, self.moq) < 0:
            raise ValueError("Negative lead time, safety days or MOQ")
        _require_money(self.unit_cost)
        _require_money(self.budget)
        if self.unit_cost.currency != self.budget.currency:
            raise CurrencyMismatchError("Cost and budget currencies differ")


@dataclass(frozen=True)
class ReplenishmentDraft:
    idempotency_key: str
    sku_key: str
    as_of: date
    suggested_qty: int
    cargo_value: Money
    approval_route: ApprovalRoute
    control_plane_decision: ControlPlaneDecision | None = None

    def __post_init__(self) -> None:
        if type(self.as_of) is not date:
            raise TypeError("Expected date for as_of")
        _require_ints(self.suggested_qty)
        _require_money(self.cargo_value)
        if self.suggested_qty < 0:
            raise ValueError("Negative draft quantity")

    def matches(self, sku_key: str, qty: int, cargo: Money) -> bool:
        return (
            self.sku_key == sku_key
            and self.suggested_qty == qty
            and self.cargo_value.currency == cargo.currency
            and self.cargo_value == cargo
        )


@dataclass(frozen=True)
class ReplenishmentCalculation:
    daily_avg: Decimal
    target_arrival_date: date
    target_qty: Decimal
    effective_in_transit: int
    net_gap: Decimal
    suggested_qty: int
    cargo_value: Money
    open_purchase_qty: int = 0
    pending_approval_qty: int = 0

    @property
    def remaining_gap(self) -> Decimal:
        return max(Decimal(0), self.net_gap - self.open_purchase_qty)

    def budget_stop_reason(
        self, *limits: Money | None, unit_price: Money | None = None
    ) -> StopReason | None:
        amount = self.cargo_value if unit_price is None else unit_price.multiply(self.suggested_qty)
        for limit in limits:
            if limit is None:
                continue
            if amount.currency != limit.currency:
                return StopReason.MISSING_FX
            if amount > limit:
                return StopReason.BUDGET_CONFLICT
        return None

    def __post_init__(self) -> None:
        _require_ints(
            self.effective_in_transit,
            self.suggested_qty,
            self.open_purchase_qty,
            self.pending_approval_qty,
        )
        if not 0 <= self.pending_approval_qty <= self.open_purchase_qty:
            raise ValueError("Invalid open purchase quantities")
        _require_money(self.cargo_value)
        for value in (self.daily_avg, self.target_qty, self.net_gap):
            if not isinstance(value, Decimal) or not value.is_finite():
                raise TypeError("Expected finite Decimal")


@dataclass(frozen=True)
class ReplenishmentDecision:
    sku_key: str
    as_of: date
    idempotency_key: str
    status: ReplenishmentStatus
    inventory: InventorySnapshot | None
    calculation: ReplenishmentCalculation | None
    approval_route: ApprovalRoute | None
    stop_reason: StopReason | None = None
    stop_message: str | None = None
    reused_draft: bool = False
    deducted_shipment_ids: tuple[str, ...] = ()

    def to_summary_dict(self) -> dict[str, object]:
        """Keep calculation and inventory separate, with money in cents and currency."""
        result = asdict(self)
        if self.calculation is not None:
            if self.calculation.open_purchase_qty:
                result["calculation"]["remaining_gap"] = self.calculation.remaining_gap
            else:
                # Keep the existing summary contract for standalone inventory calculations.
                result["calculation"].pop("open_purchase_qty")
                result["calculation"].pop("pending_approval_qty")
        if self.inventory is not None:
            result["inventory"] = {
                "on_hand": self.inventory.on_hand,
                "fba": self.inventory.fba,
                "reserved": self.inventory.reserved,
                "unavailable": self.inventory.unavailable,
                "snapshot_at": self.inventory.snapshot_at,
            }
        result["status"] = self.status.value
        result["approval_route"] = self.approval_route.value if self.approval_route else None
        result["stop_reason"] = self.stop_reason.value if self.stop_reason else None
        return result
