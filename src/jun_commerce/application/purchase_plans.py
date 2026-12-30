"""Submitted plans freeze supplier quotes and batches before creating any purchase order."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from functools import partial
from threading import RLock
from typing import Annotated, Any, Literal, Protocol
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StringConstraints,
    model_validator,
)

from jun_commerce.application.research_handoff import (
    ResearchHandoffRequest,
    ResearchHandoffResponse,
)
from jun_commerce.application.supply_chain_service import SupplyChainService
from jun_commerce.domain.procurement_v2.models import ProcurementPlanOption, ProcurementV2Result
from jun_commerce.domain.procurement_v2.planner import _scale, _scaled_cost
from jun_commerce.domain.shared.accounts import (
    Account,
    FeatureCode,
    derive_supply_chain_role,
    require_feature,
)
from jun_commerce.domain.shared.control_plane import (
    ActionLedgerRecord,
    ActionType,
    ApprovalSnapshot,
    ApprovalState,
    AutonomyLevel,
    InvalidStateTransitionError,
    PermissionDenied,
    RBACGuard,
    Role,
)
from jun_commerce.domain.shared.fx import ExchangeRate
from jun_commerce.domain.shared.money import Money
from jun_commerce.domain.supply_chain import (
    CheckpointStatus,
    ERPReceiptStatus,
    PurchaseOrder,
    PurchaseOrderStatus,
    SupplierSelectionResult,
    WorkflowCheckpoint,
)
from jun_commerce.domain.supply_chain.models import OpenPurchase, PurchaseReview, ReplenishmentDraft
from jun_commerce.domain.supply_chain.replenishment import purchase_coverage

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
Status = Literal[
    "draft",
    "submitted",
    "withdrawn",
    "pending_approval",
    "approved",
    "scheduled",
    "arrived",
    "rejected",
    "failed",
    "partial",
]


class PlanConflictError(Exception):
    """Stale version, conflicting request number or incompatible state."""


class OpenPurchaseConflictError(PlanConflictError):
    """An outstanding PO already reserves all or part of the requested units."""


class PlanNotFoundError(Exception):
    """Unknown plan or expired preview."""


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SupplierChange(Model):
    compliance_status: str = Field(min_length=1, max_length=64)
    quality_note: str = Field(default="", max_length=500)
    valid_from: date | None = None
    valid_to: date | None = None
    version: StrictInt = Field(ge=0)
    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class SupplierRecord(Model):
    supplier_id: str
    supplier_name: str
    compliance_status: str
    quality_note: str = Field(default="", max_length=500)
    valid_from: date | None = None
    valid_to: date | None = None
    version: int = 0
    updated_by: str = ""
    updated_at: datetime | None = None
    reason: str = ""

    @model_validator(mode="after")
    def check_dates(self) -> SupplierRecord:
        if self.valid_from and self.valid_to and self.valid_from > self.valid_to:
            raise ValueError("Invalid supplier validity")
        return self

    @property
    def effective_status(self) -> str:
        if self.compliance_status == "ok":
            if self.valid_from and date.today() < self.valid_from:
                return "pending"
            if self.valid_to and date.today() > self.valid_to:
                return "expired"
        return self.compliance_status


class Quote(Model):
    store_name: Name = "default"
    budget_currency: Literal["CNY", "USD"] = "CNY"
    sku_key: str
    product_name: str = ""
    stock_source: str = "演示案例"
    valid_from: date | None = None
    valid_to: date | None = None
    supplier_id: str
    name: str
    unit_price: Money
    lead_time_days: int
    minimum_qty: int
    moq: int
    carton: int
    score: str
    quality_note: str = ""
    recommendation: str = ""
    recommended: bool
    budget: Money | None = None
    open_purchase_qty: int = 0
    additional_limit: int | None = None


class ScreenedCatalog(Model):
    quotes: list[Quote]
    reviews: dict[str, SupplierSelectionResult]


class Price(Model):
    cents: StrictInt = Field(gt=0)
    currency: str = Field(pattern="^(CNY|USD)$")


class Item(Model):
    sku_key: Name
    supplier_id: Name
    order_qty: StrictInt = Field(gt=0, le=10**9)
    unit_price: Price
    order_date: date
    expected_arrival_date: date


Items = Annotated[list[Item], Field(min_length=1, max_length=200)]


class PlanFields(Model):
    store_name: Name = "default"
    budget_currency: Literal["CNY", "USD"] = "CNY"
    name: Name
    purpose: Name = "日常补货"
    budget_cents: StrictInt | None = Field(default=None, gt=0, le=10**14)
    notes: str = Field(default="", max_length=1000)
    lines: Items | None = None
    submit: StrictBool = False


class CreatePlan(PlanFields):
    idempotency_key: Name
    preview_id: Name | None = None
    option_id: Name | None = None


class EditPlan(PlanFields):
    version: StrictInt = Field(gt=0)


class Version(Model):
    version: StrictInt = Field(gt=0)


class Withdrawal(Version):
    reason: str = Field(default="", max_length=500)


class RetryLine(Version):
    idempotency_key: Name
    reason: str = Field(default="", max_length=500)


class PlanLine(Item):
    attempt_no: int = Field(default=1, ge=1)
    store_explicit: bool = False
    store_name: Name = "default"
    budget_currency: Literal["CNY", "USD"] = "CNY"
    line_no: int
    status: Status
    run_id: str | None = None
    approval_id: str | None = None
    po_id: str | None = None
    erp_po_no: str | None = None
    approved_by: tuple[str, ...] = ()
    required_approvers: tuple[str, ...] = ()
    risk_level: str | None = None
    policy_version: str | None = None
    purchase_review: PurchaseReview | None = None
    detail: str = ""


class PlanEvent(Model):
    at: datetime
    action: str
    actor: str
    detail: str


class Plan(Model):
    fx: ExchangeRate | None = None
    store_name: Name = "default"
    budget_currency: Literal["CNY", "USD"] = "CNY"
    plan_id: str
    source: Literal["manual", "smart"]
    name: str
    purpose: str = "日常补货"
    notes: str
    option_id: str | None
    version: int = 1
    status: Status
    created_by: str
    created_at: datetime
    updated_at: datetime
    total_cost: Money
    budget: Money | None
    selected_option: ProcurementPlanOption | None = None
    deferred_skus: tuple[str, ...] = ()
    reason: str
    lines: list[PlanLine]
    history: list[PlanEvent] = Field(default_factory=list)

    def record(self, actor: str, action: str, detail: str = "") -> None:
        self.updated_at = datetime.now(UTC)
        self.history.append(
            PlanEvent(at=self.updated_at, actor=actor, action=action, detail=detail)
        )


class Execution(Model):
    """Trusted service-only snapshot. Never accepted from or returned to a client."""

    store_explicit: bool = False
    store_name: Name = "default"
    run: WorkflowCheckpoint
    order: PurchaseOrder | None = None
    draft: ReplenishmentDraft | None = None
    # Preserve the closed draft authorization after conversion to a separate PO ticket.
    draft_approval: ApprovalSnapshot | None = None
    draft_ledger: ActionLedgerRecord | None = None
    # Draft ledgers reference the SKU, so bind the independent intent separately.
    draft_intent_id: str | None = None
    approval: ApprovalSnapshot
    ledger: ActionLedgerRecord

    @property
    def draft_only(self) -> bool:
        # A replenishment without a workflow has no resumable run.
        return self.run.run_id == f"draft:{self.approval.approval_id}"

    @model_validator(mode="after")
    def _require_target(self) -> Execution:
        if self.order is None and self.draft is None:
            raise ValueError("Missing purchase target")
        return self


class SavedPlan(Model):
    document: Plan
    owner: str
    request: CreatePlan
    execution_key: str = Field(default_factory=lambda: uuid4().hex)
    executed_version: int | None = None
    retry_requests: dict[str, dict[str, Any]] = Field(default_factory=dict)
    attempt_history: list[dict[str, Any]] = Field(default_factory=list)
    executions: dict[int, Execution] = Field(default_factory=dict)


class PlanStore(Protocol):
    def apply_research_handoff(
        self,
        owner: str,
        body: ResearchHandoffRequest,
        *,
        protected_skus: set[tuple[str, str]],
        protected_supplier_codes: set[str],
    ) -> ResearchHandoffResponse: ...
    def apply_rma_restock(
        self,
        rma_id: str,
        sku: str,
        restock_qty: int,
        *,
        store_name: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, object]: ...
    def supplier_overrides(self) -> dict[str, SupplierRecord]: ...
    def update_supplier(self, record: SupplierRecord, expected_version: int) -> None: ...
    def transaction(self) -> AbstractContextManager[None]: ...
    def all(self) -> list[SavedPlan]: ...
    def standalone_executions(self) -> list[Execution]: ...
    def save_standalone_execution(self, execution: Execution) -> None: ...
    def open_lines(self) -> Iterator[PlanLine]: ...
    def linked_runs(self) -> set[str]: ...
    def last_approval_sequence(self) -> int: ...
    def read(self, plan_id: str) -> SavedPlan: ...
    def existing(self, owner: str, key: str, preview: str | None) -> SavedPlan | None: ...
    def linked(self, run_id: str | None, approval_id: str | None) -> SavedPlan | None: ...
    def save(self, record: SavedPlan) -> None: ...
    def save_preview(self, preview_id: str, owner: str, preview: ProcurementV2Result) -> None: ...
    def get_preview(self, preview_id: str, owner: str) -> ProcurementV2Result | None: ...
    def close(self) -> None: ...


def stock_key(store_name: str, sku: str) -> str:
    return f"{len(store_name)}:{store_name}{sku}"


class PurchasePlans:
    def __init__(
        self,
        store: PlanStore,
        service: SupplyChainService,
        catalog: Callable[[], ScreenedCatalog],
        restore_receipt: Callable[[PurchaseOrder], None] | None,
        stock_sources: Mapping[str, tuple[SupplyChainService, date]],
        resolve_fx: Callable[[date | None], ExchangeRate | None] | None = None,
        stores: frozenset[str] = frozenset(),
    ) -> None:
        self.unpriced: set[tuple[str, str]] = set()
        self.resolve_fx = resolve_fx
        self.stores = stores
        self.store = store
        self.service = service
        self._erp = service.erp_port
        self.catalog = catalog
        self._stock_sources = stock_sources
        self._restore_receipt = restore_receipt
        self._local_lock = RLock()
        self.refresh_suppliers: Callable[[], None] | None = None
        self.supplier_directory: Callable[[], dict[str, SupplierRecord]] = dict
        self.reload_stock: Callable[[bool], dict[str, object]] | None = None
        if restore_receipt:
            self.sync()

    @contextmanager
    def inventory(self) -> Iterator[None]:
        with self._local_lock:
            if self.refresh_suppliers:
                self.refresh_suppliers()
            yield

    def apply_research_handoff(
        self,
        owner: str,
        body: ResearchHandoffRequest,
        *,
        protected_skus: set[tuple[str, str]],
        protected_supplier_codes: set[str],
    ) -> ResearchHandoffResponse:
        with self._local_lock:
            result = self.store.apply_research_handoff(
                owner,
                body,
                protected_skus=protected_skus,
                protected_supplier_codes=protected_supplier_codes,
            )
            if not result.idempotent_replay and self.refresh_suppliers:
                self.refresh_suppliers()
            return result

    def reload(self, refresh_erp_config: bool) -> dict[str, object]:
        with self._local_lock:
            if not self.reload_stock:
                raise PlanConflictError
            return self.reload_stock(refresh_erp_config)

    def apply_rma_restock(
        self,
        rma_id: str,
        sku: str,
        restock_qty: int,
        *,
        store_name: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, object]:
        with self._local_lock:
            result = self.store.apply_rma_restock(
                rma_id, sku, restock_qty, store_name=store_name, idempotency_key=idempotency_key
            )
            if result["applied"] and self.reload_stock:
                self.reload_stock(False)
            return result

    def suppliers(self) -> list[SupplierRecord]:
        with self.inventory():
            return list(self.supplier_directory().values())

    def maintain_supplier(
        self, account: Account, supplier_id: str, change: SupplierChange
    ) -> SupplierRecord:
        with self.inventory(), self.store.transaction():
            current = self.supplier_directory().get(supplier_id)
            if not current:
                raise PlanNotFoundError
            if current.version != change.version:
                raise PlanConflictError
            record = SupplierRecord.model_validate(
                {
                    **current.model_dump(),
                    **change.model_dump(exclude_unset=True),
                    "version": change.version + 1,
                    "updated_by": account.username,
                    "updated_at": datetime.now(UTC),
                }
            )
            self.store.update_supplier(record, change.version)
            return record

    def publish_inventory(
        self,
        service: SupplyChainService,
        sources: Mapping[str, tuple[SupplyChainService, date]],
        stores: frozenset[str],
        catalog: Callable[[], ScreenedCatalog],
        restore: Callable[[PurchaseOrder], None],
    ) -> None:
        self.service = service
        self._stock_sources = sources
        self.stores = stores
        self.catalog = catalog
        self._erp = service.erp_port
        self._restore_receipt = restore

    def sync(self) -> None:
        with self._transaction():
            pass

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        # Keep the same worker serialized through commit and any subsequent rollback.
        with self._local_lock:
            service = self.service
            undo: list[Callable[[], None]] = []
            if self._restore_receipt:
                for owner in (
                    service.control_plane,
                    service.draft_repo,
                    service.po_repo,
                    service.checkpoint_repo,
                ):
                    snapshot = getattr(owner, "_purchase_rollback", None)
                    if snapshot:
                        undo.append(snapshot())
            snapshot_erp = getattr(self._erp, "snapshot_state", None)
            restore_erp = getattr(self._erp, "restore_state", None)
            if callable(snapshot_erp) and callable(restore_erp):
                undo.append(partial(restore_erp, snapshot_erp()))
            try:
                with self.store.transaction():
                    if self.refresh_suppliers:
                        self.refresh_suppliers()
                    self._refresh()
                    yield
            except BaseException:
                for rollback in reversed(undo):
                    rollback()
                raise

    def _refresh(self) -> None:
        # A worker may confirm an order after another has loaded its pending approval.
        # Restore those receipts too, so the next simulated PO number stays unique.
        states = self.store.standalone_executions()
        for entry in self.store.all():
            states.extend(
                Execution.model_validate(item["execution"]) for item in entry.attempt_history
            )
            states.extend(entry.executions.values())
        states.sort(key=lambda s: int(s.ledger.record_id.removeprefix("record-")))
        latest = {s.run.idempotency_key: s for s in states}
        for state in states:
            self._restore(
                state,
                superseded=state.draft_only and latest[state.run.idempotency_key] is not state,
            )
        self.service.sync_approval_sequence(self.store.last_approval_sequence())

    def _restore_draft(self, state: Execution, superseded: bool) -> None:
        draft, run = state.draft, state.run
        if draft is None:
            if state.draft_approval or state.draft_ledger or state.draft_intent_id:
                raise PlanConflictError
            return
        policy = draft.control_plane_decision
        previous = self.service.draft_repo.get_by_idempotency_key(run.idempotency_key)
        if (
            not policy
            or draft.idempotency_key != run.idempotency_key
            or draft.sku_key != run.sku_key
            or draft.as_of != run.as_of
            or draft.suggested_qty != run.suggested_qty
            or draft.cargo_value != run.draft_amount
            or draft.approval_route.value != policy.outcome.value
            or (
                not superseded
                and previous
                and previous.control_plane_decision
                and previous != draft
                and not state.draft_only
            )
        ):
            raise PlanConflictError
        if state.order is None:
            approval, ledger = state.approval, state.ledger
            if (
                state.draft_approval
                or state.draft_ledger
                or run.po_id is not None
                or run.approval_policy != policy
                or run.approval_id != approval.approval_id
                or run.erp_po_no
                or run.arrival_tracking
                or run.status
                not in (
                    CheckpointStatus.PENDING_APPROVAL,
                    CheckpointStatus.REJECTED,
                    CheckpointStatus.STOPPED,
                )
                or (
                    run.status is CheckpointStatus.REJECTED
                    and approval.state is not ApprovalState.REJECTED
                )
                or (run.status is CheckpointStatus.STOPPED)
                != (approval.state is ApprovalState.EXECUTED)
            ):
                raise PlanConflictError
        elif policy.approval_id:
            if (
                not state.draft_approval
                or not state.draft_ledger
                or state.draft_approval.state is not ApprovalState.EXECUTED
                or state.draft_approval.approval_id == state.approval.approval_id
            ):
                raise PlanConflictError
            approval, ledger = state.draft_approval, state.draft_ledger
        else:
            if (
                policy.outcome.value != "auto"
                or state.draft_approval
                or state.draft_ledger
                or state.draft_intent_id
            ):
                raise PlanConflictError
            self.service.draft_repo.save(draft)
            return
        if (
            policy.approval_id != approval.approval_id
            or state.draft_intent_id != approval.intent_id
            or ledger.record_id != "record-" + approval.approval_id.removeprefix("approval-")
            or policy.required_approvers != approval.required_approvers
            or ledger.action_type is not ActionType.DRAFT
            or ledger.object_ref != run.sku_key
            or ledger.idempotency_key != run.idempotency_key
            or ledger.policy_version != policy.policy_version
            or ledger.outcome != policy.outcome
            or ledger.risk_level != policy.risk_level
        ):
            raise PlanConflictError
        try:
            self.service.control_plane.restore_purchase_approval(approval, ledger)
        except InvalidStateTransitionError as exc:
            raise PlanConflictError from exc
        if not superseded:
            self.service.draft_repo.save(draft)

    def _restore(self, state: Execution, *, superseded: bool = False) -> None:
        service = self.service
        run, order, approval = state.run, state.order, state.approval
        current = service.get_checkpoint(run.run_id)
        if not self._restore_receipt:
            raise ValueError("Cannot import simulated purchases into a live ERP")
        if service.erp_port is not self._erp:
            raise PermissionDenied("ERP changed since plan initialization")
        self._restore_draft(state, superseded)
        if state.draft_only:
            if order or current:
                raise PlanConflictError
            return
        if current and current.po_id is None and order is not None:
            if (
                not state.draft_approval
                or current.approval_id != state.draft_approval.approval_id
                or not state.draft
                or current.approval_policy != state.draft.control_plane_decision
            ):
                raise PlanConflictError
            current = replace(
                current,
                po_id=run.po_id,
                approval_id=run.approval_id,
                approval_policy=run.approval_policy,
            )
        if order is None:
            if (
                current
                and current != run
                and (
                    current.status is not CheckpointStatus.PENDING_APPROVAL
                    or replace(
                        current, status=run.status, detail=run.detail, stop_reason=run.stop_reason
                    )
                    != run
                )
            ):
                raise PlanConflictError
            assert service.checkpoint_repo is not None
            service.checkpoint_repo.save(run)
            return
        if (
            state.ledger.action_type is not ActionType.PURCHASE_ORDER
            or order.po_id != run.po_id
            or order.po_id != approval.intent_id
            or order.approval_id != approval.approval_id
            or approval.approval_id != run.approval_id
            or order.sku_key != run.sku_key
            or order.supplier_id != run.selected_supplier_id
            or order.qty != run.suggested_qty
            or order.unit_price != run.supplier_unit_price
            or run.idempotency_key != order.idempotency_key
            or state.ledger.idempotency_key != order.idempotency_key
            or order.control_plane_decision != run.approval_policy
            or not run.approval_policy
            or run.approval_policy.approval_id != approval.approval_id
            or run.approval_policy.required_approvers != approval.required_approvers
            or run.approval_policy.policy_version != state.ledger.policy_version
            or run.approval_policy.outcome != state.ledger.outcome
            or run.approval_policy.risk_level != state.ledger.risk_level
        ):
            raise ValueError("Purchase snapshot mismatch")
        if order.status is PurchaseOrderStatus.CONFIRMED:
            if (
                approval.state is not ApprovalState.EXECUTED
                or run.status is not CheckpointStatus.COMPLETED
                or order.erp_submission_attempted is not True
                or not order.erp_receipt
                or order.erp_receipt.status is not ERPReceiptStatus.CONFIRMED
                or order.erp_receipt.idempotency_key != order.idempotency_key
                or order.erp_receipt.po_number != run.erp_po_no
                or not run.arrival_tracking
                or run.arrival_tracking.erp_po_no != run.erp_po_no
                or run.arrival_tracking.po_id != order.po_id
            ):
                raise PlanConflictError
        elif run.erp_po_no or run.arrival_tracking or run.status is CheckpointStatus.COMPLETED:
            raise PlanConflictError
        local = service.po_repo.get(order.po_id)
        if current and current != run:
            # A completed checkpoint can only advance from scheduled to arrived.
            if current.status is CheckpointStatus.COMPLETED and current.arrival_tracking:
                arrival = current.arrival_tracking
                expected = replace(current, arrival_tracking=replace(arrival, status="arrived"))
            elif current.status is CheckpointStatus.PENDING_APPROVAL:
                expected = replace(
                    current,
                    status=run.status,
                    detail=run.detail,
                    erp_po_no=run.erp_po_no,
                    arrival_tracking=run.arrival_tracking,
                )
            else:
                raise PlanConflictError
            if expected != run:
                raise PlanConflictError
        if (
            local
            and local != order
            and (
                local.status is not PurchaseOrderStatus.PENDING_APPROVAL
                or local.erp_submission_attempted
                or replace(
                    local,
                    status=order.status,
                    erp_receipt=order.erp_receipt,
                    failure_reason=order.failure_reason,
                    erp_submission_attempted=order.erp_submission_attempted,
                )
                != order
            )
        ):
            raise PlanConflictError
        try:
            service.control_plane.restore_purchase_approval(approval, state.ledger)
        except InvalidStateTransitionError as exc:
            raise PlanConflictError from exc
        if order.status is PurchaseOrderStatus.CONFIRMED:
            assert order.erp_receipt is not None
            number = order.erp_receipt.po_number
            owns = getattr(self._erp, "owns_receipt_number", None)
            if owns is None or owns(number):
                self._restore_receipt(order)
            elif not isinstance(number, str) or not re.fullmatch(
                r"(?:LOCAL-PO|PO-[0-9]{4})-0*[1-9][0-9]*", number
            ):
                raise ValueError("Foreign ERP confirmation")
            # A different simulator's receipt remains authoritative only in the repositories.
        if current == run and local == order:
            return
        service.po_repo.save(order)
        assert service.checkpoint_repo is not None
        service.checkpoint_repo.save(run)

    def resolve_store(self, store_name: str | None) -> str:
        if store_name is not None:
            return store_name
        if len(self.stores) > 1:
            raise ValueError("Specify a store")
        return next(iter(self.stores), "default")

    def _purchase_store(self, sku: str, stored: str, explicit: bool) -> str:
        """Resolve legacy lines using inventory, even when a supplier has been excluded."""
        if explicit or stored != "default":
            return stored
        matches = [name for name in self.stores if stock_key(name, sku) in self._stock_sources]
        if len(matches) > 1:
            raise PlanConflictError("Ambiguous legacy purchase store")
        return matches[0] if matches else stored

    @staticmethod
    def _reserves(entry: PlanLine | Execution, scope: str) -> bool:
        # Unattributed orders must reduce demand in every possible store.
        return entry.store_name == scope or (
            not entry.store_explicit and entry.store_name == "default"
        )

    def _open_purchases(
        self, *, store_name: str | None = None, retry_key: str | None = None
    ) -> dict[str, list[OpenPurchase]]:
        """Read in the caller's transaction. Plan POs also appear in the checkpoint store."""
        orders: dict[str, list[OpenPurchase]] = {}
        scope = self.resolve_store(store_name)
        for line in self.store.open_lines():
            if not self._reserves(line, scope):
                continue
            assert line.po_id
            orders.setdefault(line.sku_key, []).append(
                OpenPurchase(
                    line.po_id, line.order_qty, line.status == "pending_approval", line.erp_po_no
                )
            )

        # Shared snapshots supersede cached copies. Retain local-only reservations
        # for live ERP sessions.
        standalone = self.store.standalone_executions()
        persisted = self.store.linked_runs() | {item.run.run_id for item in standalone}
        standalone.extend(
            self._snapshot(run, *self._local_store(run.idempotency_key))
            for run in self.service.list_checkpoints()
            if run.po_id and run.approval_id and run.run_id not in persisted
        )
        for execution in standalone:
            if not self._reserves(execution, scope):
                continue
            run, po, state = execution.run, execution.order, execution.approval.state
            if po is None or run.idempotency_key == retry_key or state is ApprovalState.REJECTED:
                continue
            if run.arrival_tracking and run.arrival_tracking.status == "arrived":
                continue
            if po.status not in (PurchaseOrderStatus.FAILED, PurchaseOrderStatus.REJECTED):
                orders.setdefault(po.sku_key, []).append(
                    OpenPurchase(po.po_id, po.qty, state is ApprovalState.PENDING, run.erp_po_no)
                )
        return orders

    def open_purchases(self, store_name: str | None = None) -> dict[str, list[OpenPurchase]]:
        with self._local_lock, self.store.transaction():
            return self._open_purchases(store_name=store_name)

    def pending_checkpoints(self) -> tuple[WorkflowCheckpoint, ...]:
        """Exclude locally cached tickets whose persisted batch is no longer pending."""
        with self._transaction():
            pending = tuple(
                run
                for run in self.service.list_checkpoints()
                if run.status is CheckpointStatus.PENDING_APPROVAL and run.approval_id
            )
            if not pending:
                return ()
            linked = self.store.linked_runs()
            awaiting = {
                line.run_id for line in self.store.open_lines() if line.status == "pending_approval"
            }
            return tuple(
                run for run in pending if run.run_id not in linked or run.run_id in awaiting
            )

    @contextmanager
    def replenishing(
        self,
        sku: str,
        key: str | None,
        *,
        implicit_key: Callable[[Sequence[OpenPurchase]], str] | None = None,
        store_name: str | None = None,
        actor_role: Role = Role.PLANNER,
    ) -> Iterator[Sequence[OpenPurchase]]:
        """Serialize standalone PO creation with plan execution and approval decisions."""
        with self._transaction():
            ledger = self.service.control_plane.ledger
            offset = len(ledger)
            scope = self.resolve_store(store_name)
            self._check_pricing(scope, sku)
            orders = self._open_purchases(store_name=scope, retry_key=key).get(sku, ())
            if not key and implicit_key:
                key = implicit_key(orders)
            if key:
                previous, explicit = self._standalone_store(key)
                if previous is not None and self._purchase_store(sku, previous, explicit) != scope:
                    raise PlanConflictError("idempotency_conflict")
            with self.service.standalone_request(key, scope):
                yield orders
            # An automatically approved draft can already have a PO on first run.
            if key:
                assert self.service.checkpoint_repo is not None
                run = self.service.checkpoint_repo.get_by_idempotency_key(key)
                if run and run.approval_id and not self.store.linked(run.run_id, None):
                    self._save_standalone(run, previous or scope, previous is None or explicit)
                    return
            # /replenish and early stops can issue a ticket without a resumable run.
            for row in ledger.query()[offset:]:
                if row.action_type is not ActionType.DRAFT or not row.approval_id:
                    continue
                draft = self.service.draft_repo.get_by_idempotency_key(row.idempotency_key)
                if (
                    not draft
                    or not draft.control_plane_decision
                    or draft.control_plane_decision.approval_id != row.approval_id
                ):
                    raise PlanConflictError
                self._save_standalone(
                    WorkflowCheckpoint(
                        f"draft:{row.approval_id}",
                        draft.sku_key,
                        draft.as_of,
                        draft.idempotency_key,
                        CheckpointStatus.PENDING_APPROVAL,
                        actor_role,
                        suggested_qty=draft.suggested_qty,
                        approval_id=row.approval_id,
                        approval_policy=draft.control_plane_decision,
                        draft_amount=draft.cargo_value,
                    ),
                    scope,
                )

    def _stock_source(self, store_name: str, sku: str) -> tuple[SupplyChainService, date] | None:
        source = self._stock_sources.get(stock_key(store_name, sku))
        if source is None and not self.stores and store_name == "default":
            return self._stock_sources.get(sku)
        return source

    def _additional_limit(
        self, sku: str, orders: Sequence[OpenPurchase], store_name: str | None = None
    ) -> int | None:
        source = self._stock_source(self.resolve_store(store_name), sku)
        if not source:
            return None
        service, as_of = source
        decision = service._preview_replenishment(
            sku, as_of, "plan-check", service.policy_registry.active, open_purchases=orders
        )
        if decision.stop_reason or not decision.calculation:
            return None
        return decision.calculation.suggested_qty

    def planning_catalog(self) -> ScreenedCatalog:
        with self.inventory():
            return self._planning_catalog()

    def _planning_catalog(self) -> ScreenedCatalog:
        catalog = self.catalog()
        current = {
            name: self.open_purchases(name) for name in {q.store_name for q in catalog.quotes}
        }
        for quote in catalog.quotes:
            if orders := current[quote.store_name].get(quote.sku_key):
                quote.open_purchase_qty = sum(order.qty for order in orders)
                quote.additional_limit = self._additional_limit(
                    quote.sku_key, orders, quote.store_name
                )
        return catalog

    def _check_coverage(self, document: Plan) -> None:
        """Validate all batches together before creating any approval or modifying the plan."""
        by_store: dict[str, dict[str, list[OpenPurchase]]] = {}
        quantities: Counter[tuple[str, str]] = Counter()
        for line in document.lines:
            scope = self._purchase_store(line.sku_key, line.store_name, line.store_explicit)
            quantities[scope, line.sku_key] += line.order_qty
        selected = document.selected_option
        for (scope, sku), qty in quantities.items():
            if scope not in by_store:
                by_store[scope] = self._open_purchases(store_name=scope)
            active = by_store[scope].get(sku)
            if not active:
                continue
            limit: int | None
            if selected:
                original = next(row for row in selected.lines if row.sku_key == sku)
                # A budget plan has its own horizon and demand assumptions. Only a
                # fresh, server-generated option may add to an outstanding order.
                covered, _ = purchase_coverage(active, original.deducted_shipments)
                if covered > original.open_purchase_qty:
                    raise OpenPurchaseConflictError
                limit = original.additional_limit
            else:
                limit = self._additional_limit(sku, active, scope)
            if limit is None or qty > limit:
                raise OpenPurchaseConflictError

    def remember(
        self, account: Account, preview: ProcurementV2Result, store_name: str | None = None
    ) -> str:
        """Issue an opaque, owner-scoped reference to a read-only planning result."""
        token = uuid4().hex
        self.store.save_preview(
            token, self._preview_owner(account, self.resolve_store(store_name)), preview
        )
        return token

    @staticmethod
    def _preview_owner(account: Account, store_name: str) -> str:
        return (
            account.account_id
            if store_name == "default"
            else stock_key(store_name, account.account_id)
        )

    def _selected(
        self, account: Account, body: CreatePlan, store_name: str
    ) -> tuple[list[Item], Money, ProcurementPlanOption, str, ExchangeRate | None]:
        require_feature(account, FeatureCode.SUPPLY_CHAIN_PLAN)
        if body.lines is not None or not body.preview_id or not body.option_id:
            raise ValueError("Choose exactly one server-side option")
        result = self.store.get_preview(body.preview_id, self._preview_owner(account, store_name))
        if result is None:
            raise PlanNotFoundError
        option = next((p for p in result.plans if p.plan_id == body.option_id), None)
        budget = result.goal.budget_limit
        if not option or not option.validation_passed or result.status != "planned" or not budget:
            raise ValueError("Invalid plan")
        catalog = {
            (q.sku_key, q.supplier_id): q
            for q in self.catalog().quotes
            if q.store_name == store_name
        }
        if "budget_currency" in body.model_fields_set and body.budget_currency != budget.currency:
            raise PlanConflictError("Budget currency changed")
        fx = (
            self.resolve_fx(option.lines[0].order_date)
            if self.resolve_fx and option.lines
            else None
        )
        items = []
        scaled = previous = 0
        scale = _scale(budget.currency, fx)
        for row in option.lines:
            if row.order_qty == 0:
                continue
            quote = catalog.get((row.sku_key, row.supplier_id))
            if not quote:
                raise PlanConflictError("Missing quote")
            scaled += _scaled_cost(quote.unit_price, budget.currency, fx) * row.order_qty
            rounded = (2 * scaled + scale) // (2 * scale)
            if (
                row.line_cost.currency != budget.currency
                or row.line_cost.cents != rounded - previous
            ):
                raise PlanConflictError("Quote changed")
            previous = rounded
            items.append(
                Item(
                    sku_key=row.sku_key,
                    supplier_id=row.supplier_id,
                    order_qty=row.order_qty,
                    unit_price=Price(
                        cents=quote.unit_price.cents, currency=quote.unit_price.currency
                    ),
                    order_date=row.order_date,
                    expected_arrival_date=row.expected_arrival_date,
                )
            )
        if (
            not items
            or Money(previous, budget.currency) != option.total_cost
            or scaled > budget.cents * scale
        ):
            raise ValueError("Empty or inconsistent plan")
        strategy = {
            "high_profit_priority": "高利润优先",
            "balanced_risk": "优先保障即将缺货的商品",
            "proposed": "按建议数量分配",
        }.get(option.name, "按选定方案分配")
        reason = (
            f"按 {result.goal.horizon_days} 天需求规划，预算 {budget.amount_decimal:,.2f} "
            f"{budget.currency}，{strategy}。"
            f"预计保障利润 {option.total_protected_profit.amount_decimal:,.2f} "
            f"{option.total_protected_profit.currency}，"
            f"延后采购 {len(option.deferred_skus)} 个 SKU。"
        )
        return items, budget, option, reason, fx

    @staticmethod
    def _total(
        items: list[Item], fx: ExchangeRate | None = None, budget_currency: str = "CNY"
    ) -> Money:
        currencies = {x.unit_price.currency for x in items}
        target = items[0].unit_price.currency if len(currencies) == 1 else budget_currency
        scale = _scale(target, fx)
        total = sum(
            _scaled_cost(Money(x.unit_price.cents, x.unit_price.currency), target, fx) * x.order_qty
            for x in items
        )
        return Money((2 * total + scale) // (2 * scale), target)

    def _validate(self, document: Plan, role: Role) -> None:
        quotes = {(q.store_name, q.sku_key, q.supplier_id): q for q in self.catalog().quotes}
        spent: dict[str, int] = {}
        batches = set()
        total = 0
        for row in document.lines:
            scope = self._purchase_store(row.sku_key, document.store_name, row.store_explicit)
            quote = quotes.get((scope, row.sku_key, row.supplier_id))
            if not quote:
                raise ValueError("Unknown or noncompliant supplier")
            if (
                (quote.valid_from is not None and row.order_date < quote.valid_from)
                or (quote.valid_to is not None and row.order_date > quote.valid_to)
                or row.unit_price.cents != quote.unit_price.cents
                or row.unit_price.currency != quote.unit_price.currency
                or row.store_name != document.store_name
                or row.budget_currency != document.budget_currency
                or row.expected_arrival_date - row.order_date
                != timedelta(days=quote.lead_time_days)
                or row.order_qty < quote.minimum_qty
                or row.order_qty % quote.carton
            ):
                raise ValueError("Quote, dates or quantity do not match the catalog")
            batch = row.sku_key, row.supplier_id, row.order_date
            if batch in batches:
                raise ValueError("Duplicate purchase batch")
            batches.add(batch)
            if document.budget:
                total += (
                    _scaled_cost(quote.unit_price, document.budget.currency, document.fx)
                    * row.order_qty
                )
            if quote.budget:
                spent[row.sku_key] = (
                    spent.get(row.sku_key, 0)
                    + _scaled_cost(quote.unit_price, quote.budget.currency, document.fx)
                    * row.order_qty
                )
            if quote.budget and spent[row.sku_key] > quote.budget.cents * _scale(
                quote.budget.currency, document.fx
            ):
                raise ValueError("SKU budget exceeded")
            row.purchase_review = self.service.preview_purchase(
                row.sku_key, quote, row.order_qty, quote.carton, role
            )
        if document.budget and total > document.budget.cents * _scale(
            document.budget.currency, document.fx
        ):
            raise ValueError("Plan budget exceeded")

    @staticmethod
    def _lines(
        items: list[Item], status: Status, store_name: str, budget_currency: Literal["CNY", "USD"]
    ) -> list[PlanLine]:
        return [
            PlanLine(
                store_explicit=True,
                **item.model_dump(),
                line_no=index,
                status=status,
                store_name=store_name,
                budget_currency=budget_currency,
            )
            for index, item in enumerate(items, 1)
        ]

    def create(self, account: Account, body: CreatePlan) -> Plan:
        with self._transaction():
            store_name = self.resolve_store(
                body.store_name if "store_name" in body.model_fields_set else None
            )
            saved = self.store.existing(account.account_id, body.idempotency_key, body.preview_id)
            if saved:
                if (
                    saved.document.store_name != store_name
                    or saved.request.model_copy(update={"idempotency_key": body.idempotency_key})
                    != body
                ):
                    raise PlanConflictError
                return saved.document
            budget_currency = body.budget_currency
            budget = None
            option = None
            if body.preview_id or body.option_id:
                if body.budget_cents is not None:
                    raise ValueError("Use the original option budget")
                items, budget, option, reason, fx = self._selected(account, body, store_name)
                budget_currency = "USD" if budget.currency == "USD" else "CNY"
            elif body.lines:
                items = body.lines
                needs_fx = len({item.unit_price.currency for item in items}) > 1 or any(
                    item.unit_price.currency != budget_currency
                    or item.unit_price.currency != self.service.policy_registry.active.currency
                    for item in items
                )
                fx = self.resolve_fx(items[0].order_date) if needs_fx and self.resolve_fx else None
                if body.budget_cents is not None:
                    budget = Money(body.budget_cents, budget_currency)
                reason = "人工制定，已核验供应商资质、采购报价、交期、商品起订量及箱规。"
            else:
                raise ValueError("No lines or option")
            now = datetime.now(UTC)
            status: Status = "submitted" if body.submit else "draft"
            document = Plan(
                plan_id=uuid4().hex,
                name=body.name,
                purpose=body.purpose,
                notes=body.notes,
                source="smart" if body.preview_id else "manual",
                option_id=body.option_id,
                status=status,
                created_by=account.username,
                created_at=now,
                updated_at=now,
                total_cost=self._total(items, fx, budget_currency),
                fx=fx,
                store_name=store_name,
                budget_currency=budget_currency,
                budget=budget,
                reason=reason,
                selected_option=option,
                deferred_skus=option.deferred_skus if option else (),
                lines=self._lines(items, status, store_name, budget_currency),
            )
            self._validate(document, derive_supply_chain_role(account))
            document.record(account.username, "创建", reason)
            if body.submit:
                self._check_coverage(document)
                document.record(account.username, "提交")
            self.store.save(SavedPlan(document=document, owner=account.account_id, request=body))
            return document

    def list_plans(self) -> list[Plan]:
        with self.store.transaction():
            return [record.document for record in self.store.all()]

    def withdraw(self, account: Account, plan_id: str, body: Withdrawal) -> Plan:
        """Recall only unexecuted submissions, serialized against PO creation."""
        with self._transaction():
            record = self.store.read(plan_id)
            plan = record.document
            if (
                plan.version != body.version
                or plan.status != "submitted"
                or record.executions
                or record.executed_version is not None
            ):
                raise PlanConflictError
            plan.status = "withdrawn"
            for line in plan.lines:
                line.status = "withdrawn"
            plan.version += 1
            plan.record(account.username, "撤回", body.reason.strip())
            self.store.save(record)
            return plan

    def update(self, account: Account, plan_id: str, body: Version | EditPlan) -> Plan:
        with self._transaction():
            record = self.store.read(plan_id)
            plan = record.document
            if plan.status not in ("draft", "withdrawn") or body.version != plan.version:
                raise PlanConflictError
            withdrawn = plan.status == "withdrawn"
            if isinstance(body, EditPlan):
                if (
                    "store_name" in body.model_fields_set and body.store_name != plan.store_name
                ) or (
                    "budget_currency" in body.model_fields_set
                    and body.budget_currency != plan.budget_currency
                ):
                    raise PlanConflictError("Plan scope changed")
                plan.name, plan.notes = body.name, body.notes
                if "purpose" in body.model_fields_set:
                    plan.purpose = body.purpose
                if "budget_cents" in body.model_fields_set:
                    if plan.source == "smart":
                        raise ValueError("Use the original option budget")
                    plan.budget = (
                        Money(body.budget_cents, plan.budget_currency)
                        if body.budget_cents
                        else None
                    )
                if body.lines and body.lines != [
                    Item.model_validate(row.model_dump(include=set(Item.model_fields)))
                    for row in plan.lines
                ]:
                    if plan.source == "smart":
                        original = [(r.sku_key, r.supplier_id) for r in plan.lines]
                        if [(r.sku_key, r.supplier_id) for r in body.lines] != original:
                            raise ValueError("Use original smart-plan batches and suppliers")
                        plan.reason = "智能方案经人工调整，已按原预算和供应商报价重新核验。"
                    plan.lines = self._lines(
                        body.lines, "draft", plan.store_name, plan.budget_currency
                    )
                    plan.total_cost = self._total(body.lines, plan.fx, plan.budget_currency)
                for line in plan.lines:
                    line.status = plan.status
                plan.record(account.username, "编辑", f"由版本 {plan.version} 更新")
            self._validate(plan, derive_supply_chain_role(account))
            if isinstance(body, Version) or body.submit:
                self._check_coverage(plan)
                plan.status = "submitted"
                for line in plan.lines:
                    line.status = "submitted"
                plan.record(account.username, "重新发起" if withdrawn else "提交")
            plan.version += 1
            self.store.save(record)
            return plan

    def _snapshot(self, run: WorkflowCheckpoint, store_name: str, explicit: bool) -> Execution:
        if not run.approval_id or not run.approval_policy:
            raise PlanConflictError
        order = self.service.po_repo.get(run.po_id) if run.po_id else None
        draft = self.service.draft_repo.get_by_idempotency_key(run.idempotency_key)
        if (run.po_id and not order) or (not order and not draft):
            raise PlanConflictError
        plane = self.service.control_plane

        def record(ticket: str, ref: str) -> ActionLedgerRecord:
            rows = [r for r in plane.ledger.query(object_ref=ref) if r.approval_id == ticket]
            if len(rows) != 1:
                raise PlanConflictError
            return rows[0]

        policy = draft.control_plane_decision if draft else None
        prior = policy.approval_id if order and policy else None
        approval = plane.get_approval(run.approval_id)
        closed = plane.get_approval(prior) if prior else None
        draft_ticket = closed if order else approval
        return Execution(
            store_explicit=explicit,
            store_name=store_name,
            run=run,
            order=order,
            draft=draft,
            approval=approval,
            draft_intent_id=draft_ticket.intent_id if draft_ticket else None,
            ledger=record(run.approval_id, order.po_id if order else run.sku_key),
            draft_approval=closed,
            draft_ledger=record(prior, run.sku_key) if prior else None,
        )

    def _local_store(self, key: str) -> tuple[str, bool]:
        name = self.service.standalone_store(key)
        return name or "default", name is not None

    def _standalone_store(self, key: str) -> tuple[str | None, bool]:
        for entry in self.store.standalone_executions():
            if entry.run.idempotency_key == key:
                return entry.store_name, entry.store_explicit
        name = self.service.standalone_store(key)
        return name, name is not None

    def _save_standalone(
        self, run: WorkflowCheckpoint | None, scope: str, explicit: bool = True
    ) -> None:
        if run and run.approval_id and self._restore_receipt:
            if self.service.erp_port is not self._erp:
                raise PermissionDenied("ERP changed since plan initialization")
            self.store.save_standalone_execution(self._snapshot(run, scope, explicit))

    def _capture(self, record: SavedPlan, line: PlanLine) -> None:
        assert line.run_id
        run = self.service.get_checkpoint(line.run_id)
        if not run or not run.approval_policy:
            raise PlanConflictError
        execution = self._snapshot(run, line.store_name, line.store_explicit)
        record.executions[line.line_no] = execution
        approval, policy = execution.approval, run.approval_policy
        line.approval_id, line.po_id, line.erp_po_no = run.approval_id, run.po_id, run.erp_po_no
        line.required_approvers, line.approved_by = (
            approval.required_approvers,
            approval.approved_by,
        )
        line.policy_version, line.risk_level = policy.policy_version, policy.risk_level.value
        line.detail = approval.reason or run.detail
        if approval.state is ApprovalState.REJECTED:
            line.status = "rejected"
        elif run.status is CheckpointStatus.FAILED:
            line.status = "failed"
        elif run.arrival_tracking:
            line.status = "arrived" if run.arrival_tracking.status == "arrived" else "scheduled"
        elif approval.state is ApprovalState.APPROVED:
            line.status = "approved"
        else:
            line.status = "pending_approval"
        states = {row.status for row in record.document.lines}
        record.document.status = next(iter(states)) if len(states) == 1 else "partial"

    @staticmethod
    def _execution_key(record: SavedPlan, line: PlanLine) -> str:
        key = f"plan-{record.execution_key}-{line.line_no}"
        return key if line.attempt_no == 1 else f"{key}-a{line.attempt_no}"

    def _submit_line(self, record: SavedPlan, line: PlanLine, role: Role) -> None:
        plan = record.document
        key = self._execution_key(record, line)
        if line.attempt_no > 1:
            checkpoints = self.service.checkpoint_repo
            if (
                checkpoints is None
                or checkpoints.get_by_idempotency_key(key) is not None
                or self.service.po_repo.get_by_idempotency_key(key) is not None
                or self.service.draft_repo.get_by_idempotency_key(key) is not None
            ):
                raise PlanConflictError("idempotency_conflict")
        assert line.purchase_review
        checkpoint = self.service.submit_plan_line(
            key=key,
            actor_role=role,
            sku_key=line.sku_key,
            supplier_id=line.supplier_id,
            qty=line.order_qty,
            unit_price=Money(line.unit_price.cents, line.unit_price.currency),
            order_date=line.order_date,
            eta=line.expected_arrival_date,
            rationale=f"采购计划 {plan.name} · 第 {line.line_no} 批。{plan.reason}",
            purchase_review=line.purchase_review,
        )
        line.run_id = checkpoint.run_id
        self._capture(record, line)

    def execute(self, account: Account, plan_id: str, body: Version) -> Plan:
        role = derive_supply_chain_role(account)
        with self._transaction(), self.service.purchase_policy_lock:
            if not self._restore_receipt or self.service.erp_port is not self._erp:
                raise PermissionDenied("Sample plans cannot be submitted to a real ERP")
            record = self.store.read(plan_id)
            plan = record.document
            if record.executions:
                if body.version not in (record.executed_version, plan.version):
                    raise PlanConflictError
                return plan
            if plan.status != "submitted" or plan.version != body.version:
                raise PlanConflictError
            self._validate(plan, role)
            if any(
                line.unit_price.currency != self.service.policy_registry.active.currency
                for line in plan.lines
            ):
                raise PlanConflictError("PO currency outside active policy")
            if self.service.control_plane.autonomy_level is AutonomyLevel.ASSISTED:
                raise PermissionDenied("Execution disabled")
            self._check_coverage(plan)
            for line in plan.lines:
                self._submit_line(record, line, role)
            record.executed_version = body.version
            plan.version += 1
            plan.record(account.username, "执行", f"已生成 {len(plan.lines)} 张采购单，等待审批。")
            self.store.save(record)
            return plan

    def _validate_retry(self, plan: Plan, line: PlanLine, role: Role) -> None:
        supplier = self.supplier_directory().get(line.supplier_id)
        if not supplier or supplier.effective_status != "ok":
            raise PlanConflictError
        quote = self._require_supplier(
            line.sku_key, line.supplier_id, line.store_name, line.store_explicit
        )
        today = date.today()
        if (
            (quote.valid_from and today < quote.valid_from)
            or (quote.valid_to and today > quote.valid_to)
            or line.unit_price.currency != self.service.policy_registry.active.currency
        ):
            raise PlanConflictError
        fx = plan.fx
        if fx is not None and (not self.resolve_fx or self.resolve_fx(today) != fx):
            raise PlanConflictError("Exchange rate changed")
        # Revalidate only this quote. Other committed batches still consume budget.
        self._validate(plan.model_copy(update={"lines": [line]}), role)
        for budget, sku in ((plan.budget, None), (quote.budget, line.sku_key)):
            if budget is None:
                continue
            spent = sum(
                _scaled_cost(
                    Money(row.unit_price.cents, row.unit_price.currency), budget.currency, fx
                )
                * row.order_qty
                for row in plan.lines
                if (sku is None or row.sku_key == sku)
                and (row is line or row.status not in {"failed", "rejected"})
            )
            if spent > budget.cents * _scale(budget.currency, fx):
                raise PlanConflictError("Budget exceeded")
        # open_lines excludes failed attempts and includes other active plan batches.
        orders = self._open_purchases(store_name=quote.store_name).get(line.sku_key, [])
        limit = self._additional_limit(line.sku_key, orders, quote.store_name)
        if limit is None or line.order_qty > limit:
            raise OpenPurchaseConflictError

    def retry_line(self, actor: Account, plan_id: str, line_no: int, request: RetryLine) -> Plan:
        role = derive_supply_chain_role(actor)
        RBACGuard.require_supply_chain_run(role)
        with self._transaction(), self.service.purchase_policy_lock:
            record = self.store.read(plan_id)
            plan = record.document
            # The key is scoped to the plan, and line_no is checked separately.
            # Version is a precondition, so a replay may carry the original version.
            fingerprint = hashlib.sha256(request.reason.encode()).hexdigest()
            previous = record.retry_requests.get(request.idempotency_key)
            if previous is not None:
                if previous["line_no"] != line_no or previous["fingerprint"] != fingerprint:
                    raise PlanConflictError("idempotency_conflict")
                return plan
            if request.version != plan.version:
                raise PlanConflictError
            line = next((row for row in plan.lines if row.line_no == line_no), None)
            if line is None:
                raise PlanNotFoundError
            state = record.executions.get(line_no)
            if (
                line.status != "failed"
                or line.erp_po_no is not None
                or state is None
                or state.order is None
                or state.store_name != line.store_name
                or state.run.idempotency_key != self._execution_key(record, line)
                or not state.order.matches(
                    line.sku_key,
                    line.supplier_id,
                    line.order_qty,
                    Money(line.unit_price.cents, line.unit_price.currency),
                )
                or state.run.run_id != line.run_id
                or state.run.po_id != line.po_id
                or state.run.approval_id != line.approval_id
                or state.run.status is not CheckpointStatus.FAILED
                or state.run.stop_reason is not None
                or state.run.as_of != line.order_date
                or state.run.supplier_lead_time_days
                != (line.expected_arrival_date - line.order_date).days
                or state.run.erp_po_no is not None
                or state.run.arrival_tracking is not None
                or state.approval.state is not ApprovalState.APPROVED
                or state.approval.execution_locked
                or state.order.status is not PurchaseOrderStatus.FAILED
                or not state.order.erp_submission_attempted
            ):
                raise PlanConflictError
            receipt = state.order.erp_receipt
            if (
                not receipt
                or receipt.status is not ERPReceiptStatus.REJECTED
                or receipt.po_number is not None
                or receipt.idempotency_key != state.run.idempotency_key
                or receipt.message == "idempotency_conflict"
            ):
                raise PlanConflictError
            if (
                not self._restore_receipt
                or self.service.erp_port is not self._erp
                or self.service.control_plane.autonomy_level is AutonomyLevel.ASSISTED
            ):
                raise PermissionDenied("Execution disabled")
            try:
                self._validate_retry(plan, line, role)
            except ValueError as exc:
                raise PlanConflictError from exc
            record.attempt_history.append(
                {
                    "line_no": line_no,
                    "attempt_no": line.attempt_no,
                    "execution": state.model_dump(mode="json"),
                }
            )
            line.attempt_no += 1
            self._submit_line(record, line, role)
            replacement = record.executions[line_no]
            if (
                replacement.approval.state is not ApprovalState.PENDING
                or replacement.run.status is not CheckpointStatus.PENDING_APPROVAL
                or replacement.order is None
                or replacement.order.status is not PurchaseOrderStatus.PENDING_APPROVAL
                or replacement.order.erp_submission_attempted
                or replacement.run.po_id == state.run.po_id
                or replacement.run.approval_id == state.run.approval_id
            ):
                raise PlanConflictError
            record.retry_requests[request.idempotency_key] = {
                "line_no": line_no,
                "attempt_no": line.attempt_no,
                "fingerprint": fingerprint,
            }
            plan.version += 1
            plan.record(
                actor.username,
                "重提",
                f"第 {line_no} 批，第 {line.attempt_no} 次。{request.reason}",
            )
            self.store.save(record)
            return plan

    def _check_pricing(self, scope: str, sku: str) -> None:
        if (scope, sku) in self.unpriced:
            raise PlanConflictError("Missing supplier exchange rate")

    def _require_supplier(
        self, sku_key: str, supplier_id: str, store_name: str, explicit: bool = True
    ) -> Quote:
        scope = self._purchase_store(sku_key, store_name, explicit)
        for quote in self.catalog().quotes:
            if (
                quote.store_name == scope
                and quote.sku_key == sku_key
                and quote.supplier_id == supplier_id
            ):
                return quote
        raise PlanConflictError("Supplier no longer eligible")

    def _validate_standalone_terms(
        self,
        *,
        sku_key: str,
        store_name: str,
        supplier_id: str | None,
        qty: int,
        unit_price: Money | None,
        draft_total: Money | None = None,
        po_total: Money | None = None,
        exclude_po_id: str | None,
        exact_qty: bool,
    ) -> None:
        if not supplier_id:
            raise PlanConflictError("Missing supplier")
        quote = self._require_supplier(sku_key, supplier_id, store_name)
        today = date.today()
        if (
            (quote.valid_from and quote.valid_from > today)
            or (quote.valid_to and quote.valid_to < today)
            or (
                unit_price is not None
                and (
                    quote.unit_price.currency != unit_price.currency
                    or quote.unit_price != unit_price
                )
            )
        ):
            raise PlanConflictError("Purchase terms no longer valid")
        source = self._stock_source(quote.store_name, sku_key)
        if not source:
            raise PlanConflictError("Missing replenishment source")
        service, _ = source
        rule = service.rule_repo.get_rule(sku_key)
        if rule is None:
            raise PlanConflictError("Replenishment no longer eligible")
        quoted_total = Money(quote.unit_price.cents * qty, quote.unit_price.currency)
        cargo_total = Money(rule.unit_cost.cents * qty, rule.unit_cost.currency)
        for amount in (quoted_total, cargo_total, draft_total, po_total):
            if amount is None:
                continue
            for budget in (rule.budget, quote.budget):
                if budget is not None and (
                    amount.currency != budget.currency or amount.cents > budget.cents
                ):
                    raise PlanConflictError("Replenishment budget exceeded")
        if po_total is not None and po_total != quoted_total:
            raise PlanConflictError("Purchase terms no longer valid")
        others = self._open_purchases(store_name=quote.store_name).get(sku_key, ())
        if exclude_po_id is not None:
            others = [order for order in others if order.po_id != exclude_po_id]
        current_qty = self._additional_limit(sku_key, others, quote.store_name)
        if current_qty is None or not 0 < qty <= current_qty or (exact_qty and qty != current_qty):
            raise PlanConflictError("Replenishment quantity changed")

    @contextmanager
    def tracking(
        self,
        account: Account | None,
        *,
        run_id: str | None = None,
        approval_id: str | None = None,
        action: str,
        detail: str = "",
        approving: bool = False,
    ) -> Iterator[None]:
        """Bind plan actions to their document and recheck standalone draft conversions."""
        with self._transaction():
            record = self.store.linked(run_id, approval_id)
            if record:
                if not account:
                    raise PermissionDenied("Business session required")
                if run_id and self.service.erp_port is not self._erp:
                    raise PermissionDenied("ERP changed since plan initialization")
                plan = record.document
                line = next(
                    (
                        row
                        for row in plan.lines
                        if (run_id and row.run_id == run_id)
                        or (approval_id and row.approval_id == approval_id)
                    ),
                    None,
                )
                if line is None:
                    # Archived run and approval IDs remain linked for audit only.
                    raise PlanConflictError
                previous = record.executions[line.line_no]
                # A refreshed import can revoke the supplier between approval and dispatch.
                # Already placed orders remain traceable even if their supplier is removed.
                if approval_id and approving and self.unpriced:
                    self._check_pricing(
                        self._purchase_store(line.sku_key, line.store_name, line.store_explicit),
                        line.sku_key,
                    )
                if run_id and not line.erp_po_no:
                    self._require_supplier(
                        line.sku_key, line.supplier_id, line.store_name, line.store_explicit
                    )
                # Do not let an older process overwrite a rejection or decision
                # already recorded by a different instance.
                if (
                    self.service.get_checkpoint(previous.run.run_id) != previous.run
                    or self.service.control_plane.get_approval(previous.approval.approval_id)
                    != previous.approval
                ):
                    raise PlanConflictError
                yield
                self._capture(record, line)
                if previous != record.executions[line.line_no]:
                    plan.version += 1
                    if run_id and line.erp_po_no and not previous.run.erp_po_no:
                        action, detail = "执行采购单", f"模拟 ERP 单号 {line.erp_po_no}"
                    elif run_id and line.status in {"rejected", "failed"}:
                        action, detail = "更新订单状态", line.detail
                    plan.record(account.username, action, f"第 {line.line_no} 批 {detail}".strip())
                    self.store.save(record)
                return
            run = self.service.get_checkpoint(run_id) if run_id else None
            stored, explicit = None, False
            scope = "default"
            if run:
                stored, explicit = self._standalone_store(run.idempotency_key)
                scope = stored or "default"
                if not run.erp_po_no:
                    scope = self._purchase_store(run.sku_key, scope, explicit)
                    self._check_pricing(scope, run.sku_key)
                    if self.stores and scope not in self.stores:
                        raise PlanConflictError("Standalone purchase store changed")
            if run and run.po_id:
                po = self.service.po_repo.get(run.po_id)
                if po is None:
                    raise PlanConflictError("Missing purchase order")
                if po.status is not PurchaseOrderStatus.CONFIRMED:
                    from_draft = (
                        run.draft_amount is not None
                        or self.service.draft_repo.get_by_idempotency_key(run.idempotency_key)
                        is not None
                    )
                    self._validate_standalone_terms(
                        store_name=scope,
                        sku_key=po.sku_key,
                        supplier_id=po.supplier_id,
                        qty=po.qty,
                        unit_price=po.unit_price,
                        po_total=po.total,
                        exclude_po_id=po.po_id,
                        exact_qty=from_draft,
                    )
            if (
                run
                and not run.po_id
                and run.approval_id
                and run.suggested_qty
                and run.status is CheckpointStatus.PENDING_APPROVAL
            ):
                state = self.service.control_plane.get_approval(run.approval_id).state
                if state is ApprovalState.PENDING:
                    raise PermissionDenied("Draft approval incomplete")
                if state in (ApprovalState.APPROVED, ApprovalState.EXECUTED):
                    active = self._open_purchases(store_name=scope).get(run.sku_key)
                    if active:
                        limit = self._additional_limit(run.sku_key, active, scope)
                        if limit is None or run.suggested_qty > limit:
                            raise OpenPurchaseConflictError
                    self._validate_standalone_terms(
                        store_name=scope,
                        sku_key=run.sku_key,
                        supplier_id=run.selected_supplier_id,
                        qty=run.suggested_qty,
                        unit_price=run.supplier_unit_price,
                        draft_total=run.draft_amount,
                        exclude_po_id=None,
                        exact_qty=True,
                    )
            if approval_id:
                run = next(
                    (r for r in self.service.list_checkpoints() if r.approval_id == approval_id),
                    None,
                )
                if run:
                    stored, explicit = self._standalone_store(run.idempotency_key)
                    if approving and self.unpriced:
                        self._check_pricing(
                            self._purchase_store(run.sku_key, stored or "default", explicit),
                            run.sku_key,
                        )
                elif approving and self.unpriced:
                    for entry in self.store.standalone_executions():
                        if entry.approval.approval_id == approval_id:
                            sku = entry.run.sku_key
                            self._check_pricing(
                                self._purchase_store(sku, entry.store_name, entry.store_explicit),
                                sku,
                            )
            yield
            if run:
                self._save_standalone(
                    self.service.get_checkpoint(run.run_id), stored or "default", explicit
                )
            elif approval_id:
                for entry in self.store.standalone_executions():
                    if entry.draft_only and entry.approval.approval_id == approval_id:
                        entry.approval = self.service.control_plane.get_approval(approval_id)
                        self.store.save_standalone_execution(entry)
                        break
