"""Load offline supply-chain fixtures and build an isolated service for each run."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Never

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from jun_commerce.application import SupplyChainService
from jun_commerce.domain.shared import (
    ApprovalState,
    AutonomyLevel,
    ControlPlane,
    Money,
    PolicyOutcome,
    PolicyRegistry,
    PolicyVersion,
    Role,
    StopReason,
)
from jun_commerce.domain.shared.control_plane import ActionType, RiskLevel
from jun_commerce.domain.supply_chain import (
    ERPReceiptStatus,
    PurchaseOrderStatus,
    SupplierCandidate,
)
from jun_commerce.domain.supply_chain.models import (
    ApprovalRoute,
    InTransitShipment,
    InventorySnapshot,
    ReplenishmentCalculation,
    ReplenishmentDraft,
    ReplenishmentRule,
    ReplenishmentStatus,
    SalesWindow,
    WarehouseStockBalance,
)
from jun_commerce.infrastructure.erp import ERPStubAdapter

from .supply_chain_memory import (
    InMemoryDraftRepository,
    InMemoryInTransitRepository,
    InMemoryInventoryRepository,
    InMemoryPurchaseOrderRepository,
    InMemoryRuleRepository,
    InMemorySalesRepository,
)

DEFAULT_DIR = Path(__file__).resolve().parents[4] / "data/golden/supply_chain"


@dataclass(frozen=True)
class GoldenInputs:
    sku_key: str
    as_of: date
    idempotency_key: str
    sales_windows: tuple[SalesWindow, ...]
    inventory: InventorySnapshot
    shipments: tuple[InTransitShipment, ...]
    rule: ReplenishmentRule


@dataclass(frozen=True)
class GoldenMainScenario:
    id: str
    inputs: GoldenInputs
    calculation: ReplenishmentCalculation
    inventory: InventorySnapshot
    deducted_shipment_ids: tuple[str, ...]
    domain_approval_route: ApprovalRoute
    semi_auto_outcome: PolicyOutcome
    autonomous_outcome: PolicyOutcome


@dataclass(frozen=True)
class GoldenStopCase:
    id: str
    inputs: GoldenInputs
    status: ReplenishmentStatus
    stop_reason: StopReason
    existing_draft: ReplenishmentDraft | None
    suggested_qty: int | None
    cargo_value: Money | None


@dataclass(frozen=True)
class GoldenPOERPCase:
    id: str
    valid_suppliers: tuple[str, ...]
    year: int
    prefix: str
    sku_key: str
    supplier_id: str
    qty: int
    unit_price: Money
    idempotency_key: str
    approvers: tuple[Role, ...]
    reject: bool
    total: Money
    po_status: PurchaseOrderStatus
    approval_state: ApprovalState
    erp_status: ERPReceiptStatus | None
    po_number: str | None
    next_po_number: str | None


def _reject_number(token: str) -> Never:
    raise ValueError(f"Expected integer or quoted decimal, got {token}")


def _read(path: Path, filename: str) -> Any:
    source = path / filename if path.is_dir() else path
    return json.loads(
        source.read_text(encoding="utf-8"),
        parse_float=_reject_number,
        parse_constant=_reject_number,
    )


def _text(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TypeError("Expected non-empty string")
    return value


def _integer(value: object) -> int:
    if type(value) is not int:
        raise TypeError("Expected integer")
    return value


def _po_quantity(value: object) -> int:
    qty = _integer(value)
    if qty <= 0:
        raise ValueError("PO quantity must be positive")
    return qty


def _money(value: object, currency: str) -> Money:
    if not isinstance(value, str):
        raise TypeError("Money must be a quoted decimal")
    return Money.from_str(value, currency)


def _inputs(row: dict[str, Any]) -> GoldenInputs:
    stock = row["inventory"]
    if "local" in stock:
        inventory = InventorySnapshot.from_scope_balances(
            WarehouseStockBalance("local", **stock["local"]),
            WarehouseStockBalance("fba", **stock["fba"]),
        )
    else:
        inventory = InventorySnapshot(**stock)
    r = row["rule"]
    currency = _text(r["currency"])
    return GoldenInputs(
        _text(row["sku_key"]),
        date.fromisoformat(row["as_of"]),
        _text(row["idempotency_key"]),
        tuple(SalesWindow(**w) for w in row["sales_windows"]),
        inventory,
        tuple(
            InTransitShipment(
                _text(s["shipment_id"]),
                s["qty"],
                date.fromisoformat(s["eta_available"]),
                s["confirmed"],
            )
            for s in row["shipments"]
        ),
        ReplenishmentRule(
            r["lead_time_days"],
            r["safety_days"],
            r["moq"],
            r["carton"],
            _money(r["unit_cost"], currency),
            _money(r["budget"], currency),
        ),
    )


def load_main_scenarios(path: Path = DEFAULT_DIR) -> tuple[GoldenMainScenario, ...]:
    scenarios = []
    for row in _read(path, "main_scenario.json"):
        data = _inputs(row)
        e = row["expected"]
        calculation = ReplenishmentCalculation(
            Decimal(_text(e["daily_avg"])),
            date.fromisoformat(e["target_arrival_date"]),
            Decimal(_text(e["target_qty"])),
            _integer(e["effective_in_transit"]),
            Decimal(_text(e["net_gap"])),
            _integer(e["suggested_qty"]),
            _money(e["cargo_value"], data.rule.unit_cost.currency),
        )
        scenarios.append(
            GoldenMainScenario(
                _text(row["id"]),
                data,
                calculation,
                InventorySnapshot(**e["inventory"]),
                tuple(_text(s) for s in e["deducted_shipment_ids"]),
                ApprovalRoute(e["domain_approval_route"]),
                PolicyOutcome(e["semi_auto_outcome"]),
                PolicyOutcome(e["autonomous_outcome"]),
            )
        )
    return tuple(scenarios)


def load_stop_cases(path: Path = DEFAULT_DIR) -> tuple[GoldenStopCase, ...]:
    cases = []
    for row in _read(path, "stop_cases.json"):
        data = _inputs(row)
        currency = data.rule.unit_cost.currency
        e = row["expected"]
        draft = None
        if "existing_draft" in row:
            d = row["existing_draft"]
            draft = ReplenishmentDraft(
                data.idempotency_key,
                data.sku_key,
                data.as_of,
                d["suggested_qty"],
                _money(d["cargo_value"], currency),
                ApprovalRoute(d["approval_route"]),
            )
        cases.append(
            GoldenStopCase(
                _text(row["id"]),
                data,
                ReplenishmentStatus(e["status"]),
                StopReason(e["stop_reason"]),
                draft,
                _integer(e["suggested_qty"]) if "suggested_qty" in e else None,
                _money(e["cargo_value"], currency) if "cargo_value" in e else None,
            )
        )
    return tuple(cases)


def load_po_erp_cases(path: Path = DEFAULT_DIR) -> tuple[GoldenPOERPCase, ...]:
    root = _read(path, "po_erp_cases.json")
    suppliers = tuple(_text(s) for s in root["valid_suppliers"])
    cases = []
    for row in root["cases"]:
        qty = _po_quantity(row["qty"])
        second_order = row.get("second_order")
        if second_order is not None and "qty" in second_order:
            _po_quantity(second_order["qty"])
        e = row["expected"]
        currency = _text(row["currency"])
        if not isinstance(row["reject"], bool):
            raise TypeError("Expected boolean rejection flag")
        cases.append(
            GoldenPOERPCase(
                _text(row["id"]),
                suppliers,
                _integer(root["year"]),
                _text(root["prefix"]),
                _text(row["sku_key"]),
                _text(row["supplier_id"]),
                qty,
                _money(row["unit_price"], currency),
                _text(row["idempotency_key"]),
                tuple(Role(role) for role in row["approvers"]),
                row["reject"],
                _money(e["total"], currency),
                PurchaseOrderStatus(e["po_status"]),
                ApprovalState(e["approval_state"]),
                ERPReceiptStatus(e["erp_status"]) if e["erp_status"] is not None else None,
                _text(e["po_number"]) if e["po_number"] is not None else None,
                _text(e["next_po_number"]) if "next_po_number" in e else None,
            )
        )
    return tuple(cases)


def build_service_from_golden(
    case: GoldenMainScenario | GoldenStopCase | GoldenPOERPCase,
    mode: AutonomyLevel = AutonomyLevel.SEMI_AUTO,
) -> SupplyChainService:
    registry = PolicyRegistry()
    registry.register(PolicyVersion("golden-v1", autonomy_level=mode))
    drafts = InMemoryDraftRepository()
    if isinstance(case, GoldenPOERPCase):
        erp = ERPStubAdapter(case.valid_suppliers, case.year, case.prefix)
        sales = InMemorySalesRepository({})
        inventory = InMemoryInventoryRepository({})
        transit = InMemoryInTransitRepository({})
        rules = InMemoryRuleRepository({})
    else:
        data = case.inputs
        key = (data.sku_key, data.as_of)
        sales = InMemorySalesRepository({key: data.sales_windows})
        inventory = InMemoryInventoryRepository({key: data.inventory})
        transit = InMemoryInTransitRepository({key: data.shipments})
        rules = InMemoryRuleRepository({data.sku_key: data.rule})
        erp = ERPStubAdapter(())
        if isinstance(case, GoldenStopCase) and case.existing_draft is not None:
            drafts.save(case.existing_draft)
    return SupplyChainService(
        sales,
        inventory,
        transit,
        rules,
        drafts,
        InMemoryPurchaseOrderRepository(),
        erp,
        ControlPlane(registry),
        registry,
    )


@dataclass(frozen=True)
class GoldenSupplierCase:
    id: str
    sku_key: str
    candidates: tuple[SupplierCandidate, ...]
    selected_supplier_id: str | None
    excluded_supplier_ids: tuple[str, ...]
    stop_reason: StopReason | None


def load_supplier_cases(path: Path = DEFAULT_DIR) -> tuple[GoldenSupplierCase, ...]:
    cases = []
    for row in _read(path, "supplier_cases.json"):
        expected = row["expected"]
        selected = expected["selected_supplier_id"]
        reason = expected["stop_reason"]
        candidates = tuple(
            SupplierCandidate(
                _text(c["supplier_id"]),
                _text(c["name"]),
                _money(c["unit_price"], _text(c["currency"])),
                _integer(c["lead_time_days"]),
                _integer(c["moq"]),
                c["compliance"],
                c.get("quality_note", ""),
            )
            for c in row["candidates"]
        )
        cases.append(
            GoldenSupplierCase(
                _text(row["id"]),
                _text(row["sku_key"]),
                candidates,
                _text(selected) if selected is not None else None,
                tuple(_text(s) for s in expected["excluded_supplier_ids"]),
                StopReason(reason) if reason is not None else None,
            )
        )
    return tuple(cases)


class InMemorySupplierCatalogRepository:
    def __init__(self, catalog: Mapping[str, Sequence[SupplierCandidate]]) -> None:
        self._catalog = {sku: tuple(candidates) for sku, candidates in catalog.items()}

    def list_candidates(self, sku_key: str) -> tuple[SupplierCandidate, ...]:
        return self._catalog.get(sku_key, ())


class _P2Model(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, str_min_length=1, str_strip_whitespace=True
    )


class _ReplayPolicy(_P2Model):
    version: str
    low_threshold: str = Field(pattern=r"^[0-9]+(\.[0-9]+)?$")
    high_threshold: str = Field(pattern=r"^[0-9]+(\.[0-9]+)?$")
    risk_level: RiskLevel
    outcome: PolicyOutcome

    def policy(self, currency: str) -> PolicyVersion:
        return PolicyVersion(
            self.version,
            Decimal(self.low_threshold),
            Decimal(self.high_threshold),
            currency=currency,
        )


class _ReplayCase(_P2Model):
    amount: str = Field(pattern=r"^[0-9]+(\.[0-9]{1,2})?$")
    currency: str
    object_ref: str
    action_type: ActionType
    reversibility: bool
    autonomy_level: AutonomyLevel
    policies: tuple[_ReplayPolicy, _ReplayPolicy]


class _AuditRecord(_P2Model):
    record_id: str
    action_type: ActionType
    object_ref: str
    risk_level: RiskLevel
    outcome: PolicyOutcome
    policy_version: str
    created_at: datetime | None = None


class _AuditFilters(_P2Model):
    action_type: ActionType | None = None
    object_ref: str | None = None
    risk_level: RiskLevel | None = None
    outcome: PolicyOutcome | None = None
    policy_version: str | None = None
    start_at: datetime | None = None
    end_at: datetime | None = None


class _AuditQuery(_P2Model):
    filters: _AuditFilters
    ids: tuple[str, ...]
    by_outcome: dict[str, PositiveInt]
    by_risk_level: dict[str, PositiveInt]
    by_policy_version: dict[str, PositiveInt]


class _AuditCase(_P2Model):
    records: tuple[_AuditRecord, ...] = Field(min_length=2)
    queries: tuple[_AuditQuery, ...] = Field(min_length=2)


class _AutonomyCase(_P2Model):
    level: AutonomyLevel
    payment: PolicyOutcome
    irreversible_po: PolicyOutcome


class _ExplanationCase(_P2Model):
    case_id: str
    facts: tuple[str, ...] = Field(min_length=1)


class SupplyChainP2Cases(_P2Model):
    acc_018_policy_replay: _ReplayCase
    acc_019_audit_dashboard: _AuditCase
    autonomy_matrix_cases: tuple[_AutonomyCase, _AutonomyCase, _AutonomyCase]
    explanation_cases: tuple[_ExplanationCase, ...] = Field(min_length=2)


def load_supply_chain_p2_cases(path: Path = DEFAULT_DIR) -> SupplyChainP2Cases:
    source = path / "p2_cases.json" if path.is_dir() else path
    cases = SupplyChainP2Cases.model_validate_json(source.read_bytes())
    replay = cases.acc_018_policy_replay
    _money(replay.amount, replay.currency)
    if len({row.policy(replay.currency).version for row in replay.policies}) != 2:
        raise ValueError("Expected two distinct policy versions")
    if {case.level for case in cases.autonomy_matrix_cases} != set(AutonomyLevel):
        raise ValueError("Incomplete autonomy matrix")
    return cases
