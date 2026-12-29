from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum

from jun_commerce.domain.shared.money import Money
from jun_commerce.domain.supply_chain.models import InTransitShipment


class PriorityMode(str, Enum):  # noqa: UP042 - retain Enum string representation
    HIGH_PROFIT = "high_profit"
    LOW_STOCKOUT_RISK = "low_stockout_risk"
    BALANCED = "balanced"


class ProfitMetric(str, Enum):  # noqa: UP042 - retain Enum string representation
    UNIT_CONTRIBUTION_MARGIN = "unit_contribution_margin"
    GROSS_MARGIN_RATE = "gross_margin_rate"


@dataclass(frozen=True)
class ProcurementGoal:
    horizon_days: int | None
    budget_limit: Money | None
    budget_currency: str | None
    priority: PriorityMode
    profit_metric: ProfitMetric | None
    clarification_needed: bool
    clarification_questions: tuple[str, ...]
    raw_request: str


@dataclass(frozen=True)
class SkuCrossModuleFact:
    sku_key: str
    as_of: date
    daily_sales: Decimal | None
    baseline_daily_sales: Decimal | None
    available_qty: int | None
    in_transit: tuple[InTransitShipment, ...]
    unit_cost: Money | None
    unit_profit: Money | None
    moq: int | None
    carton_qty: int | None
    lead_time_days: int | None
    safety_days: int = 0
    supplier_id: str | None = None
    supplier_compliant: bool = True
    promo_active: bool = False
    promo_ending_soon: bool = False
    ad_spend_spike: bool = False
    evidence_updated_at: str = ""
    data_gaps: tuple[str, ...] = ()
    gross_margin_rate: Decimal | None = None

    def __post_init__(self) -> None:
        rate = self.gross_margin_rate
        if rate is not None and (
            not isinstance(rate, Decimal) or not rate.is_finite() or not 0 <= rate <= 1
        ):
            raise ValueError("gross_margin_rate must be a Decimal between 0 and 1")


@dataclass(frozen=True)
class ToolInvestigationRecord:
    step: int
    tool_name: str
    sku_key: str
    reason: str
    finding: str
    evidence_source: str
    verified: bool = True


@dataclass(frozen=True)
class DemandAssumption:
    name: str
    daily_sales_by_sku: tuple[tuple[str, Decimal], ...]
    rationale: str


@dataclass(frozen=True)
class SkuAllocationLine:
    sku_key: str
    supplier_id: str
    order_qty: int
    order_date: date
    expected_arrival_date: date
    line_cost: Money
    expected_profit: Money
    days_of_cover_before: Decimal | None
    days_of_cover_after: Decimal | None
    estimated_stockout_date: date | None
    deferred_qty: int
    deferred_risk: str | None
    evidence: tuple[str, ...]
    open_purchase_qty: int = 0
    additional_limit: int | None = None
    deducted_shipments: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class RuleValidationIssue:
    sku_key: str | None
    code: str
    message: str


@dataclass(frozen=True)
class ProcurementPlanOption:
    plan_id: str
    name: str
    assumption_name: str
    lines: tuple[SkuAllocationLine, ...]
    deferred_skus: tuple[str, ...]
    total_cost: Money
    remaining_budget: Money
    total_protected_profit: Money
    uncovered_risk_summary: tuple[str, ...]
    validation_passed: bool
    validation_issues: tuple[RuleValidationIssue, ...]
    replan_rounds: int
    tradeoff_note: str


@dataclass(frozen=True)
class ProcurementV2Result:
    status: str
    goal: ProcurementGoal
    investigations: tuple[ToolInvestigationRecord, ...]
    plans: tuple[ProcurementPlanOption, ...]
    recommended_plan_id: str | None
    recommendation_reason: str
    affected_missing_skus: tuple[str, ...]
    missing_data_details: tuple[str, ...]
    executed_orders: int
    next_step_note: str

    def __post_init__(self) -> None:
        if self.executed_orders != 0:
            raise ValueError("Planning cannot execute orders")
