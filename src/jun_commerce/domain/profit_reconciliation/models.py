from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum

from jun_commerce.domain.shared import CurrencyMismatchError, ExchangeRate, Money, StopReason


class CaliberType(str, Enum):  # noqa: UP042
    ORDER_GMV = "order_gmv"
    NET_RECEIPT = "net_receipt"
    CONTRIBUTION_PROFIT = "contribution_profit"
    SETTLEMENT = "settlement"


class DeductionStatus(str, Enum):  # noqa: UP042
    INCLUDED = "included"
    EXCLUDED = "excluded"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class DeductionScopeItem:
    item_name: str
    status: DeductionStatus
    amount: Money | None = None
    source: str = ""
    note: str = ""

    def __post_init__(self) -> None:
        if not self.item_name.strip() or not isinstance(self.status, DeductionStatus):
            raise ValueError("deduction name and status required")
        if self.status is DeductionStatus.UNKNOWN and self.amount is not None:
            raise ValueError("unknown deduction cannot carry an amount")
        if self.amount is not None and not isinstance(self.amount, Money):
            raise TypeError("expected Money")


@dataclass(frozen=True)
class DeductionScopeTable:
    caliber: CaliberType
    items: tuple[DeductionScopeItem, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.items, tuple) or not self.items:
            raise ValueError("expected non-empty tuple of deductions")
        if len({item.item_name.strip() for item in self.items}) != len(self.items):
            raise ValueError("duplicate deduction name")

    @property
    def unknown_items(self) -> tuple[DeductionScopeItem, ...]:
        return tuple(item for item in self.items if item.status is DeductionStatus.UNKNOWN)

    @property
    def has_unknown(self) -> bool:
        return bool(self.unknown_items)


@dataclass(frozen=True)
class CaliberSummary:
    caliber: CaliberType
    definition: str
    amount: Money | None
    evidence_sources: tuple[str, ...]
    deduction_scope: DeductionScopeTable
    caliber_version: str
    business_date: date
    as_of: date
    note: str | None = None

    def __post_init__(self) -> None:
        if self.deduction_scope.caliber is not self.caliber:
            raise ValueError("inconsistent deduction scope")


@dataclass(frozen=True)
class FxMetadata:
    base_currency: str
    quote_currency: str
    rate: Decimal
    fx_date: date
    fx_source: str
    direction: str

    def __post_init__(self) -> None:
        ExchangeRate(
            self.rate, self.fx_date, self.fx_source, self.base_currency, self.quote_currency
        )
        if self.direction != f"1 {self.base_currency} = {self.rate} {self.quote_currency}":
            raise ValueError("invalid FX direction")

    @classmethod
    def from_exchange_rate(cls, fx: ExchangeRate) -> FxMetadata:
        return cls(
            fx.base_currency,
            fx.quote_currency,
            fx.rate,
            fx.fx_date,
            fx.fx_source,
            f"1 {fx.base_currency} = {fx.rate} {fx.quote_currency}",
        )


@dataclass(frozen=True)
class OrderEconomicRecord:
    order_no: str
    store_id: str
    sku_key: str
    business_date: date
    as_of: date
    gross_sales: Money
    discount: Money
    refund: Money
    caliber_version: str = "v1"
    source_system: str = ""
    cogs_usd: Money | None = None
    cogs_cny: Money | None = None
    fx_rate: ExchangeRate | None = None
    platform_fee: Money | None = None
    fulfillment_fee: Money | None = None
    ad_fee: Money | None = None
    cash_received: Money | None = None
    settlement_amount: Money | None = None
    cogs_local: Money | None = None

    def __post_init__(self) -> None:
        for key in (self.order_no, self.store_id, self.sku_key, self.caliber_version):
            if not isinstance(key, str) or not key.strip():
                raise ValueError("order, store, SKU and caliber version required")
        if not isinstance(self.business_date, date) or not isinstance(self.as_of, date):
            raise ValueError("business_date and as_of required")
        if self.fx_rate is not None and not isinstance(self.fx_rate, ExchangeRate):
            raise TypeError("expected ExchangeRate")
        for amount in (self.gross_sales, self.discount, self.refund):
            if not isinstance(amount, Money):
                raise TypeError("sales, discount and refund must be Money")
        currency = self.gross_sales.currency
        for name, expected in (
            ("gross_sales", currency),
            ("discount", currency),
            ("refund", currency),
            ("platform_fee", currency),
            ("fulfillment_fee", currency),
            ("ad_fee", currency),
            ("cash_received", currency),
            ("settlement_amount", currency),
            ("cogs_local", currency),
            ("cogs_usd", "USD"),
            ("cogs_cny", "CNY"),
        ):
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, Money):
                raise TypeError(f"{name} must be Money")
            if value.currency != expected:
                raise CurrencyMismatchError(f"{name} must be in {expected}")
            if name not in ("cash_received", "settlement_amount") and value.cents < 0:
                raise ValueError(f"negative {name}")


@dataclass(frozen=True)
class ProfitBridgeResult:
    order_no: str
    sku_key: str
    currency: str
    caliber_version: str
    business_date: date
    as_of: date
    gross_sales: Money
    discount: Money
    refund: Money
    net_sales: Money
    cogs_usd: Money | None
    cogs_cny: Money | None
    fx_metadata: FxMetadata | None
    platform_fee: Money | None
    fulfillment_fee: Money | None
    ad_fee: Money | None
    contribution_profit: Money | None
    contribution_rate: Decimal | None
    contribution_rate_display: str | None
    deduction_scope: DeductionScopeTable
    stop_reason: StopReason | None = None
    note: str | None = None
    exact_profit_cents_ratio: tuple[int, int] | None = None
    cogs_converted: Money | None = None

    def __post_init__(self) -> None:
        if self.deduction_scope.caliber is not CaliberType.CONTRIBUTION_PROFIT:
            raise ValueError("profit scope required")


@dataclass(frozen=True)
class MultiSkuProfitSummary:
    sku_keys: tuple[str, ...]
    currency: str
    caliber_version: str
    total_net_sales: Money | None
    total_contribution_profit: Money | None
    contribution_rate: Decimal | None
    contribution_rate_display: str | None
    deduction_scope: tuple[DeductionScopeItem, ...]
    missing_or_blocked_reason: str | None = None
    incomplete_sku_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class CaliberPenetrationReport:
    report_caliber_name: str
    management_caliber_name: str
    caliber_differences: tuple[str, ...]
    total_orders: int
    complete_orders: int
    missing_detail_count: int
    orders_requiring_backfill: tuple[str, ...]
    deduction_scope: tuple[DeductionScopeItem, ...]
    complete_profit_available: bool
    warning: str | None = None

    def __post_init__(self) -> None:
        if self.missing_detail_count and (
            self.complete_profit_available or not self.warning or not self.warning.strip()
        ):
            raise ValueError("missing details require a warning and block complete profit")


class SignSemantics(str, Enum):  # noqa: UP042
    RECEIVABLE = "receivable"
    DEDUCTION = "deduction"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ReconciliationKey:
    order_no: str
    transaction_type: str
    currency: str
    period: str

    def __post_init__(self) -> None:
        for name in ("order_no", "transaction_type", "currency", "period"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} required")


@dataclass(frozen=True)
class ReconciliationLine:
    record_id: str
    order_no: str
    transaction_type: str
    currency: str
    period: str
    amount: Money
    sign_semantics: SignSemantics
    fee_rate_version: str | None = None
    source_system: str = ""
    evidence_ref: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.record_id, str) or not self.record_id.strip():
            raise ValueError("record_id required")
        ReconciliationKey(self.order_no, self.transaction_type, self.currency, self.period)
        if not isinstance(self.sign_semantics, SignSemantics):
            raise TypeError("expected SignSemantics")
        if self.amount.currency != self.currency:
            raise CurrencyMismatchError("inconsistent reconciliation currency")

    @property
    def key(self) -> ReconciliationKey:
        return ReconciliationKey(self.order_no, self.transaction_type, self.currency, self.period)


class EvidenceCompleteness(str, Enum):  # noqa: UP042
    COMPLETE = "complete"
    PARTIAL = "partial"
    MISSING = "missing"


class DiscrepancyStatus(str, Enum):  # noqa: UP042
    CONFIRMED = "confirmed"
    PENDING_VERIFICATION = "pending_verification"


@dataclass(frozen=True)
class MatchRecord:
    key: ReconciliationKey
    expected_record_ids: tuple[str, ...]
    actual_record_ids: tuple[str, ...]
    expected_amount: Money | None
    actual_amount: Money | None
    difference: Money | None
    sign_semantics: SignSemantics
    row_expansion_flag: bool
    fee_rate_version: str | None
    evidence_sources: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.sign_semantics, SignSemantics):
            raise TypeError("expected SignSemantics")


@dataclass(frozen=True)
class DiscrepancyItem:
    source_order_no: str
    source_record_ids: tuple[str, ...]
    expected: Money | None
    actual: Money | None
    difference: Money | None
    unit: str
    fee_rate_version: str | None
    evidence_sources: tuple[str, ...]
    confirmed_cause: str | None
    hypothesis: str | None
    next_evidence: str
    impact_amount: Money | None
    evidence_completeness: EvidenceCompleteness
    resolution_deadline: date | None
    confidence_basis: str
    status: DiscrepancyStatus
