from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum

from ..shared.control_plane import PermissionDenied, Role
from ..shared.evidence import StopReason
from ..shared.money import CurrencyMismatchError, Money


def _required(**fields: str) -> None:
    for name, value in fields.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} required")


def _count(value: int, *, positive: bool = False) -> None:
    if type(value) is not int:
        raise TypeError("expected integer")
    if value < 0 or (positive and value == 0):
        raise ValueError("invalid count or duration")


def _date(value: date) -> None:
    if type(value) is not date:
        raise TypeError("expected date")


def _amount(value: Money, currency: str) -> None:
    if not isinstance(value, Money):
        raise TypeError("expected Money")
    _count(value.cents)
    if value.currency != currency:
        raise CurrencyMismatchError("inconsistent ad currency")


@dataclass(frozen=True)
class AdTrafficFact:
    fact_id: str
    business_date: date
    store_id: str
    campaign_id: str
    sku: str
    currency: str | None
    attribution_window_days: int | None
    impressions: int
    clicks: int
    attributed_orders: int
    spend_cents: int
    attributed_sales_cents: int
    keyword_text: str | None = None
    match_type: str | None = None
    search_term: str | None = None
    placement: str | None = None

    def __post_init__(self) -> None:
        _required(
            fact_id=self.fact_id, store_id=self.store_id, campaign_id=self.campaign_id, sku=self.sku
        )
        _date(self.business_date)
        if self.currency is not None:
            if not isinstance(self.currency, str):
                raise TypeError("expected currency string")
            object.__setattr__(self, "currency", self.currency.strip().upper() or None)
        if (
            self.attribution_window_days is not None
            and type(self.attribution_window_days) is not int
        ):
            raise TypeError("expected integer attribution window")
        for value in (
            self.impressions,
            self.clicks,
            self.attributed_orders,
            self.spend_cents,
            self.attributed_sales_cents,
        ):
            _count(value)
        for dimension in (self.keyword_text, self.match_type, self.search_term, self.placement):
            if dimension is not None:
                _required(dimension=dimension)


@dataclass(frozen=True, order=True)
class AdGroupKey:
    store_id: str
    currency: str
    attribution_window_days: int

    def __post_init__(self) -> None:
        _required(store_id=self.store_id, currency=self.currency)
        _count(self.attribution_window_days, positive=True)
        object.__setattr__(self, "currency", self.currency.strip().upper())


@dataclass(frozen=True)
class BlockedAdRecord:
    fact_id: str
    campaign_id: str
    stop_reason: StopReason
    reason: str
    observation_cutoff: date
    alternative_action: str

    def __post_init__(self) -> None:
        _required(
            fact_id=self.fact_id,
            campaign_id=self.campaign_id,
            reason=self.reason,
            alternative_action=self.alternative_action,
        )
        _date(self.observation_cutoff)
        if not isinstance(self.stop_reason, StopReason):
            raise TypeError("expected StopReason")


@dataclass(frozen=True)
class FunnelMetrics:
    group_key: AdGroupKey
    fact_count: int
    impressions: int
    clicks: int
    attributed_orders: int
    spend: Money
    attributed_sales: Money
    ctr: Decimal | None
    cpc: Decimal | None
    cvr: Decimal | None
    acos: Decimal | None
    roas: Decimal | None
    ctr_display: str | None
    cpc_display: str | None
    cvr_display: str | None
    acos_display: str | None
    roas_display: str | None
    naive_row_avg_acos: Decimal | None
    naive_row_avg_acos_display: str | None
    observation_cutoff: date
    attribution_maturity_note: str
    low_sample_warning: str | None = None
    min_clicks_threshold: int = 30
    attribution_mature: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.group_key, AdGroupKey):
            raise TypeError("expected AdGroupKey")
        _date(self.observation_cutoff)
        _required(attribution_maturity_note=self.attribution_maturity_note)
        _count(self.fact_count, positive=True)
        _count(self.min_clicks_threshold, positive=True)
        if not isinstance(self.attribution_mature, bool):
            raise TypeError("expected boolean attribution_mature")
        for value in (self.impressions, self.clicks, self.attributed_orders):
            _count(value)
        _amount(self.spend, self.group_key.currency)
        _amount(self.attributed_sales, self.group_key.currency)
        for ratio, display, denominator in (
            (self.ctr, self.ctr_display, self.impressions),
            (self.cpc, self.cpc_display, self.clicks),
            (self.cvr, self.cvr_display, self.clicks),
            (self.acos, self.acos_display, self.attributed_sales.cents),
            (self.roas, self.roas_display, self.spend.cents),
            (self.naive_row_avg_acos, self.naive_row_avg_acos_display, self.attributed_sales.cents),
        ):
            if denominator == 0:
                if ratio is not None or display is not None:
                    raise ValueError("undefined ratio")
            elif not isinstance(ratio, Decimal) or not ratio.is_finite() or ratio < 0:
                raise ValueError("expected finite nonnegative Decimal")
            elif not isinstance(display, str) or not display.strip():
                raise ValueError("missing ratio display")


@dataclass(frozen=True)
class FunnelAggregationResult:
    observation_cutoff: date
    groups: tuple[FunnelMetrics, ...]
    blocked_records: tuple[BlockedAdRecord, ...]
    is_partial: bool

    def __post_init__(self) -> None:
        _date(self.observation_cutoff)
        if not isinstance(self.groups, tuple) or not isinstance(self.blocked_records, tuple):
            raise TypeError("expected tuples")
        if self.is_partial is not bool(self.blocked_records):
            raise ValueError("inconsistent partial result")
        if any(
            not isinstance(g, FunnelMetrics) or g.observation_cutoff != self.observation_cutoff
            for g in self.groups
        ):
            raise ValueError("invalid funnel group")
        if any(
            not isinstance(r, BlockedAdRecord) or r.observation_cutoff != self.observation_cutoff
            for r in self.blocked_records
        ):
            raise ValueError("invalid blocked record")


class AdAdjustmentType(str, Enum):  # noqa: UP042
    BID_CHANGE = "bid_change"
    BUDGET_CHANGE = "budget_change"
    NEGATIVE_KEYWORD = "negative_keyword"
    PAUSE_TARGET = "pause_target"


@dataclass(frozen=True)
class GuardDecision:
    allowed: bool
    stop_reason: StopReason | None
    reason: str
    alternative_suggestion: str
    observation_cutoff: date | None = None

    def __post_init__(self) -> None:
        _required(reason=self.reason, alternative_suggestion=self.alternative_suggestion)
        if type(self.allowed) is not bool or (
            self.stop_reason is not None and not isinstance(self.stop_reason, StopReason)
        ):
            raise TypeError("invalid guard decision")
        if self.observation_cutoff is not None:
            _date(self.observation_cutoff)


def _require_proposer(role: Role) -> None:
    if not isinstance(role, Role) or role not in (Role.ADS_OPERATOR, Role.PLANNER, Role.ADMIN):
        raise PermissionDenied("ad_adjustment")


@dataclass(frozen=True)
class AdAdjustmentProposal:
    proposal_id: str
    store_id: str
    campaign_id: str
    currency: str
    attribution_window_days: int
    adjustment_type: AdAdjustmentType
    why_change: str
    what_to_change: str
    observation_window_days: int
    stop_or_rollback_evidence: str
    budget_cap: Money
    owner: str
    requested_by_role: Role
    approval_required: bool = True
    execution_mode: str = "external_manual_after_approval"

    def __post_init__(self) -> None:
        _require_proposer(self.requested_by_role)
        if not isinstance(self.adjustment_type, AdAdjustmentType):
            raise TypeError("expected AdAdjustmentType")
        _required(
            proposal_id=self.proposal_id,
            campaign_id=self.campaign_id,
            why_change=self.why_change,
            what_to_change=self.what_to_change,
            stop_or_rollback_evidence=self.stop_or_rollback_evidence,
            owner=self.owner,
        )
        key = AdGroupKey(self.store_id, self.currency, self.attribution_window_days)
        object.__setattr__(self, "currency", key.currency)
        _count(self.observation_window_days, positive=True)
        _amount(self.budget_cap, key.currency)
        if (
            self.approval_required is not True
            or self.execution_mode != "external_manual_after_approval"
        ):
            raise ValueError("审批后仅可在外部手动执行")
