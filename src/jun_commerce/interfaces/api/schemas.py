from datetime import date, datetime
from decimal import Decimal
from hashlib import sha256 as digest
from re import fullmatch
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    AliasChoices,
    AliasPath,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SecretStr,
    StrictBool,
    StrictInt,
    StringConstraints,
    model_validator,
)

from jun_commerce.domain.ads_operations import (
    AdAdjustmentType,
    AdDimension,
    BrandSplitReport,
    BusinessModel,
    ExperimentDesignInput,
    FunnelDiagnosis,
)
from jun_commerce.domain.procurement_v2.models import ProfitMetric
from jun_commerce.domain.procurement_v2.planner import SKU_IDENTIFIER
from jun_commerce.domain.product_research.intent import normalize_timeframe
from jun_commerce.domain.product_research.models import SCORE_DIMENSIONS, Marketplace, PipelineStage
from jun_commerce.domain.profit_reconciliation import (
    FxMetadata,
    OrderEconomicRecord,
    RefundDisposalType,
)
from jun_commerce.domain.profit_reconciliation.models import DeductionScopeItem, DeductionStatus
from jun_commerce.domain.profit_reconciliation.p2_governance import (
    MonthEndAdjustment,
    MonthEndAdjustmentType,
    ReportVersionSnapshot,
)
from jun_commerce.domain.service_compliance import p2_governance as p2
from jun_commerce.domain.service_compliance.models import KnowledgeRule, RuleStatus
from jun_commerce.domain.service_compliance.p1_workflows import ReturnSliceDimension
from jun_commerce.domain.service_compliance.privacy import analyze_privacy, audit_service_privacy
from jun_commerce.domain.shared import ApprovalState, ExchangeRate, Money, StopReason
from jun_commerce.domain.shared.accounts import AccountAuditEntry, AccountType, FeatureCode
from jun_commerce.domain.shared.control_plane import (
    ActionType,
    AutonomyLevel,
    ControlPlaneDecision,
    PolicyOutcome,
    PolicyReplayResult,
    RiskLevel,
    Role,
)
from jun_commerce.domain.shared.tools import ToolDescriptor
from jun_commerce.domain.supply_chain import SupplierSelectionResult
from jun_commerce.domain.supply_chain.models import (
    ArrivalTracking,
    CheckpointStatus,
    PurchaseReview,
)

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4096)]


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HealthResponse(BaseModel):
    status: str = "ok"
    settings: dict[str, object]
    modules: list[str]
    tools_count: int
    golden_ready: bool = True


class ToolListResponse(BaseModel):
    tools: tuple[ToolDescriptor, ...]


class ResearchOptions(RequestModel):
    # Paid fallback always requires an explicit per-request budget.
    paid_request_limit: StrictInt = Field(default=0, ge=0)
    use_llm: StrictBool = True


class ResearchToolSelection(RequestModel):
    """A user-selected tool bypasses intent classification and cannot start a pipeline."""

    stage: PipelineStage
    marketplace: Marketplace
    params: dict[str, Text] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_tool_parameters(self) -> "ResearchToolSelection":
        allowed = {
            "market_overview": set(),
            "trend": {"timeframe"},
            "category": {"category_name", "max_depth"},
            "competitor": {"asins"},
            "review": {"asins", "max_reviews"},
            "keyword": {"max_keywords"},
            "supplier": {"platforms", "currency", "min_price", "max_price", "max_moq"},
            "score": set(SCORE_DIMENSIONS),
        }
        params = self.params
        if self.stage.value not in allowed or params.keys() - allowed[self.stage.value]:
            raise ValueError("Invalid parameters for research tool")
        if "timeframe" in params and not normalize_timeframe(params["timeframe"]):
            raise ValueError("Invalid timeframe")
        for key, ceiling in (
            ("max_keywords", 100),
            ("max_reviews", 500),
            ("max_moq", 10000000),
            ("max_depth", 10),
        ):
            if key in params and (
                not params[key].isdecimal() or not 1 <= int(params[key]) <= ceiling
            ):
                raise ValueError("Invalid count")
        if self.stage is PipelineStage.REVIEW and "asins" not in params:
            raise ValueError("Missing ASIN")
        if "asins" in params:
            asins = params["asins"].split(",")
            if len(asins) > 20 or any(
                not a.isascii() or not a.isalnum() or len(a) > 20 for a in asins
            ):
                raise ValueError("Invalid ASIN list")
        if self.stage is PipelineStage.SCORE and (
            set(params) != set(SCORE_DIMENSIONS)
            or any(not score.isdecimal() or not 0 <= int(score) <= 100 for score in params.values())
        ):
            raise ValueError("Scores must be between 0 and 100")
        if self.stage is PipelineStage.SUPPLIER:
            if set(params.get("platforms", "1688,Alibaba").split(",")) - {"1688", "Alibaba"}:
                raise ValueError("Invalid supplier platform")
            if params.get("currency", "USD") not in {"CNY", "USD"}:
                raise ValueError("Invalid supplier currency")
            if any(
                not fullmatch(r"[0-9]{1,12}(?:[.][0-9]{1,2})?", params[k])
                for k in ("min_price", "max_price")
                if k in params
            ):
                raise ValueError("Invalid price")
            prices = [
                Money.from_str(params[k], params.get("currency", "USD")).cents
                for k in ("min_price", "max_price")
                if k in params
            ]
            if any(value < 0 for value in prices) or prices != sorted(prices):
                raise ValueError("Invalid price range")
        return self


class ProductResearchChatRequest(ResearchOptions):
    tool: ResearchToolSelection | None = None
    query: Text = Field(validation_alias=AliasChoices("query", "user_input", "message"))


class ResearchUsage(BaseModel):
    research_data_mode: str | None = None
    direct_attempts: int | None = None
    cache_hits: int = 0
    paid_attempts: int | None = None
    paid_limit: int | None = None
    paid_limited: bool = False
    paid_requests: list[dict[str, str]] = Field(default_factory=list)
    llm_provider: str | None = None
    llm_attempts: int | None = None
    report_source: Literal["llm", "rules", "fallback"] | None = None
    report_reason: str = ""
    narrative_summary: str = ""
    narrative_action: str = ""
    report_fallback_used: bool = False


class ProductResearchChatResponse(ResearchUsage):
    intent: str
    intent_source: Literal["llm", "rules"] | None = None
    keyword: str = ""
    marketplace: Marketplace | None = None
    additional_params: dict[str, str] = Field(default_factory=dict)
    mode: str
    answer: str
    tool_result: dict[str, object] | None = None
    early_stop_reason: str | None
    pipeline_stages: list[str]
    pipeline_stage_results: list[dict[str, object]] = Field(default_factory=list)
    report_markdown: str


class ResearchProfitRequest(RequestModel):
    marketplace: Marketplace
    selling_price: Text
    cost_price: Text
    shipping_fee: Text
    duty_rate: Text
    weight_grams: Text
    size_tier: Text
    category: Text | None = None
    fee_schedule_version: Text | None = None


class ProductResearchPipelineRequest(ResearchOptions):
    keyword: Text
    marketplace: Marketplace = Marketplace.US
    timeframe: Text | None = None
    additional_params: dict[str, str] = Field(default_factory=dict)
    target_profit_margin: Decimal | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    include_details: StrictBool = False


def _validate_requested_sku(item: str) -> str:
    if not analyze_privacy(item).original_export_allowed:
        raise ValueError("Invalid SKU identifier")
    return item


class ProcurementV2PlanRequest(RequestModel):
    query: Text
    scenario_id: str | None = None
    as_of: date | None = None
    sku_keys: (
        list[
            Annotated[
                str,
                StringConstraints(pattern=SKU_IDENTIFIER),
                AfterValidator(_validate_requested_sku),
            ]
        ]
        | None
    ) = None
    budget_currency: Text | None = None
    profit_metric: ProfitMetric | None = None


class SupplyChainReplenishRequest(RequestModel):
    claimed_role: object = Field(default=None, exclude=True)
    sku: Text | None = None
    as_of: date | None = None
    idempotency_key: Text | None = None
    case_id: Text | None = None


class SupplyChainResumeRequest(RequestModel):
    as_of: date | None = None


class SupplyChainRunResponse(BaseModel):
    run_id: str
    sku_key: str
    as_of: date
    supplier_lead_time_days: int | None
    supplier_unit_price: Money | None
    status: CheckpointStatus
    detail: str = ""
    suggested_qty: int | None
    selected_supplier_id: str | None
    supplier_rationale: str
    po_id: str | None
    approval_id: str | None
    stop_reason: StopReason | None
    erp_po_no: str | None
    arrival_tracking: ArrivalTracking | None
    purchase_review: PurchaseReview | None = None
    approval_policy: ControlPlaneDecision | None = None
    draft_amount: Money | None = None


class PendingPurchase(BaseModel):
    run: SupplyChainRunResponse
    approvals_received: tuple[str, ...]
    required_approvers: tuple[str, ...]


class ApprovalDecisionRequest(RequestModel):
    claimed_role: object = Field(default=None, exclude=True)
    decision: Literal["approve", "reject"]
    reason: str = Field(default="", pattern=r"^[^\x00]*$")


class ApprovalDecisionResponse(BaseModel):
    approval_id: str
    state: ApprovalState
    approvals_received: tuple[str, ...]
    required_approvers: tuple[str, ...]


class SupplyChainReplenishResponse(BaseModel):
    sku: str
    as_of: date
    status: str
    net_gap: Decimal | None
    open_purchase_qty: int = 0
    pending_approval_qty: int = 0
    remaining_gap: Decimal | None = None
    suggested_qty: int | None
    stop_reason: str | None
    requires_approval: bool


class StockPreview(BaseModel):
    """Read-only calculation for one SKU. Missing inputs never imply zero stock."""

    product_name: str = ""
    stock_source: str = "演示案例"
    unverified_inbound: int | None = None

    sku: str
    as_of: date
    status: str
    stop_reason: str | None
    on_hand: int | None
    fba: int | None
    reserved: int | None
    unavailable: int | None
    daily_avg: Decimal | None
    in_transit: int | None
    target_qty: Decimal | None
    net_gap: Decimal | None
    open_purchase_qty: int = 0
    pending_approval_qty: int = 0
    remaining_gap: Decimal | None = None
    suggested_qty: int | None
    arrival: date | None
    carton: int | None
    moq: int | None
    cargo_amount: str | None
    currency: str | None
    lead_time_days: int | None = None
    safety_days: int | None = None
    rule_budget: Money | None = None
    deducted_shipment_ids: tuple[str, ...] = ()
    draft_policy: PolicyReplayResult | None = None
    suppliers: SupplierSelectionResult | None = None
    purchase_review: PurchaseReview | None = None


class LedgerEntry(BaseModel):
    record_id: str
    policy_version: str
    action_type: str
    decision: str
    risk_level: str
    approval_id: str | None
    idempotency_key: str
    object_ref: str
    created_at: datetime | None


class ProfitBridgeRequest(RequestModel):
    order_no: Text = "P1"


class SkuProfitRequest(RequestModel):
    store_id: Text
    period: Annotated[str, StringConstraints(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")]
    sku_key: Text


_Price = Annotated[str, StringConstraints(pattern=r"^\d{1,15}(\.\d{1,2})?$")]


class ProfitDetailRequest(RequestModel):
    """One explicit, unsaved USD order line. Never infer missing deductions."""

    store_id: Text
    order_no: Text
    sku_key: Text
    business_date: date
    as_of: date
    caliber_version: Text = "v1"
    gross_sales: _Price
    discount: _Price
    refund: _Price
    platform_fee: _Price | None = None
    fulfillment_fee: _Price | None = None
    ad_fee: _Price | None = None
    cash_received: _Price | None = None
    settlement_amount: _Price | None = None
    cogs_usd: _Price | None = None
    cogs_cny: _Price | None = None
    fx_rate: Annotated[str, StringConstraints(pattern=r"^\d{1,8}(\.\d{1,12})?$")] | None = None
    fx_date: date | None = None
    fx_source: Text | None = None

    @model_validator(mode="after")
    def check_line(self) -> "ProfitDetailRequest":
        if self.business_date > self.as_of:
            raise ValueError("业务日晚于观察日")
        if self.cogs_cny is not None and self.cogs_usd is not None:
            raise ValueError("采购成本只填写一个币种")
        if self.cogs_cny is None and any((self.fx_rate, self.fx_date, self.fx_source)):
            raise ValueError("人民币成本折算时才填写汇率")
        if self.fx_rate and Decimal(self.fx_rate) <= 0:
            raise ValueError("汇率必须大于零")
        return self

    def record(self) -> OrderEconomicRecord:
        def amount(raw: str | None, currency: str = "USD") -> Money | None:
            return Money.from_str(raw, currency) if raw is not None else None

        fx = None
        if self.fx_rate and self.fx_date and self.fx_source:
            fx = ExchangeRate(Decimal(self.fx_rate), self.fx_date, self.fx_source)
        return OrderEconomicRecord(
            order_no=self.order_no,
            store_id=self.store_id,
            sku_key=self.sku_key,
            business_date=self.business_date,
            as_of=self.as_of,
            caliber_version=self.caliber_version,
            source_system="手工录入",
            gross_sales=Money.from_str(self.gross_sales, "USD"),
            discount=Money.from_str(self.discount, "USD"),
            refund=Money.from_str(self.refund, "USD"),
            platform_fee=amount(self.platform_fee),
            fulfillment_fee=amount(self.fulfillment_fee),
            ad_fee=amount(self.ad_fee),
            cogs_usd=amount(self.cogs_usd),
            cogs_cny=amount(self.cogs_cny, "CNY"),
            fx_rate=fx,
            cash_received=amount(self.cash_received),
            settlement_amount=amount(self.settlement_amount),
        )


class Projection(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class Deduction(Projection):
    item_name: str
    status: str
    amount: Decimal | None = Field(
        validation_alias=AliasPath("amount", "amount_decimal"), default=None
    )
    currency: str | None = Field(validation_alias=AliasPath("amount", "currency"), default=None)
    source: str
    note: str


class Scope(Projection):
    caliber: str
    items: list[Deduction]


class Caliber(Projection):
    caliber: str
    definition: str
    amount: Decimal | None = Field(
        validation_alias=AliasPath("amount", "amount_decimal"), default=None
    )
    currency: str | None = Field(validation_alias=AliasPath("amount", "currency"), default=None)
    deduction_scope: Scope
    evidence_sources: list[str]
    note: str | None


class MoneyPayload(Projection):
    cents: int
    currency: str


class ProfitBridgeResponse(Projection):
    order_no: str
    sku_key: str
    gross_sales: Decimal = Field(validation_alias=AliasPath("gross_sales", "amount_decimal"))
    cogs_cny: Decimal | None = Field(
        validation_alias=AliasPath("cogs_cny", "amount_decimal"), default=None
    )
    cogs_usd: Decimal | None = Field(
        validation_alias=AliasPath("cogs_usd", "amount_decimal"), default=None
    )
    cogs_converted: MoneyPayload | None = None
    fx_metadata: FxMetadata | None
    currency: str
    as_of: date
    business_date: date
    caliber_version: str
    net_sales: Decimal = Field(validation_alias=AliasPath("net_sales", "amount_decimal"))
    contribution_profit: Decimal | None = Field(
        validation_alias=AliasPath("contribution_profit", "amount_decimal"), default=None
    )
    contribution_rate: Decimal | None
    contribution_rate_display: str | None
    deduction_scope: Scope
    stop_reason: str | None
    note: str | None
    calibers: list[Caliber] = Field(default_factory=list)


def _amount_text(value: object) -> str:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, str):
        return value
    raise ValueError("Amount must be a decimal string")


def _display_money(value: Money) -> str:
    return value.to_display_str()


AmountText = Annotated[Text, BeforeValidator(_amount_text)]
MoneyText = Annotated[str, BeforeValidator(_display_money)]


class MultiSkuProfitRequest(RequestModel):
    order_nos: list[Text] = Field(min_length=1)


class MultiSkuProfitResponse(Projection):
    sku_keys: list[str]
    currency: str
    caliber_version: str
    total_net_sales: MoneyText | None
    total_contribution_profit: MoneyText | None
    contribution_rate: AmountText | None
    contribution_rate_display: str | None
    deduction_scope: list[Deduction]
    missing_or_blocked_reason: str | None
    incomplete_sku_keys: list[str]
    orders_requiring_backfill: list[str] = Field(default_factory=list)
    caliber_differences: list[str] = Field(default_factory=list)


class SkuProfitResponse(BaseModel):
    lines: list[ProfitBridgeResponse]
    summary: MultiSkuProfitResponse


class ReconciliationRequest(RequestModel):
    store_id: Text
    period: Text
    as_of: date
    resolution_deadlines: dict[Text, date] | None = None


class RefundEvidenceRequest(RequestModel):
    order_no: Text
    refund_type: RefundDisposalType
    inspection_record_id: Text | None = None
    inventory_disposal_record_id: Text | None = None
    cost_reversal_evidence: Text | None = None


class SensitivityRequest(RequestModel):
    order_no: Text | None = None
    delta: AmountText = "50.00"
    currency: Text = "USD"


class SensitivityResponse(Projection):
    factor: str
    delta: MoneyText
    baseline_net_sales: MoneyText
    adjusted_net_sales: MoneyText
    baseline_profit: MoneyText
    adjusted_profit: MoneyText
    profit_delta: MoneyText
    baseline_rate_display: str | None
    adjusted_rate_display: str | None
    cost_auto_reversed: bool
    owner_action: str
    deduction_scope: list[Deduction]


class FeeDisputeRequest(RequestModel):
    transaction_id: Text
    fee_type: Text
    region: Text
    transaction_date: date
    product_spec: Text
    expected_amount: AmountText
    actual_amount: AmountText
    currency: Text
    fee_schedule_version: str | None = None
    attachments: list[str] = Field(default_factory=list)
    owner: str = ""
    cross_period_possible: bool = False
    spec_changed_possible: bool = False


class FeeDisputeResponse(Projection):
    status: str
    transaction_id: str
    fee_type: str
    region: str
    transaction_date: date
    product_spec: str
    expected_amount: MoneyText
    actual_amount: MoneyText
    difference: MoneyText
    currency: str = Field(validation_alias=AliasPath("difference", "currency"))
    fee_schedule_version: str | None
    attachments: list[str]
    owner: str
    platform_overcharge_concluded: bool
    checklist_notes: list[str]
    reason: str


class AdsFunnelRequest(RequestModel):
    case_id: Text | None = None
    store_id: Text | None = None
    observation_cutoff: date | None = None
    start_date: date | None = None
    end_date: date | None = None
    campaign_id: Text | None = None
    sku: Text | None = None

    @model_validator(mode="after")
    def check_dates(self) -> "AdsFunnelRequest":
        if self.start_date and self.end_date and self.start_date > self.end_date:
            raise ValueError("开始日期不得晚于结束日期")
        return self


class FunnelGroup(Projection):
    store_id: str = Field(validation_alias=AliasPath("group_key", "store_id"))
    currency: str = Field(validation_alias=AliasPath("group_key", "currency"))
    attribution_window_days: int = Field(
        validation_alias=AliasPath("group_key", "attribution_window_days")
    )
    fact_count: int
    impressions: int
    clicks: int
    attributed_orders: int
    spend: Decimal = Field(validation_alias=AliasPath("spend", "amount_decimal"))
    attributed_sales: Decimal = Field(
        validation_alias=AliasPath("attributed_sales", "amount_decimal")
    )
    ctr: Decimal | None
    cpc: Decimal | None
    cvr: Decimal | None
    acos: Decimal | None
    acos_display: str | None
    roas: Decimal | None
    naive_row_avg_acos_display: str | None
    attribution_mature: bool
    attribution_maturity_note: str
    low_sample_warning: str | None


class BlockedRecord(Projection):
    fact_id: str
    stop_reason: str
    reason: str
    alternative_action: str


class AdsFunnelResponse(Projection):
    observation_cutoff: date
    groups: list[FunnelGroup]
    blocked_records: list[BlockedRecord]
    is_partial: bool


class AdsDrilldownRequest(RequestModel):
    case_id: Text = "drilldown_anomaly_case"
    store_id: Text | None = None
    campaign_id: Text
    dimension: AdDimension
    observation_cutoff: date | None = None
    start_date: date | None = None
    end_date: date | None = None
    sku: Text | None = None
    attribution_window_days: int | None = Field(default=None, strict=True, gt=0)
    currency: Text | None = None


class AdsDiagnosisResponse(BaseModel):
    groups: list[FunnelDiagnosis]
    metrics: list[FunnelGroup]
    blocked_records: list[BlockedRecord]
    is_partial: bool


def _rate_input(value: object) -> object:
    if type(value) not in (str, int, Decimal):
        raise ValueError("Use decimal text for rates")
    return value


Rate = Annotated[Decimal, Field(ge=0, allow_inf_nan=False), BeforeValidator(_rate_input)]
Days = Annotated[int, Field(strict=True, ge=0)]


class AdsProfitScope(RequestModel):
    cogs_included: StrictBool
    platform_fee_included: StrictBool
    refund_included: StrictBool
    attribution_note: Text
    organic_overlap_note: Text


class AdsSales(RequestModel):
    cents: int = Field(strict=True, ge=0)
    currency: Text


class AdsBreakevenRequest(RequestModel):
    pre_ad_contribution_margin: Rate = Field(le=1)
    attributed_sales: AdsSales
    profit_scope: AdsProfitScope


class AdsDecisionRequest(AdsFunnelRequest):
    currency: Text | None = None
    attribution_window_days: int | None = Field(default=None, strict=True, gt=0)


class AdsInventoryCardRequest(AdsDecisionRequest):
    sku: Text
    available_inventory: int = Field(strict=True, ge=0)
    cover_days: Rate
    restock_eta_days: Days
    scale_up_requested: StrictBool = True


BrandSplitResponse = BrandSplitReport


class AdsBrandSplitRequest(AdsFunnelRequest):
    brand_terms: tuple[Text, ...] = Field(min_length=1)


class AdsReviewPolicy(RequestModel):
    policy_version: str = Field(default="", max_length=4096)
    source: str = Field(default="", max_length=4096)
    competitor_trademarks: tuple[Text, ...] = ()
    prohibited_phrases: tuple[Text, ...] = ()
    incompatible_attributes: tuple[Text, ...] = ()


class AdsSearchReviewRequest(RequestModel):
    search_terms: tuple[Text, ...] = Field(min_length=1)
    policy: AdsReviewPolicy | None = None


class AdsQualityRequest(RequestModel):
    case_id: Text
    expected_campaign_ids: tuple[Text, ...] = ()
    expected_currencies: tuple[Text, ...] = ()
    expected_attribution_windows: tuple[Annotated[int, Field(strict=True, gt=0)], ...] = ()


class AdsModeRequest(AdsDecisionRequest):
    business_model: BusinessModel
    pre_ad_contribution_margin: Rate | None = None
    inventory_cover_days: Days | None = None
    restock_eta_days: Days | None = None
    brand_search_share: Rate | None = None


class AdsBudget(RequestModel):
    cents: int = Field(strict=True, gt=0)
    currency: Text


class AdsExperimentRequest(RequestModel):
    idempotency_key: Text
    experiment_id: Text
    store_id: Text
    campaign_id: Text
    target_object: Text
    start_date: date
    end_date: date
    traffic_or_audience_condition: Text
    current_baseline: Text
    primary_variables: tuple[Text, ...]
    change_description: Text
    primary_metric: Text
    guardrail_metrics: tuple[Text, ...]
    budget_cap: AdsBudget
    currency: Text
    attribution_window_days: int = Field(strict=True, gt=0)
    stop_line: Text
    owner: Text
    rollback_action: Text
    adjustment_type: AdAdjustmentType = AdAdjustmentType.BID_CHANGE
    interference_notes: tuple[Text, ...] = ()

    def design(self, role: Role) -> ExperimentDesignInput:
        return ExperimentDesignInput(
            **self.model_dump(exclude={"idempotency_key", "budget_cap"}),
            budget_cap=Money(self.budget_cap.cents, self.budget_cap.currency),
            requested_by_role=role,
        )


def _validate_scope(value: str) -> str:
    if p2.redact_outbound_text(value)[1]:
        raise ValueError("检索范围字段不得包含敏感个人信息")
    return value


ScopeText = Annotated[Text, AfterValidator(_validate_scope)]


class KnowledgeContext(RequestModel):
    claimed_role: str | None = None
    as_of: date | None = None
    region: ScopeText | None = None
    category: ScopeText | None = None


TransactionId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")]


class ServiceInquiryRequest(KnowledgeContext):
    order_no: TransactionId | None = None
    return_no: TransactionId | None = None
    language: p2.SupportedLanguage = p2.SupportedLanguage.ZH
    message: Text = Field(validation_alias=AliasChoices("message", "raw_message"))
    session_id: Text = "demo"
    model: str = ""
    batch: str = ""
    usage_context: str = ""


def _redact_rule_text(value: str) -> str:
    return p2.redact_outbound_text(value)[0]


DisplayedRuleText = Annotated[str, AfterValidator(_redact_rule_text)]


class ServiceInquiryResponse(BaseModel):
    intent: str | None
    secondary_intents: tuple[str, ...]
    route: str
    next_action: str
    used_fallback: bool
    isolated_message: DisplayedRuleText
    injection_detected: bool
    safety_escalated: bool
    triage_category: str | None = None
    triage_next_steps: DisplayedRuleText | None = None
    prohibited_actions: tuple[DisplayedRuleText, ...] = ()
    handoff_required: bool
    handoff_reason: str | None
    hits_count: int
    rule_conflicts: tuple[DisplayedRuleText, ...]


class KnowledgeSearchRequest(KnowledgeContext):
    query: Text
    limit: int = Field(default=5, ge=1, le=100, strict=True)


class Hit(Projection):
    rule_id: DisplayedRuleText = Field(validation_alias=AliasPath("rule", "rule_id"))
    source: DisplayedRuleText = Field(validation_alias=AliasPath("rule", "source"))
    section: DisplayedRuleText = Field(validation_alias=AliasPath("rule", "section"))
    title: DisplayedRuleText = Field(validation_alias=AliasPath("rule", "title"))
    text: DisplayedRuleText = Field(validation_alias=AliasPath("rule", "text"))
    sha256: str = Field(validation_alias=AliasPath("rule", "sha256"))
    version: DisplayedRuleText = Field(validation_alias=AliasPath("rule", "version"))
    role: list[str] = Field(validation_alias=AliasPath("rule", "allowed_roles"))
    status: str | None = Field(validation_alias=AliasPath("rule", "status"))
    effective_from: date | None = Field(validation_alias=AliasPath("rule", "effective_from"))
    effective_to: date | None = Field(validation_alias=AliasPath("rule", "effective_to"))
    score: Decimal
    rerank_score: Decimal | None
    match_channel: str


class KnowledgeSearchResponse(Projection):
    hits: list[Hit]
    filtered_out_rule_ids: tuple[DisplayedRuleText, ...]
    rule_conflicts: tuple[DisplayedRuleText, ...]


Quantity = Annotated[int, Field(strict=True, ge=0)]
SampleSize = Annotated[int, Field(strict=True, ge=1)]


def _validate_rule_id(value: str) -> str:
    if (
        value.strip() != value
        or not analyze_privacy(value).original_export_allowed
        or not audit_service_privacy(value, is_outbound_reply=True).compliant
    ):
        raise ValueError("Invalid rule ID")
    return value


class KnowledgeRuleIdRequest(RequestModel):
    rule_id: Annotated[str, Field(min_length=1, max_length=4096), AfterValidator(_validate_rule_id)]


class KnowledgeRuleRequest(KnowledgeRuleIdRequest):
    source: Text
    section: Text
    title: Text
    text: Text
    version: Text
    status: RuleStatus
    effective_from: date
    effective_to: date | None = None
    region: Text
    category: Text
    allowed_roles: frozenset[Role] = Field(min_length=1)
    sha256: Text | None = Field(default=None, pattern=r"^[a-fA-F0-9]{64}$")
    parent_section: str = ""
    chunk_index: StrictInt = Field(default=0, ge=0)
    needs_review: StrictBool = False
    date_expression_note: str = ""

    constraints: tuple[()] = ()

    def to_rule(self) -> KnowledgeRule:
        if self.effective_to and self.effective_to < self.effective_from:
            raise ValueError("Invalid rule dates")
        values = self.model_dump(exclude={"rule_id", "sha256"})
        for field in values.values():
            if (
                isinstance(field, str)
                and field
                and (
                    not field.strip()
                    or not analyze_privacy(field).original_export_allowed
                    or not audit_service_privacy(field, is_outbound_reply=True).compliant
                )
            ):
                raise ValueError("Invalid knowledge field")
        return KnowledgeRule(
            rule_id=self.rule_id,
            sha256=self.sha256 or digest(self.text.encode()).hexdigest(),
            **values,
        )


class ReturnDetail(RequestModel):
    record_id: Text
    sku: Text
    style: Text
    size: Text
    batch: Text
    region: Text
    returned_qty: Quantity
    reason_tag: Text
    review_text: str = ""
    inspection_note: str = ""


class RootCauseRequest(RequestModel):
    records: list[ReturnDetail] = Field(min_length=1)
    dimension: ReturnSliceDimension
    fulfilled_by_slice: dict[Text, Quantity | None] = Field(default_factory=dict)
    window_label: Text
    min_fulfilled_sample: SampleSize = 30


class ObservedRootCauseRequest(RootCauseRequest):
    observation_mature: StrictBool = True


class OrderFacts(RequestModel):
    order_no: str = ""
    item_summary: str = ""
    purchased_on: date | None = None
    order_status: str = ""
    has_refund_receipt: StrictBool = False


class CustomerDraftRequest(RequestModel):
    return_no: TransactionId | None = None
    language: p2.SupportedLanguage = p2.SupportedLanguage.ZH
    message: Text = Field(validation_alias=AliasChoices("message", "raw_message"))
    order_facts: OrderFacts = Field(default_factory=OrderFacts)
    region: ScopeText | None = None
    category: ScopeText | None = None
    as_of: date | None = None
    model: str = ""
    batch: str = ""
    usage_context: str = ""


class ApparelSizingRequest(RequestModel):
    sku: Text
    style: Text
    size: Text
    fulfilled_qty: Quantity | None
    returned_qty: Quantity
    size_chart_version: str
    measured_dimensions: str
    description_version: str
    size_chart_matches_measurement: StrictBool
    description_matches_size_chart: StrictBool
    buyer_reasons: tuple[Text, ...]
    window_label: Text
    min_fulfilled_sample: SampleSize = 30


class SubmittedMaterial(RequestModel):
    material_name: Text
    evidence_ref: str = ""
    valid_until: date | None = None
    confirmed_non_compliant: StrictBool = False
    conflict_note: str = ""


class CompliancePrecheckRequest(RequestModel):
    product_name: Text
    product_features: tuple[Text, ...] = ()
    region: ScopeText
    category: ScopeText
    as_of: date | None = None
    submitted_materials: tuple[SubmittedMaterial, ...] = ()


def _autonomy_input(value: object) -> object:
    if isinstance(value, str):
        return "semi_auto" if value.lower() == "supervised" else value.lower()
    return value


AutonomyInput = Annotated[AutonomyLevel, BeforeValidator(_autonomy_input)]
PolicyThreshold = Annotated[Decimal, Field(gt=0, allow_inf_nan=False), BeforeValidator(_rate_input)]


class AutonomyRequest(RequestModel):
    autonomy_level: AutonomyInput


class PolicyRegistration(RequestModel):
    low_threshold: PolicyThreshold
    high_threshold: PolicyThreshold
    currency: Text = "CNY"
    autonomy_level: AutonomyInput = AutonomyLevel.SEMI_AUTO


class PolicyRollbackRequest(RequestModel):
    version: Text
    registration: PolicyRegistration | None = Field(default=None, alias="register")


class PolicyReplayRequest(RequestModel):
    action_type: ActionType
    object_ref: Text
    amount: Annotated[
        Decimal,
        Field(ge=0, max_digits=20, decimal_places=2, allow_inf_nan=False),
        BeforeValidator(_rate_input),
    ]
    currency: Text
    reversibility: StrictBool
    versions: list[Text] = Field(min_length=1)


class AuditDashboardRequest(RequestModel):
    action_type: ActionType | None = None
    risk_level: RiskLevel | None = None
    outcome: PolicyOutcome | None = None
    object_ref: Text | None = None
    policy_version: Text | None = None
    start_at: datetime | None = None
    end_at: datetime | None = None


class PurchaseDecision(BaseModel):
    """Business report fields. Operational ledger identifiers stay in LedgerEntry."""

    model_config = ConfigDict(from_attributes=True)

    action_type: ActionType
    object_ref: str
    risk_level: RiskLevel
    outcome: PolicyOutcome
    approval_id: str | None
    policy_version: str
    created_at: datetime | None


class AuditDashboardResponse(BaseModel):
    total_count: int
    records: tuple[PurchaseDecision, ...]
    by_outcome: dict[str, int]
    by_risk_level: dict[str, int]
    by_policy_version: dict[str, int]


class ExplainRunRequest(RequestModel):
    run_id: Text


class ExplainScenarioRequest(RequestModel):
    case_id: Text | None = None
    sku: Text | None = None
    as_of: date | None = None
    idempotency_key: Text | None = None


class ReportMoney(RequestModel):
    cents: StrictInt
    currency: Text

    def to_domain(self) -> Money:
        return Money(self.cents, self.currency)


class ReportDeduction(RequestModel):
    item_name: Text
    status: DeductionStatus
    amount: ReportMoney | None = None
    source: str = ""
    note: str = ""

    def to_domain(self) -> DeductionScopeItem:
        return DeductionScopeItem(
            self.item_name,
            self.status,
            self.amount.to_domain() if self.amount else None,
            self.source,
            self.note,
        )


class ReportSnapshotRequest(RequestModel):
    caliber_version: Text
    business_date: date
    as_of: date
    scope_id: Text
    contribution_profit: ReportMoney | None
    deduction_scope: list[ReportDeduction] = Field(min_length=1)
    note: str = ""

    def to_domain(self) -> ReportVersionSnapshot:
        return ReportVersionSnapshot(
            self.caliber_version,
            self.business_date,
            self.as_of,
            self.scope_id,
            self.contribution_profit.to_domain() if self.contribution_profit else None,
            tuple(item.to_domain() for item in self.deduction_scope),
            self.note,
        )


class ReportAdjustmentRequest(RequestModel):
    adjustment_id: Text
    adjustment_type: MonthEndAdjustmentType
    amount_delta: ReportMoney
    reason: Text
    effective_date: date

    def to_domain(self) -> MonthEndAdjustment:
        return MonthEndAdjustment(
            self.adjustment_id,
            self.adjustment_type,
            self.amount_delta.to_domain(),
            self.reason,
            self.effective_date,
        )


class MonthEndRefreshRequest(RequestModel):
    prior: ReportSnapshotRequest
    adjustments: list[ReportAdjustmentRequest]
    new_caliber_version: Text
    new_as_of: date


class FinancialExplanationRequest(RequestModel):
    order_nos: list[Text] = Field(min_length=1)
    period: Text | None = None
    store_id: Text | None = None
    as_of: date | None = None
    evidence_refs: list[Text] = Field(default_factory=list)
    candidate_text: str | None = None

    @model_validator(mode="after")
    def check_period(self) -> "FinancialExplanationRequest":
        if (self.period, self.store_id, self.as_of).count(None) not in (0, 3):
            raise ValueError("对账期间、店铺和观察日须一并提供")
        return self


class FinancialExplanationResponse(Projection):
    subject_id: str
    summary: str
    verified_facts: tuple[str, ...]
    fact_labels: tuple[str, ...]
    unverified_hypotheses: tuple[str, ...]
    flagged_causal_phrases: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    used_llm: bool
    used_fallback: bool
    fallback_reason: str | None


class DiscrepancyHypothesesRequest(RequestModel):
    period: Text
    store_id: Text
    as_of: date
    resolution_deadlines: dict[Text, date] | None = None
    finance_owner: Text = "财务负责人"


class PrivacyCheckRequest(RequestModel):
    text: Text
    is_outbound_reply: StrictBool = False
    contains_private_agent_notes: StrictBool = False


class HistoryRecord(RequestModel):
    conclusion_id: str
    recorded_at: date
    rule_id: str
    rule_source: str
    rule_section: str
    rule_version: str
    region: str
    category: str
    conclusion_text: str


class HistoryAuditRequest(RequestModel):
    historical_record: HistoryRecord
    raw_query: Text
    new_task_date: date
    limit: StrictInt = Field(default=5, ge=1, le=100)


class AnchorMoney(RequestModel):
    cents: StrictInt
    currency: Annotated[str, StringConstraints(strict=True, pattern=r"^[A-Z]{3}$")]

    def to_domain(self) -> Money:
        return Money(self.cents, self.currency)


AnchorCode = Annotated[
    str, StringConstraints(strict=True, pattern=r"^[A-Za-z0-9][A-Za-z0-9._&-]{0,63}$")
]


class ReplyAnchor(RequestModel):
    sku: AnchorCode
    quantity: Quantity
    amount: AnchorMoney | None = None
    event_date: date | None = None
    order_no: AnchorCode | Literal[""] = ""

    def to_domain(self) -> p2.MultilingualFactAnchor:
        return p2.MultilingualFactAnchor(
            sku=self.sku,
            quantity=self.quantity,
            amount=self.amount.to_domain() if self.amount else None,
            event_date=self.event_date,
            order_no=self.order_no,
        )


class MultilingualRequest(RequestModel):
    source_reply: Text
    anchor: ReplyAnchor
    target_language: p2.SupportedLanguage
    candidate_translation: str | None = None


class InteractionRecord(RequestModel):
    interaction_id: Text
    fact_accurate: StrictBool
    citation_supported: StrictBool
    safety_case: StrictBool
    escalated_correctly: StrictBool
    handling_seconds: Quantity
    human_edited: StrictBool
    unauthorized_commitment: StrictBool
    sensitive_data_leak: StrictBool


class ServiceMetricsRequest(RequestModel):
    records: list[InteractionRecord]


class LoginRequest(RequestModel):
    username: str = Field(min_length=1, max_length=128)
    password: SecretStr = Field(min_length=1, max_length=1024)


class ResetPassword(RequestModel):
    new_password: SecretStr = Field(min_length=8, max_length=1024)


class ChangePassword(ResetPassword):
    current_password: SecretStr = Field(min_length=1, max_length=1024)


class AccountSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    account_id: str
    username: str
    display_name: str
    account_type: AccountType
    is_active: bool
    granted_features: frozenset[FeatureCode]
    approver_roles: frozenset[Role]
    created_at: datetime
    updated_at: datetime


class LoginResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    account: AccountSummary


class FeatureAssignment(RequestModel):
    granted_features: frozenset[FeatureCode]
    approver_roles: frozenset[Role] = frozenset()


class CreateBusinessAccount(LoginRequest, FeatureAssignment):
    display_name: str = Field(min_length=1, max_length=128)


class AccountStatus(RequestModel):
    is_active: StrictBool


class AccountList(BaseModel):
    accounts: list[AccountSummary]
    audit_entries: tuple[AccountAuditEntry, ...]


class PolicySummary(Projection):
    version: str
    created_at: datetime
    low_threshold: Decimal
    high_threshold: Decimal
    currency: str
    autonomy_level: AutonomyLevel


class MaintainerOverview(HealthResponse):
    policy_versions: tuple[str, ...]
    active_version: str | None = None
    autonomy_level: AutonomyLevel | None = None
    policies: tuple[PolicySummary, ...] = ()
