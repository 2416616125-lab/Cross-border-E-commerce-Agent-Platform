from datetime import date, datetime
from decimal import Decimal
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
from jun_commerce.domain.product_research.models import Marketplace
from jun_commerce.domain.profit_reconciliation.models import DeductionScopeItem, DeductionStatus
from jun_commerce.domain.profit_reconciliation.p2_governance import (
    MonthEndAdjustment,
    MonthEndAdjustmentType,
    ReportVersionSnapshot,
)
from jun_commerce.domain.service_compliance import p2_governance as p2
from jun_commerce.domain.service_compliance.p1_workflows import ReturnSliceDimension
from jun_commerce.domain.service_compliance.privacy import analyze_privacy
from jun_commerce.domain.shared import ApprovalState, Money, StopReason
from jun_commerce.domain.shared.accounts import AccountAuditEntry, AccountType, FeatureCode
from jun_commerce.domain.shared.control_plane import (
    ActionLedgerRecord,
    ActionType,
    AutonomyLevel,
    PolicyOutcome,
    RiskLevel,
    Role,
)
from jun_commerce.domain.shared.tools import ToolDescriptor
from jun_commerce.domain.supply_chain.models import ArrivalTracking, CheckpointStatus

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


class ProductResearchChatRequest(RequestModel):
    query: Text = Field(validation_alias=AliasChoices("query", "user_input", "message"))


class ProductResearchChatResponse(BaseModel):
    intent: str
    mode: str
    answer: str
    tool_result: dict[str, object] | None = None
    early_stop_reason: str | None
    pipeline_stages: list[str]
    pipeline_stage_results: list[dict[str, object]] = Field(default_factory=list)
    report_markdown: str


class ProductResearchPipelineRequest(RequestModel):
    keyword: Text
    marketplace: Marketplace = Marketplace.US
    timeframe: Text | None = None
    additional_params: dict[str, str] = Field(default_factory=dict)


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


class ApprovalDecisionRequest(RequestModel):
    claimed_role: object = Field(default=None, exclude=True)
    decision: Literal["approve", "reject"]
    reason: str = ""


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
    suggested_qty: int | None
    stop_reason: str | None
    requires_approval: bool


class LedgerEntry(BaseModel):
    record_id: str
    policy_version: str
    action_type: str
    decision: str


class ProfitBridgeRequest(RequestModel):
    order_no: Text = "P1"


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
    note: str | None


class ProfitBridgeResponse(Projection):
    order_no: str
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


class FunnelGroup(Projection):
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


class BlockedRecord(Projection):
    fact_id: str
    stop_reason: str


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


class AdsInventoryCardRequest(AdsFunnelRequest):
    sku: Text
    available_inventory: int = Field(strict=True, ge=0)
    cover_days: Rate
    restock_eta_days: Days
    scale_up_requested: StrictBool = True


BrandSplitResponse = BrandSplitReport


class AdsBrandSplitRequest(AdsFunnelRequest):
    brand_terms: tuple[Text, ...] = Field(min_length=1)


class AdsReviewPolicy(RequestModel):
    policy_version: Text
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


class AdsModeRequest(AdsFunnelRequest):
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
    fulfilled_by_slice: dict[Text, Quantity | None]
    window_label: Text
    min_fulfilled_sample: SampleSize = 30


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
    register: PolicyRegistration | None = None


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


class AuditDashboardResponse(BaseModel):
    total_count: int
    records: tuple[ActionLedgerRecord, ...]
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


class MaintainerOverview(HealthResponse):
    policy_versions: tuple[str, ...]
