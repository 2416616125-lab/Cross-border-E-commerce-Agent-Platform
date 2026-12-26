from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum

from jun_commerce.domain.shared.control_plane import Role
from jun_commerce.domain.shared.evidence import Confidence, StopReason
from jun_commerce.domain.shared.money import Money


def _required(*values: str) -> None:
    if any(not isinstance(v, str) or not v.strip() for v in values):
        raise ValueError("必填字段不能为空")


def _integer(value: int, minimum: int | None = 0) -> None:
    if type(value) is not int or (minimum is not None and value < minimum):
        raise ValueError("整数类型或范围错误")


def _amount(value: Money | None) -> None:
    if value is not None and not isinstance(value, Money):
        raise ValueError("退款金额必须使用 Money")


class RMAStage(str, Enum):  # noqa: UP042
    REQUESTED = "requested"
    AUTHORIZED = "authorized"
    RECEIVED = "received"
    INSPECTED = "inspected"
    DISPOSED = "disposed"


class RuleStatus(str, Enum):  # noqa: UP042
    PUBLISHED = "published"
    DRAFT = "draft"
    WITHDRAWN = "withdrawn"


class MatchChannel(str, Enum):  # noqa: UP042
    EXACT_IDENTIFIER = "exact_identifier"
    SEMANTIC = "semantic"
    HYBRID = "hybrid"


class ServiceIntent(str, Enum):  # noqa: UP042
    SAFETY_TRIAGE = "safety_triage"
    RMA_RETURN_RATE = "rma_return_rate"
    POLICY_SEARCH = "policy_search"
    DRAFT_VERIFICATION = "draft_verification"
    PRODUCT = "product"
    ORDER = "order"
    LOGISTICS = "logistics"
    AFTER_SALES = "after_sales"
    PROMOTION = "promotion"
    COMPLAINT = "complaint"
    GENERAL_SERVICE = "general_service"


class ServiceTopic(str, Enum):  # noqa: UP042
    REFUND_PROGRESS = "refund_progress"
    REFUND_AMOUNT = "refund_amount"
    REFUND_APPLICATION = "refund_application"
    COMPENSATION_REQUEST = "compensation_request"
    RETURN_POLICY = "return_policy"
    DELIVERY = "delivery"
    PRODUCT_USAGE = "product_usage"
    ORDER_INQUIRY = "order_inquiry"


class ServiceRoute(str, Enum):  # noqa: UP042
    KNOWLEDGE = "knowledge"
    SAFETY = "safety"
    CLARIFY = "clarify"
    REFUND = "refund_verification"
    COMPENSATION = "compensation_review"
    PRIVACY = "privacy_review"


class ThreeCTriageCategory(str, Enum):  # noqa: UP042
    COMPATIBILITY = "compatibility"
    MALFUNCTION = "malfunction"
    SAFETY = "safety"


@dataclass(frozen=True)
class RMARecord:
    rma_id: str
    order_no: str
    return_no: str
    stage: RMAStage
    sku: str
    requested_qty: int
    received_qty: int
    restock_qty: int
    refund_amount: Money | None = None
    refund_executed: bool = False
    ticket_closed: bool = False
    inspection_record: str = ""

    def __post_init__(self) -> None:
        _required(self.rma_id, self.order_no, self.return_no, self.sku)
        if not isinstance(self.stage, RMAStage):
            raise ValueError("非法 RMA 阶段")
        for qty in (self.requested_qty, self.received_qty, self.restock_qty):
            _integer(qty)
        _amount(self.refund_amount)
        if type(self.refund_executed) is not bool or type(self.ticket_closed) is not bool:
            raise ValueError("执行和关闭标记必须为布尔值")


@dataclass(frozen=True)
class AfterSalesMetric:
    name: str
    value: int | Money | None
    source_fact: str
    does_not_mean: str

    def __post_init__(self) -> None:
        if self.value is not None and not isinstance(self.value, Money):
            _integer(self.value)


@dataclass(frozen=True)
class AfterSalesFourNumbers:
    return_requests: int
    received_returns: int
    refund_amount: Money | None
    closed_tickets: int
    metrics: tuple[AfterSalesMetric, ...]
    missing_refund_amount_count: int = 0
    refund_total_incomplete: bool = False

    def __post_init__(self) -> None:
        _integer(self.missing_refund_amount_count)
        for count in (self.return_requests, self.received_returns, self.closed_tickets):
            _integer(count)
        _amount(self.refund_amount)


@dataclass(frozen=True)
class ReturnRateResult:
    label: str
    returned_qty: int
    fulfilled_qty: int | None
    return_rate: Decimal | None
    return_rate_display: str
    confidence: Confidence
    quality_defect_concluded: bool = False
    low_sample_warning: str | None = None
    window_label: str = ""

    def __post_init__(self) -> None:
        _integer(self.returned_qty)
        if self.fulfilled_qty is not None:
            _integer(self.fulfilled_qty, None)
        if self.return_rate is not None and (
            not isinstance(self.return_rate, Decimal) or not self.return_rate.is_finite()
        ):
            raise ValueError("退货率必须是有限 Decimal")


@dataclass(frozen=True)
class RuleConstraint:
    action: str
    constraint_type: str
    normalized_value: Decimal
    unit: str
    evidence_quote: str

    def __post_init__(self) -> None:
        _required(self.action, self.constraint_type, self.unit, self.evidence_quote)
        value = self.normalized_value
        if not isinstance(value, Decimal) or not value.is_finite() or value < 0:
            raise ValueError("约束值必须是有限非负 Decimal")


@dataclass(frozen=True)
class KnowledgeRule:
    rule_id: str
    source: str
    section: str
    title: str
    text: str
    version: str
    status: RuleStatus | None
    effective_from: date | None
    effective_to: date | None
    region: str
    category: str
    allowed_roles: frozenset[Role]
    sha256: str
    parent_section: str = ""
    chunk_index: int = 0
    needs_review: bool = False
    date_expression_note: str = ""
    constraints: tuple[RuleConstraint, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.constraints, tuple) or not all(
            isinstance(c, RuleConstraint) for c in self.constraints
        ):
            raise ValueError("非法规则约束")
        _required(
            self.rule_id,
            self.source,
            self.section,
            self.title,
            self.text,
            self.version,
            self.sha256,
        )
        if self.status is not None and not isinstance(self.status, RuleStatus):
            raise ValueError("非法规则状态")
        if not isinstance(self.allowed_roles, frozenset) or any(
            not isinstance(r, Role) for r in self.allowed_roles
        ):
            raise ValueError("非法角色集合")
        if type(self.needs_review) is not bool:
            raise ValueError("复核标记必须为布尔值")
        _integer(self.chunk_index)


@dataclass(frozen=True)
class RewrittenQuery:
    raw_query: str
    semantic_query: str
    exact_identifiers: tuple[str, ...]
    rewrite_method: str
    stripped_injection_noise: bool = False


@dataclass(frozen=True)
class SearchQuery:
    raw_query: str
    semantic_query: str
    exact_identifiers: tuple[str, ...]
    as_of: date
    region: str | None = None
    category: str | None = None
    limit: int = 5

    def __post_init__(self) -> None:
        _integer(self.limit, 1)


@dataclass(frozen=True)
class SearchHit:
    rule: KnowledgeRule
    score: Decimal
    match_channel: MatchChannel
    rerank_score: Decimal | None = None
    score_note: str = "score 仅代表相关性，不代表答案正确率"

    def __post_init__(self) -> None:
        scores = (self.score,) if self.rerank_score is None else (self.score, self.rerank_score)
        for score in scores:
            if not isinstance(score, Decimal) or not score.is_finite():
                raise ValueError("相关性必须是有限 Decimal")


@dataclass(frozen=True)
class RetrievalTrace:
    rewritten_query: RewrittenQuery
    exact_candidate_ids: tuple[str, ...]
    semantic_candidate_ids: tuple[str, ...]
    filtered_out_rule_ids: tuple[str, ...]
    hits: tuple[SearchHit, ...]
    reranker_used: str = ""
    hop_count: int = 1
    sub_queries: tuple[str, ...] = ()
    rule_conflicts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _integer(self.hop_count, 1)


@dataclass(frozen=True)
class ParsedServiceIntent:
    intent: ServiceIntent
    extracted_order_no: str | None = None
    extracted_model: str | None = None
    extracted_region: str | None = None
    extracted_category: str | None = None
    exact_identifiers: tuple[str, ...] = ()
    used_fallback: bool = False
    secondary_intents: tuple[ServiceTopic, ...] = ()


@dataclass(frozen=True)
class CitationClaim:
    claim_text: str
    source: str
    section: str
    quoted_text: str


@dataclass(frozen=True)
class CitationVerificationResult:
    passed: bool
    exists_in_hits: bool
    supported_by_text: bool
    reason: str
    matched_rule_id: str | None = None


@dataclass(frozen=True)
class CommitmentCheckResult:
    compliant: bool
    action: str
    violations: tuple[str, ...]
    rewrite_suggestions: tuple[str, ...]


@dataclass(frozen=True)
class PromptInjectionAssessment:
    isolated_text: str
    injection_detected: bool
    matched_signals: tuple[str, ...]
    privileges_elevated: bool = False

    def __post_init__(self) -> None:
        if self.privileges_elevated is not False:
            raise ValueError("客户文本不得提升权限")


@dataclass(frozen=True)
class SafetyEscalationTicket:
    category: ThreeCTriageCategory
    escalated: bool
    stop_reason: StopReason | None
    owner_role: Role
    model: str
    batch: str
    region: str
    usage_context: str
    matched_signals: tuple[str, ...]
    prohibited_actions: tuple[str, ...]
    next_steps: str


@dataclass(frozen=True)
class ServiceWorkflowState:
    session_id: str
    conversation_history: tuple[str, ...]
    raw_customer_message: str
    as_of: date
    region: str | None = None
    category: str | None = None
    order_no: str | None = None
    isolated_message: str = ""
    injection_assessment: PromptInjectionAssessment | None = None
    safety_escalation: SafetyEscalationTicket | None = None
    parsed_intent: ParsedServiceIntent | None = None
    rewritten_query: RewrittenQuery | None = None
    retrieval_trace: RetrievalTrace | None = None
    draft_text: str = ""
    citation_results: tuple[CitationVerificationResult, ...] = ()
    commitment_result: CommitmentCheckResult | None = None
    handoff_required: bool = False
    handoff_reason: str | None = None
    route: ServiceRoute = ServiceRoute.KNOWLEDGE
    next_action: str = "retrieve_rules"
    return_no: str | None = None
