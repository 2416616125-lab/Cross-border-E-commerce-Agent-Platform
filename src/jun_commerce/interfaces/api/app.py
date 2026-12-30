import asyncio
import html
import json
import logging
from collections import Counter
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import ExitStack, asynccontextmanager
from copy import copy
from dataclasses import fields, is_dataclass, replace
from datetime import date
from decimal import Decimal
from enum import Enum
from threading import Lock, RLock
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import Field

from jun_commerce.application import ServiceComplianceGraphRunner, ServiceComplianceService
from jun_commerce.application.ads_operations_service import ExperimentSubmission
from jun_commerce.application.operations.statements import SoDViolationError
from jun_commerce.application.procurement_v2_service import UnknownProcurementScenarioError
from jun_commerce.application.product_research_service import ProductResearchService
from jun_commerce.application.profit_reconciliation_service import ReconciliationReport
from jun_commerce.application.research_history import RecordPage, SessionOnlyError, Snapshot
from jun_commerce.application.service_cases import (
    Case,
    CaseAction,
    CaseConflictError,
    CaseLink,
    CasePage,
    CaseQuery,
    CaseSummary,
    ChatTurn,
    MissingCaseError,
    canonical_rma_effect_key,
)
from jun_commerce.application.service_compliance_service import _display_rule
from jun_commerce.config import Settings, get_settings
from jun_commerce.domain.ads_operations import (
    AdDimension,
    BrandSplitReport,
    BreakevenBudgetEstimate,
    BusinessModelConstraints,
    BusinessModelDecision,
    DataQualityAuditReport,
    DrilldownResult,
    FunnelAggregationResult,
    InventoryAdsDecisionCard,
    ProfitScopeNote,
    SearchTermReviewItem,
    SearchTermReviewPolicy,
    aggregate_single_group,
)
from jun_commerce.domain.product_research.models import (
    PIPELINE_STAGE_ORDER,
    PipelineRunResult,
    PipelineStage,
    ToolResult,
)
from jun_commerce.domain.profit_reconciliation import (
    CaliberSummary,
    FeeDisputeInput,
    ProfitBridgeResult,
    RefundCostReversalInput,
    RefundCostReversalResult,
    compute_multi_sku_contribution,
)
from jun_commerce.domain.profit_reconciliation.p2_governance import (
    EvidenceBackedHypothesisPack,
    MonthEndRefreshResult,
)
from jun_commerce.domain.service_compliance import p1_workflows as p1
from jun_commerce.domain.service_compliance import p2_governance as p2
from jun_commerce.domain.service_compliance.commitment_policy import classify_refund_order_status
from jun_commerce.domain.service_compliance.models import KnowledgeRule, RMARecord
from jun_commerce.domain.service_compliance.ports import ApiKeyRoleResolverPort
from jun_commerce.domain.service_compliance.privacy import analyze_privacy
from jun_commerce.domain.shared import Money
from jun_commerce.domain.shared.accounts import (
    Account,
    AccountAlreadyExistsError,
    AccountNotFoundError,
    AccountStorageError,
    AccountType,
    AuthenticationError,
    FeatureCode,
    LoginThrottledError,
    derive_service_role,
    derive_supply_chain_role,
    require_account_type,
    require_feature,
)
from jun_commerce.domain.shared.control_plane import (
    ActionIntent,
    ActionType,
    ApprovalState,
    AutonomyLevel,
    InvalidStateTransitionError,
    PermissionDenied,
    PolicyNotFoundError,
    PolicyOutcome,
    PolicyReplayResult,
    PolicyVersion,
    RBACGuard,
    Role,
    UnauthorizedApproverError,
)
from jun_commerce.domain.shared.ports import LLMMessage, LLMPort, LLMResponse
from jun_commerce.domain.supply_chain import (
    DecisionExplanation,
    PurchaseOrderStateError,
)
from jun_commerce.domain.supply_chain.models import ApprovalRoute, OpenPurchase
from jun_commerce.infrastructure.knowledge import (
    InMemoryApiKeyRoleResolver,
    LocalHybridKnowledgeStore,
)
from jun_commerce.infrastructure.llm import OpenAICompatibleLLMAdapter
from jun_commerce.infrastructure.repositories.accounts_postgres import (
    assert_no_active_demo_accounts,
)
from jun_commerce.infrastructure.repositories.research_history import (
    InMemoryResearchHistoryStore,
    ResearchHistoryConflictError,
    ResearchHistoryStore,
    build_research_history_store,
)
from jun_commerce.infrastructure.repositories.runtime_config import (
    InMemoryRuntimeConfigStore,
    PostgresRuntimeConfigStore,
    RuntimeConfigStore,
)
from jun_commerce.infrastructure.repositories.service_cases import service_journal
from jun_commerce.infrastructure.repositories.service_compliance_golden import (
    load_service_p1_cases,
    load_service_p2_cases,
)
from jun_commerce.infrastructure.scrapers.http_scrapers import (
    ELASTIC_MAX_PAID_RESEARCH_REQUESTS,
    ResearchBudget,
    research_request,
    resolve_research_paid_limit,
)
from jun_commerce.logging import redact_pii

from . import LLM_PATHS
from . import schemas as s
from .admin_config import POLICIES as ADMIN_CONFIG_POLICIES
from .admin_config import apply_runtime_config, bind_admin_config
from .data_lab import POLICIES as DATA_LAB_POLICIES
from .data_lab import bind_data_lab, provisioned_role
from .deps import (
    DEFAULT_ADS_CASE,
    AdsScenario,
    AppContainer,
    ConcurrencyLimitExceeded,
    SupplyScenario,
    build_default_container,
    build_workbench_container,
    runtime_accounts,
    stage_listener,
    validate_workbench_erp_settings,
)
from .operations import POLICIES as OPERATIONS_POLICIES
from .operations import _scope as operations_scope
from .operations import bind_operations, journal, record_rma_refund_linkage, resolve_rma_order_store
from .purchase_plans import POLICIES as PLAN_POLICIES
from .purchase_plans import bind_purchase_plans, plan_service
from .research_handoff import POLICIES as RESEARCH_HANDOFF_POLICIES
from .research_handoff import bind_research_handoff
from .service_runtime import knowledge_rules, with_order_reader


class _ServiceIdentity(str):
    """Only created after bearer authentication. Plain header strings cannot match this type."""

    role: Role

    def __new__(cls, account: Account, role: Role) -> "_ServiceIdentity":
        identity = super().__new__(cls, f"account:{account.account_id}:{role.value}")
        identity.role = role
        return identity


class _ServiceResolver:
    def __init__(self, legacy: ApiKeyRoleResolverPort) -> None:
        self.legacy = legacy

    def resolve_role(self, api_key: str) -> Role:
        if isinstance(api_key, _ServiceIdentity):
            return api_key.role
        return self.legacy.resolve_role(api_key)


def _credential(
    request: Request, key: Annotated[str | None, Header(alias="X-API-Key")] = None
) -> str | None:
    credential: str | None = getattr(request.state, "credential", key)
    return credential


KeyHeader = Annotated[str | None, Depends(_credential)]


def _bearer(request: Request) -> str:
    headers = request.headers.getlist("authorization")
    if len(headers) == 1:
        scheme, _, token = headers[0].partition(" ")
        if scheme.lower() == "bearer" and token and not any(ch.isspace() for ch in token):
            return token
    raise AuthenticationError


def _actor(request: Request) -> Account:
    account: Account = request.state.account
    return account


_ROUTE_POLICIES = {
    **PLAN_POLICIES,
    **ADMIN_CONFIG_POLICIES,
    **DATA_LAB_POLICIES,
    **RESEARCH_HANDOFF_POLICIES,
    **OPERATIONS_POLICIES,
    ("POST", "/api/v1/auth/login"): "public",
    ("POST", "/api/v1/auth/logout"): "auth",
    ("POST", "/api/v1/auth/change-password"): "auth",
    ("POST", "/api/v1/admin/accounts/{account_id}/password"): "admin",
    ("GET", "/api/v1/auth/me"): "auth",
    ("GET", "/api/v1/admin/accounts"): "admin",
    ("POST", "/api/v1/admin/accounts"): "admin",
    ("POST", "/api/v1/admin/accounts/{account_id}/features"): "admin",
    ("POST", "/api/v1/admin/accounts/{account_id}/status"): "admin",
    ("GET", "/api/v1/maintainer/overview"): "maintainer",
    ("GET", "/health"): "public",
    ("GET", "/api/v1/tools"): "public",
    ("POST", "/api/v1/product-research/history"): "research_history",
    ("POST", "/api/v1/product-research/history/search"): "research_history",
    ("GET", "/api/v1/product-research/history/{record_id}"): "research_history",
    ("POST", "/api/v1/product-research/chat"): "product-research",
    ("POST", "/api/v1/product-research/profit"): "product-research",
    ("POST", "/api/v1/product-research/pipeline/stream"): "product-research",
    ("POST", "/api/v1/supply-chain/autonomy"): "configure_policy",
    ("POST", "/api/v1/supply-chain/policies/rollback"): "configure_policy",
    ("POST", "/api/v1/supply-chain/policies/replay"): "replay",
    ("POST", "/api/v1/procurement/v2/plan"): "procurement_v2_plan",
    ("POST", "/api/v1/supply-chain/audit-dashboard"): "supply_chain_read",
    ("POST", "/api/v1/supply-chain/explain"): "supply_chain_read",
    ("POST", "/api/v1/supply-chain/runs"): "run",
    ("POST", "/api/v1/supply-chain/runs/{run_id}/resume"): "resume",
    ("GET", "/api/v1/approvals/pending-purchases"): "purchase_pending",
    ("POST", "/api/v1/approvals/{approval_id}/decide"): "approve",
    ("POST", "/api/v1/supply-chain/replenish"): "replenish",
    ("GET", "/api/v1/supply-chain/overview"): "supply_chain_read",
    ("GET", "/api/v1/audit/ledger"): "ledger",
    ("POST", "/api/v1/profit/month-end-refresh"): "profit",
    ("POST", "/api/v1/profit/explain"): "profit",
    ("POST", "/api/v1/profit/hypotheses"): "profit",
    ("POST", "/api/v1/profit/bridge"): "profit",
    ("POST", "/api/v1/profit/sku"): "profit",
    ("POST", "/api/v1/profit/preview"): "profit",
    ("POST", "/api/v1/profit/reconcile"): "profit",
    ("POST", "/api/v1/profit/refund-evidence"): "profit",
    ("POST", "/api/v1/profit/multi-sku"): "profit",
    ("POST", "/api/v1/profit/sensitivity"): "profit",
    ("POST", "/api/v1/profit/dispute"): "profit",
    ("POST", "/api/v1/ads/funnel"): "ads",
    ("POST", "/api/v1/ads/drilldown"): "ads",
    ("POST", "/api/v1/ads/diagnose"): "ads",
    ("POST", "/api/v1/ads/mode-decision"): "ads",
    ("POST", "/api/v1/ads/breakeven"): "ads",
    ("POST", "/api/v1/ads/inventory-card"): "ads",
    ("POST", "/api/v1/ads/brand-split"): "ads",
    ("POST", "/api/v1/ads/search-term-review"): "ads",
    ("POST", "/api/v1/ads/data-quality"): "ads",
    ("POST", "/api/v1/ads/experiments"): "ads",
    ("POST", "/api/v1/ads/experiments/preview"): "ads",
    ("GET", "/api/v1/service/knowledge/rules"): "knowledge_read",
    ("POST", "/api/v1/service/knowledge/rules/get"): "knowledge_read",
    ("POST", "/api/v1/service/knowledge/rules/upsert"): "knowledge_write",
    ("POST", "/api/v1/service/knowledge/rules/delete"): "knowledge_write",
    ("GET", "/api/v1/service/cases"): "service_cases",
    ("POST", "/api/v1/service/cases/search"): "service_cases",
    ("GET", "/api/v1/service/cases/{case_id}/links"): "service_cases",
    ("GET", "/api/v1/service/cases/{case_id}"): "service_cases",
    ("POST", "/api/v1/service/cases"): "service_cases",
    ("POST", "/api/v1/service/conversations/turn"): "service_cases",
    ("POST", "/api/v1/service/returns/root-cause"): "service",
    ("POST", "/api/v1/service/draft"): "service",
    ("POST", "/api/v1/service/apparel-sizing"): "service",
    ("POST", "/api/v1/service/compliance-precheck"): "compliance",
    ("POST", "/api/v1/service/privacy-check"): "service",
    ("POST", "/api/v1/service/history-audit"): "compliance",
    ("POST", "/api/v1/service/multilingual"): "service",
    ("POST", "/api/v1/service/metrics"): "compliance",
    ("POST", "/api/v1/service/inquiry"): "service",
    ("POST", "/data-lab/knowledge/search"): "service",
}

_LEGACY_ROLES = {
    "procurement_v2_plan": {Role.PLANNER, Role.ADMIN},
    "product-research": {Role.PLANNER, Role.BUYER, Role.ADS_OPERATOR, Role.FINANCE, Role.ADMIN},
    "knowledge_read": {Role.CS_AGENT, Role.ADMIN, Role.SAFETY_OFFICER},
    "knowledge_write": {Role.ADMIN, Role.SAFETY_OFFICER},
    "profit": {Role.FINANCE, Role.APPROVER_FINANCE, Role.ADMIN},
    "ads": {Role.ADS_OPERATOR, Role.PLANNER, Role.ADMIN},
}


def _authorize_legacy(role: Role, policy: str) -> None:
    if policy in {"supply_chain_read", "replay"}:
        RBACGuard.require(role, "supply_chain_read")
    elif policy == "run":
        RBACGuard.require_supply_chain_run(role)
    elif policy in {"configure_policy", "resume", "approve"}:
        RBACGuard.require(role, policy)
    elif role not in _LEGACY_ROLES.get(policy, set()):
        raise PermissionDenied("Unassigned endpoint")


def _authorize_business(
    account: Account,
    policy: str,
    request: Request,
    c: AppContainer,
    sync_purchases: Callable[[], None],
) -> str | None:
    if policy == "research_handoff":
        require_account_type(account, AccountType.BUSINESS)
        require_feature(account, FeatureCode.RESEARCH_USE)
        if account.granted_features.isdisjoint(
            {FeatureCode.SUPPLY_CHAIN_PLAN, FeatureCode.SUPPLY_CHAIN_BUY}
        ):
            raise PermissionDenied("research_handoff")
    elif policy in {"product-research", "research_history"}:
        require_feature(account, FeatureCode.RESEARCH_USE)
    elif policy == "operations":
        require_account_type(account, AccountType.BUSINESS)
        if account.granted_features.isdisjoint(
            {FeatureCode.PROFIT_RECONCILE, FeatureCode.ADS_OPERATE, FeatureCode.MANAGEMENT_VIEW}
        ):
            raise PermissionDenied("operations")
    elif policy == "profit":
        require_feature(account, FeatureCode.PROFIT_RECONCILE)
    elif policy == "ads":
        require_feature(account, FeatureCode.ADS_OPERATE)
        return Role.ADS_OPERATOR
    elif policy in {"configure_policy", "replay"}:
        require_account_type(account, AccountType.MAINTAINER)
        return Role.ADMIN
    elif policy == "procurement_v2_plan":
        require_feature(account, FeatureCode.SUPPLY_CHAIN_PLAN)
        return Role.PLANNER
    elif policy in {"erp_reload", "supplier_read", "supplier_write"}:
        if account.account_type in {AccountType.ADMIN, AccountType.MAINTAINER}:
            return Role.ADMIN
        if policy == "erp_reload":
            raise PermissionDenied("ERP maintenance")
        return derive_supply_chain_role(
            account, for_approval=policy == "supplier_write" or bool(account.approver_roles)
        )
    elif policy == "ledger":
        require_account_type(account, AccountType.MAINTAINER)
    elif policy in {"plan_read", "plan_write"}:
        role = derive_supply_chain_role(account)
        if policy == "plan_write":
            RBACGuard.require_supply_chain_run(role)
        return role
    elif policy == "supply_chain_read":
        require_feature(account, FeatureCode.SUPPLY_CHAIN_VIEW)
        return Role.VIEWER
    elif policy in {"run", "resume", "replenish"}:
        role = derive_supply_chain_role(account, for_resume=policy == "resume")
        RBACGuard.require(role, "resume" if policy == "resume" else "run")
        return role
    elif policy == "purchase_pending":
        derive_supply_chain_role(account, for_approval=True)
    elif policy == "approve":
        derive_supply_chain_role(account, for_approval=True)
        sync_purchases()
        try:
            c.control_plane.get_approval(request.path_params["approval_id"])
        except KeyError as exc:
            raise HTTPException(404, "Unknown approval") from exc
        return None
    elif policy in {"knowledge_read", "knowledge_write"}:
        role = (
            Role.ADMIN
            if account.account_type is AccountType.ADMIN
            else derive_service_role(account)
        )
        _authorize_legacy(role, policy)
        return role
    elif policy in {"service", "compliance", "service_cases"}:
        if policy == "compliance":
            require_feature(account, FeatureCode.SERVICE_SAFETY_COMPLIANCE)
            return _ServiceIdentity(account, derive_service_role(account))
        return _ServiceIdentity(account, derive_service_role(account, for_support=True))
    else:
        raise PermissionDenied("Unassigned endpoint")
    return None


def _json_value(value: object) -> object:
    if isinstance(value, Enum):
        return _json_value(value.value)
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(_json_value(k)): _json_value(v) for k, v in value.items()}
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _json_value(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(map(_json_value, value), key=lambda item: json.dumps(item, sort_keys=True))
    return value


def _stage_detail(stage: PipelineStage, result: ToolResult[object] | None) -> dict[str, object]:
    if result is None:
        return {"stage": stage.value, "status": "skipped", "error": None, "data": None}
    failed = (
        result.error is not None
        or getattr(result.data, "failed", False)
        or (isinstance(result.data, Mapping) and result.data.get("failed"))
    )
    return {
        "stage": stage.value,
        "status": "failed" if failed else "completed",
        "error": result.error,
        "data": _json_value(result.data),
        "source": result.source,
        "confidence": result.confidence.value,
        "updated_at": result.updated_at.isoformat(),
        "cached": result.cached,
        "partial_failure": result.partial_failure,
        "evidence": result.evidence,
    }


def _stage_results(run: PipelineRunResult) -> list[dict[str, object]]:
    return [_stage_detail(stage, run.stage_results.get(stage)) for stage in PIPELINE_STAGE_ORDER]


def _redact_isolated(message: str) -> str:
    start, end = "<untrusted_customer_text>", "</untrusted_customer_text>"
    content = message.removeprefix(start).removesuffix(end)
    masked = html.escape(redact_pii(html.unescape(content)))
    return f"{start}{masked}{end}"


def _event(name: str, **data: object) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class _ResearchCall:
    """Keep customer choices and counters local to one chat or SSE request."""

    def __init__(
        self,
        service: ProductResearchService,
        settings: Settings,
        options: s.ResearchOptions,
        server_limit: int | None = None,
    ) -> None:
        self.mode = settings.research_data_mode
        self.limit = (
            max(
                0,
                min(
                    options.paid_request_limit,
                    resolve_research_paid_limit(settings) if server_limit is None else server_limit,
                    ELASTIC_MAX_PAID_RESEARCH_REQUESTS,
                ),
            )
            if self.mode == "http"
            else 0
        )
        self.provider = settings.llm_provider if options.use_llm else "stub"
        self.attempts = 0
        self.model: LLMPort | None = service.llm if self.provider != "stub" else None
        if isinstance(self.model, OpenAICompatibleLLMAdapter):
            # A timeout may already have been billed. Don't repeat a paid call silently.
            self.model = copy(self.model)
            self.model.max_retries = 0
        self.service = copy(service)
        self.service.llm = self if self.model else None

    def complete(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.3,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        assert self.model is not None
        self.attempts += 1
        return self.model.complete(messages, temperature=temperature, max_tokens=max_tokens)

    def usage(self, run: PipelineRunResult | None, budget: ResearchBudget) -> s.ResearchUsage:
        return s.ResearchUsage(
            research_data_mode=self.mode,
            direct_attempts=budget.direct_attempts,
            cache_hits=budget.cache_hits,
            paid_attempts=len(budget.attempts),
            paid_limit=budget.limit,
            paid_limited=budget.limited,
            paid_requests=[
                {"source": engine, "outcome": status}
                for engine, status in zip(budget.attempts, budget.outcomes, strict=True)
            ],
            llm_provider=self.provider if self.model else None,
            llm_attempts=self.attempts,
            report_source=run.report_source if run else None,
            report_reason=run.report_reason if run else "",
            narrative_summary=run.narrative_summary if run else "",
            narrative_action=run.narrative_action if run else "",
            report_fallback_used=bool(run and run.report_fallback_used),
        )


def _research_report(run: PipelineRunResult, usage: s.ResearchUsage) -> str:
    if run.report_fallback_used:
        return run.report_markdown
    lines = ["### 数据与生成方式", usage.report_reason]
    if usage.research_data_mode == "http":
        lines.append(
            f"直连采集 {usage.direct_attempts} 次 · 采集缓存 {usage.cache_hits} 次 · "
            f"付费接口请求 {usage.paid_attempts}/{usage.paid_limit} 次 · "
            f"模型调用 {usage.llm_attempts} 次"
        )
        if usage.llm_provider:
            lines.append(f"模型服务 · {usage.llm_provider}")
        if usage.paid_requests:
            labels = {
                "success": "有数据",
                "empty": "无可用数据",
                "failed": "失败",
                "pending": "未完成",
            }
            lines.extend(
                f"- {item['source']} · {labels[item['outcome']]}" for item in usage.paid_requests
            )
            lines.append("按请求尝试统计，实际扣费以服务商为准。")
        if usage.paid_limited:
            lines.append(
                "已达到上限，后续付费请求已拦截。"
                if usage.paid_limit
                else "未授权付费查询，已跳过付费数据源。"
            )
    else:
        lines.append("离线样本，仅供演练。")
    return run.report_markdown + "\n\n" + "\n\n".join(lines)


async def _stream(
    call: _ResearchCall,
    body: s.ProductResearchPipelineRequest,
) -> AsyncIterator[str]:
    loop = asyncio.get_running_loop()
    stages: asyncio.Queue[tuple[PipelineStage, ToolResult[object]] | None] = asyncio.Queue()
    params = body.additional_params.copy()
    if body.timeframe:
        params["timeframe"] = body.timeframe

    def emit(stage: PipelineStage, result: ToolResult[object]) -> None:
        loop.call_soon_threadsafe(stages.put_nowait, (stage, result))

    def frame(index: int, stage: PipelineStage, result: ToolResult[object] | None) -> str:
        if body.include_details:
            return _event("stage", index=index, **_stage_detail(stage, result))
        return _event("stage", index=index, stage=stage.value)

    def run() -> tuple[PipelineRunResult, ResearchBudget]:
        token = stage_listener.set(emit)
        try:
            with research_request(call.limit) as budget:
                result = call.service.run_full_pipeline(
                    body.keyword,
                    body.marketplace,
                    additional_params=params,
                    target_profit_margin=body.target_profit_margin,
                )
                return result, budget
        finally:
            stage_listener.reset(token)
            loop.call_soon_threadsafe(stages.put_nowait, None)

    task = asyncio.create_task(asyncio.to_thread(run))
    try:
        sent = 0
        while (completed := await stages.get()) is not None:
            sent += 1
            yield frame(sent, *completed)
        result, budget = await task
        # Injected services may only expose the completed run.
        for index, item in enumerate(result.executed_stages[sent:], sent + 1):
            yield frame(index, item, result.stage_results.get(item))
        stop = result.early_stop
        usage = call.usage(result, budget)
        yield _event(
            "complete",
            early_stop=stop is not None,
            early_stop_reason=stop.reason_code if stop else None,
            report_markdown=_research_report(result, usage),
            **usage.model_dump(),
        )
    except Exception:
        yield _event("error", detail="Research failed")
    finally:
        task.cancel()


class _StorePlanRequest(s.ProcurementV2PlanRequest):
    store_name: str | None = Field(default=None, min_length=1, max_length=128)


class _SaveHistory(s.RequestModel):
    snapshot: Snapshot
    kind: str
    status: str


class _SearchHistory(s.RequestModel):
    keyword: str = ""
    kind: str = ""
    market: str = ""
    number: int = 1
    page_size: int | None = Field(default=10, ge=1)


def create_app(
    container: AppContainer | None = None,
    *,
    knowledge_max_concurrent: int = 2,
    knowledge_queue_timeout_seconds: float = 5.0,
    research_from_env: bool = False,
) -> FastAPI:
    c = container or build_default_container(
        knowledge_max_concurrent=knowledge_max_concurrent,
        knowledge_queue_timeout_seconds=knowledge_queue_timeout_seconds,
    )
    c.settings = c.settings.model_copy(
        update={"research_max_paid_requests": resolve_research_paid_limit(c.settings)}
    )
    c.control_plane._bind_shared_lock(RLock())
    configured_service = bool(c.settings.service_api_key) or (
        container is not None
        and (
            c.settings.erp_mode != "stub"
            or c.settings.llm_provider != "stub"
            or c.settings.research_data_mode != "golden"
            or c.settings.service_knowledge_mode != "golden"
        )
    )
    if c.settings.erp_mode == "http" and c.erp_client is not None:
        c.api_key_resolver = InMemoryApiKeyRoleResolver({})
        c.service_compliance_service = replace(
            c.service_compliance_service, api_key_resolver=c.api_key_resolver
        )
    if not research_from_env:
        audience = "service" if configured_service else "embedded"
        c.bind_accounts(
            runtime_accounts(audience, disallow_demo_identities=True)
            if c.settings.erp_mode == "http"
            else runtime_accounts(audience)
        )
    demo_store = c.service_compliance_service.knowledge_store if container is None else None
    inquiry_cache: tuple[ServiceComplianceService, ServiceComplianceGraphRunner] | None = None
    inquiry_lock = Lock()
    # The standalone app opens its workbench database only inside the lifespan.
    history_store: ResearchHistoryStore = (
        InMemoryResearchHistoryStore() if research_from_env else build_research_history_store()
    )
    runtime_lock = RLock()
    purchases = plan_service(c, runtime_lock=runtime_lock, use_environment=not research_from_env)
    try:
        operations_db = journal(configured=not research_from_env)
    except BaseException:
        purchases.store.close()
        raise

    runtime_config_store: RuntimeConfigStore = InMemoryRuntimeConfigStore()

    lab_settings: Settings | None = None

    def lab_container() -> AppContainer:
        if lab_settings is None:
            return c
        scoped = copy(c)
        scoped.settings = lab_settings
        return scoped

    @asynccontextmanager
    async def lifespan(server: FastAPI) -> AsyncIterator[None]:
        nonlocal runtime_config_store, lab_settings
        nonlocal c, demo_store, inquiry_cache, purchases, operations_db, history_store
        if not research_from_env:
            yield
            return
        # Only the standalone workbench reads the environment. Never mutate the
        # offline container, including the graph's cached service and model.
        previous, previous_store = c, demo_store
        offline_history = history_store
        offline_purchases = purchases
        offline_operations_db = operations_db
        offline_config = runtime_config_store
        try:
            with ExitStack() as resources:
                configured = get_settings()
                validate_workbench_erp_settings(configured)
                accounts = runtime_accounts(
                    "workbench-erp" if configured.erp_mode == "http" else "workbench"
                )
                if configured.erp_mode == "http":
                    assert_no_active_demo_accounts(configured.required_database())
                history_store = build_research_history_store()
                c = build_workbench_container(
                    configured,
                    knowledge_max_concurrent=knowledge_max_concurrent,
                    knowledge_queue_timeout_seconds=knowledge_queue_timeout_seconds,
                )
                c.bind_accounts(accounts)
                # Service keys must not change the workbench purchase or account backends.
                lab_settings = c.settings.model_copy(
                    update=configured.model_dump(
                        include={"service_api_key", "service_admin_api_key", "database_url"}
                    )
                )
                c.settings = c.settings.model_copy(
                    update=configured.model_dump(
                        include={
                            "openai_api_key",
                            "deepseek_api_key",
                            "openai_base_url",
                            "deepseek_base_url",
                        }
                    )
                )
                if configured.database_url:
                    runtime_config_store = PostgresRuntimeConfigStore(
                        configured.database_url.get_secret_value()
                    )
                    try:
                        record = runtime_config_store.load()
                        if record.version:
                            apply_runtime_config(c, record.values)
                    except Exception:
                        raise RuntimeError("Runtime configuration unavailable") from None
                server.state.container = c
                purchases = plan_service(c, workbench=True, runtime_lock=runtime_lock)
                resources.callback(purchases.store.close)
                operations_db = journal(workbench=True)
                resources.callback(operations_db.close)
                demo_store = c.service_compliance_service.knowledge_store
                yield
        finally:
            inquiry_cache = None
            history_store = offline_history
            purchases = offline_purchases
            operations_db = offline_operations_db
            lab_settings = None
            runtime_config_store = offline_config
            c, demo_store = previous, previous_store
            server.state.container = c

    def check_research_input(*values: str) -> None:
        if c.settings.research_data_mode == "http" and any(
            not analyze_privacy(value).original_export_allowed for value in values
        ):
            raise HTTPException(422, "请移除个人信息后再调研")

    def active_customer_service() -> ServiceComplianceService:
        svc = with_order_reader(c.service_compliance_service)
        if isinstance(svc.api_key_resolver, _ServiceResolver):
            return svc
        return replace(svc, api_key_resolver=_ServiceResolver(svc.api_key_resolver))

    def active_inquiry_graph() -> ServiceComplianceGraphRunner:
        nonlocal inquiry_cache
        with inquiry_lock:
            svc = c.service_compliance_service
            if inquiry_cache is None or inquiry_cache[0] is not svc:
                inquiry_cache = (svc, ServiceComplianceGraphRunner(active_customer_service()))
            return inquiry_cache[1]

    async def route_policy(request: Request) -> tuple[str, bytes]:
        path: str = request.scope["route"].path
        policy = _ROUTE_POLICIES.get((request.method, path))
        if policy is None:
            raise PermissionDenied("Unassigned endpoint")
        return policy, await request.body() if policy == "configure_policy" else b""

    def authorize(
        request: Request, rule: Annotated[tuple[str, bytes], Depends(route_policy)]
    ) -> None:
        path: str = request.scope["route"].path
        policy, body = rule
        if research_from_env:
            # An ASGI host that skipped startup must not expose the placeholder services.
            _ = c.account_service
        if configured_service and (
            "authorization" in request.headers or path == "/api/v1/auth/login"
        ):
            raise AuthenticationError
        if policy == "public":
            return
        if research_from_env and (
            (policy == "product-research" and c.settings.research_data_mode == "http")
            or (path in LLM_PATHS and c.settings.llm_provider != "stub")
        ):
            # Keep paid collection and inference off legacy demo keys and remote clients.
            if "authorization" not in request.headers:
                raise AuthenticationError
            if not request.client or request.client.host not in {"127.0.0.1", "::1"}:
                raise PermissionDenied("Local workbench only")
        if policy in {"research_history", "research_handoff"}:
            if "x-api-key" in request.headers or "authorization" not in request.headers:
                raise AuthenticationError
            if request.query_params:
                raise HTTPException(422, "Invalid request")
        if policy == "data_lab":
            keys = request.headers.getlist("x-api-key")
            if len(keys) != 1:
                raise AuthenticationError
            lab = lab_container()
            if lab.settings.service_api_key or lab.settings.service_admin_api_key:
                provisioned = provisioned_role(lab, keys[0])
                if provisioned is None:
                    raise PermissionDenied("data_lab")
                role = provisioned
            else:
                role = active_customer_service().api_key_resolver.resolve_role(keys[0])
            if role not in {Role.CS_AGENT, Role.SAFETY_OFFICER, Role.ADMIN}:
                raise PermissionDenied("data_lab")
            request.state.credential = keys[0]
            request.state.data_lab_role = role
            return
        if policy in {"service_cases", "operations"} and "authorization" not in request.headers:
            raise AuthenticationError
        protected = policy in {"admin", "maintainer", "auth"}
        if not protected and "authorization" not in request.headers:
            if c.settings.erp_mode == "http" and (
                c.erp_client is not None or not c.settings.service_api_key
            ):
                raise AuthenticationError
            keys = request.headers.getlist("x-api-key")
            if len(keys) != 1:
                raise AuthenticationError
            if policy in {"service", "compliance"}:
                active_customer_service().api_key_resolver.resolve_role(keys[0])
                request.state.credential = keys[0]
            else:
                try:
                    role = c.api_key_resolver.resolve_role(keys[0])
                except PermissionDenied as exc:
                    raise AuthenticationError from exc
                if policy == "replenish":
                    # Keep the versioned denial audit without resolving a business scenario.
                    c.supply_chain_service.require_run(
                        role, ActionType.DRAFT, path, uuid4().hex, None
                    )
                else:
                    if policy == "configure_policy":
                        # Preserve schema errors for authenticated legacy configuration requests.
                        schema = (
                            s.AutonomyRequest
                            if path == "/api/v1/supply-chain/autonomy"
                            else s.PolicyRollbackRequest
                        )
                        schema.model_validate_json(body)
                    _authorize_legacy(role, policy)
                request.state.credential = role
            return
        account = c.account_service.authenticate_token(_bearer(request))
        request.state.account = account
        if policy == "admin":
            require_account_type(account, AccountType.ADMIN)
        elif policy == "maintainer":
            require_account_type(account, AccountType.MAINTAINER)
        elif not protected:
            request.state.credential = _authorize_business(
                account, policy, request, c, purchases.sync
            )

    api = FastAPI(
        title="粤衡跨境电商智荟工作台",
        dependencies=[Depends(authorize)],
        swagger_ui_oauth2_redirect_url=None,
        lifespan=lifespan,
    )
    api.state.container = c
    bind_purchase_plans(api, lambda: purchases)
    bind_research_handoff(api, lambda: purchases, lambda: c)
    bind_operations(api, lambda: c, lambda: operations_db)
    bind_admin_config(api, lambda: c, lambda: runtime_config_store, runtime_lock=runtime_lock)
    bind_data_lab(api, lab_container, active_customer_service, lambda: operations_db)

    @api.exception_handler(AccountStorageError)
    async def unavailable(request: Request, exc: AccountStorageError) -> JSONResponse:
        return JSONResponse({"detail": "Account storage unavailable"}, 503)

    @api.exception_handler(LoginThrottledError)
    async def throttled(request: Request, exc: LoginThrottledError) -> JSONResponse:
        return JSONResponse(
            {"detail": "Too many requests"},
            429,
            headers={"Retry-After": str(exc.retry_after_seconds)},
        )

    @api.exception_handler(AuthenticationError)
    async def unauthorized(request: Request, exc: AuthenticationError) -> JSONResponse:
        return JSONResponse({"detail": "Unauthorized"}, 401)

    @api.exception_handler(AccountAlreadyExistsError)
    async def duplicate(request: Request, exc: AccountAlreadyExistsError) -> JSONResponse:
        return JSONResponse({"detail": "Account already exists"}, 409)

    @api.exception_handler(AccountNotFoundError)
    async def missing(request: Request, exc: AccountNotFoundError) -> JSONResponse:
        return JSONResponse({"detail": "Unknown account"}, 404)

    @api.post("/api/v1/auth/login")
    def login(body: s.LoginRequest) -> s.LoginResponse:
        token, account = c.account_service.login(body.username, body.password.get_secret_value())
        return s.LoginResponse(access_token=token, account=s.AccountSummary.model_validate(account))

    @api.post("/api/v1/auth/change-password")
    def change_password(request: Request, body: s.ChangePassword) -> dict[str, bool]:
        c.account_service.change_password(
            _actor(request),
            body.current_password.get_secret_value(),
            body.new_password.get_secret_value(),
            token=_bearer(request),
        )
        return {"ok": True}

    @api.post("/api/v1/admin/accounts/{account_id}/password")
    def reset_password(request: Request, account_id: str, body: s.ResetPassword) -> dict[str, bool]:
        c.account_service.reset_password(
            _actor(request),
            account_id,
            body.new_password.get_secret_value(),
            token=_bearer(request),
        )
        return {"ok": True}

    @api.post("/api/v1/auth/logout")
    def logout(request: Request) -> dict[str, bool]:
        c.account_service.logout(_bearer(request))
        return {"ok": True}

    @api.get("/api/v1/auth/me")
    def me(request: Request) -> s.AccountSummary:
        return s.AccountSummary.model_validate(_actor(request))

    @api.get("/api/v1/admin/accounts")
    def account_list(request: Request) -> s.AccountList:
        actor = _actor(request)
        return s.AccountList(
            accounts=[
                s.AccountSummary.model_validate(a) for a in c.account_service.list_accounts(actor)
            ],
            audit_entries=c.account_service.list_audit_entries(actor)[:50],
        )

    @api.post("/api/v1/admin/accounts")
    def create_account(request: Request, body: s.CreateBusinessAccount) -> s.AccountSummary:
        account = c.account_service.create_business_account(
            _actor(request),
            body.username,
            body.display_name,
            body.password.get_secret_value(),
            body.granted_features,
            body.approver_roles,
            token=_bearer(request),
        )
        return s.AccountSummary.model_validate(account)

    @api.post("/api/v1/admin/accounts/{account_id}/features")
    def features(request: Request, account_id: str, body: s.FeatureAssignment) -> s.AccountSummary:
        account = c.account_service.assign_features(
            _actor(request),
            account_id,
            body.granted_features,
            body.approver_roles,
            token=_bearer(request),
        )
        return s.AccountSummary.model_validate(account)

    @api.post("/api/v1/admin/accounts/{account_id}/status")
    def status(request: Request, account_id: str, body: s.AccountStatus) -> s.AccountSummary:
        return s.AccountSummary.model_validate(
            c.account_service.set_account_active(
                _actor(request), account_id, body.is_active, token=_bearer(request)
            )
        )

    @api.get("/api/v1/maintainer/overview")
    def overview() -> s.MaintainerOverview:
        registry = c.control_plane.policy_registry
        active, autonomy = c.control_plane.policy_snapshot()
        versions = registry.list_versions()
        return s.MaintainerOverview(
            **health().model_dump(),
            policy_versions=versions,
            active_version=active.version,
            autonomy_level=autonomy,
            policies=tuple(s.PolicySummary.model_validate(registry.get(v)) for v in versions),
        )

    @api.exception_handler(PermissionDenied)
    async def forbidden(request: Request, exc: PermissionDenied) -> JSONResponse:
        if isinstance(exc, SoDViolationError):
            return JSONResponse({"detail": str(exc)}, 403)
        return JSONResponse({"detail": "Forbidden"}, 403)

    @api.exception_handler(ConcurrencyLimitExceeded)
    async def busy(request: Request, exc: ConcurrencyLimitExceeded) -> JSONResponse:
        return JSONResponse(
            {"detail": "Too many requests"},
            429,
            headers={"Retry-After": str(exc.retry_after_seconds)},
        )

    @api.exception_handler(RequestValidationError)
    @api.exception_handler(ValueError)
    async def invalid(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse({"detail": "Invalid request"}, 422)

    @api.get("/health")
    def health() -> s.HealthResponse:
        tools = c.tool_registry.list_all()
        return s.HealthResponse(
            settings=c.settings.safe_summary()
            | {
                "database_configured": True,
                "llm_enabled": c.settings.llm_provider != "stub",
                "research_controls": True,
                "research_max_paid_requests": c.research_paid_limit,
                "research_paid_request_ceiling": ELASTIC_MAX_PAID_RESEARCH_REQUESTS,
                "paid_search_available": bool(
                    c.settings.searchapi_api_key or c.settings.serpapi_api_key
                ),
            },
            modules=list(dict.fromkeys(t.module for t in tools)),
            tools_count=len(tools),
        )

    @api.get("/api/v1/tools")
    def catalog(module: str | None = None) -> s.ToolListResponse:
        registry = c.tool_registry
        return s.ToolListResponse(
            tools=registry.list_all() if module is None else registry.list_by_module(module)
        )

    @api.post("/api/v1/product-research/history")
    def save_history(request: Request, body: _SaveHistory) -> dict[str, bool]:
        try:
            history_store.save(_actor(request).account_id, body.snapshot, body.kind, body.status)
        except SessionOnlyError:
            raise HTTPException(422, "Invalid research snapshot") from None
        except ResearchHistoryConflictError:
            raise HTTPException(409, "Research history conflict") from None
        return {"saved": True}

    @api.post("/api/v1/product-research/history/search")
    def search_history(request: Request, body: _SearchHistory) -> RecordPage:
        return history_store.search(
            _actor(request).account_id,
            body.keyword,
            body.kind,
            body.market,
            body.number,
            body.page_size,
        )

    @api.get("/api/v1/product-research/history/{record_id}")
    def read_history(request: Request, record_id: str) -> Snapshot:
        item = history_store.read(_actor(request).account_id, record_id)
        if item is None:
            raise HTTPException(404, "Research history not found")
        return item

    @api.post("/api/v1/product-research/profit")
    def estimate_profit(body: s.ResearchProfitRequest) -> dict[str, object]:
        params = body.model_dump(exclude={"marketplace"}, exclude_none=True)
        check_research_input(*params.values())
        result = c.product_research_service.estimate_profit(body.marketplace, params)
        return _stage_detail(PipelineStage.PROFIT, result)

    @api.post("/api/v1/product-research/chat")
    def chat(body: s.ProductResearchChatRequest) -> s.ProductResearchChatResponse:
        check_research_input(body.query, *(body.tool.params.values() if body.tool else ()))
        call = _ResearchCall(c.product_research_service, c.settings, body, c.research_paid_limit)
        with research_request(call.limit) as budget:
            if body.tool:
                response = call.service.run_single_tool(
                    body.tool.stage, body.query, body.tool.marketplace, body.tool.params
                )
            else:
                response = call.service.handle_query(body.query)
        run = response.pipeline_result
        usage = call.usage(run, budget)
        tool = _json_value(response.tool_result)
        if tool is not None and not isinstance(tool, dict):
            raise TypeError("Expected a structured tool result")
        parsed = response.parsed_intent
        return s.ProductResearchChatResponse(
            intent=parsed.intent.value,
            intent_source=None if body.tool else ("llm" if parsed.used_llm else "rules"),
            keyword=parsed.keyword,
            marketplace=parsed.marketplace,
            additional_params=dict(parsed.additional_params),
            mode=response.route,
            answer=response.answer,
            tool_result=tool,
            early_stop_reason=run.early_stop.reason_code if run and run.early_stop else None,
            pipeline_stage_results=_stage_results(run) if run else [],
            pipeline_stages=[stage.value for stage in run.executed_stages] if run else [],
            report_markdown=_research_report(run, usage) if run else "",
            **usage.model_dump(),
        )

    @api.post("/api/v1/product-research/pipeline/stream")
    async def stream(body: s.ProductResearchPipelineRequest) -> StreamingResponse:
        check_research_input(body.keyword, body.timeframe or "", *body.additional_params.values())
        return StreamingResponse(
            _stream(
                _ResearchCall(c.product_research_service, c.settings, body, c.research_paid_limit),
                body,
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    def authenticated_role(key: str | None) -> Role:
        if not key:
            raise PermissionDenied("Missing credential")
        if isinstance(key, Role):
            return key
        return c.api_key_resolver.resolve_role(key)

    def supply_scenario(
        body: s.SupplyChainReplenishRequest | s.ExplainScenarioRequest,
    ) -> SupplyScenario:
        if body.case_id:
            case = c.supply_cases.get(body.case_id)
        else:
            matches = [v for v in c.supply_cases.values() if body.sku in (None, v.sku)]
            if len({v.store_name for v in matches}) > 1:
                raise HTTPException(422, "Specify a store case_id")
            case = matches[0] if matches else None
        if case is None or body.sku not in (None, case.sku):
            raise ValueError("Unknown scenario")
        return case

    def governance_role(key: str | None) -> Role:
        if not key:
            raise HTTPException(401, "Missing credential")
        return authenticated_role(key)

    @api.exception_handler(PolicyNotFoundError)
    async def unknown_policy(request: Request, exc: PolicyNotFoundError) -> JSONResponse:
        return JSONResponse({"detail": "Unknown policy version"}, 404)

    @api.post("/api/v1/supply-chain/autonomy")
    def change_autonomy(body: s.AutonomyRequest, key: KeyHeader = None) -> dict[str, AutonomyLevel]:
        level = c.supply_chain_service.set_autonomy_level(
            body.autonomy_level, actor_role=governance_role(key)
        )
        return {"autonomy_level": level}

    @api.post("/api/v1/supply-chain/policies/rollback")
    def rollback_policy(body: s.PolicyRollbackRequest, key: KeyHeader = None) -> dict[str, object]:
        role = governance_role(key)
        service = c.supply_chain_service
        RBACGuard.require(role, "configure_policy")
        if body.registration is None:
            active = service.rollback_policy_version(body.version, actor_role=role)
        else:
            policy = PolicyVersion(version=body.version, **body.registration.model_dump())
            active = service.register_policy_version(policy, actor_role=role, activate=True)
        return {
            "active_version": active.version,
            "available_versions": service.policy_registry.list_versions(),
        }

    @api.post("/api/v1/supply-chain/policies/replay")
    def replay_policy(
        body: s.PolicyReplayRequest, key: KeyHeader = None
    ) -> tuple[PolicyReplayResult, ...]:
        role = governance_role(key)
        intent = ActionIntent(
            "replay",
            body.action_type,
            body.object_ref,
            Money.from_decimal(body.amount, body.currency),
            body.reversibility,
            "replay",
            role,
        )
        return c.supply_chain_service.replay_policy_versions(intent, body.versions, actor_role=role)

    @api.post("/api/v1/supply-chain/audit-dashboard")
    def audit_dashboard(
        body: s.AuditDashboardRequest, key: KeyHeader = None
    ) -> s.AuditDashboardResponse:
        report = c.supply_chain_service.query_audit_dashboard(
            actor_role=governance_role(key), **body.model_dump()
        )
        # The control plane also receives non-purchasing decisions (e.g. ad proposals).
        # Neither their identifiers nor their counts belong in a procurement report.
        records = tuple(
            s.PurchaseDecision.model_validate(row)
            for row in report.records
            if row.action_type in {ActionType.DRAFT, ActionType.PURCHASE_ORDER}
        )
        return s.AuditDashboardResponse(
            total_count=len(records),
            records=records,
            by_outcome=Counter(row.outcome.value for row in records),
            by_risk_level=Counter(row.risk_level.value for row in records),
            by_policy_version=Counter(row.policy_version for row in records),
        )

    @api.post("/api/v1/supply-chain/explain")
    def explain_supply(
        body: s.ExplainRunRequest | s.ExplainScenarioRequest, key: KeyHeader = None
    ) -> DecisionExplanation:
        with purchases.inventory():
            role = governance_role(key)
            RBACGuard.require(role, "supply_chain_read")
            service = c.supply_chain_service
            if isinstance(body, s.ExplainRunRequest):
                checkpoint = service.get_checkpoint(body.run_id)
                if checkpoint is None:
                    raise HTTPException(404, "Unknown run")
                return service.explain_decision(checkpoint, actor_role=role)
            case = supply_scenario(body)
            draft_key = body.idempotency_key or case.key
            decision = case.service._preview_replenishment(
                case.sku,
                body.as_of or case.as_of,
                draft_key,
                service.policy_registry.active,
                open_purchases=purchases.open_purchases(case.store_name).get(case.sku, ()),
                existing_draft=case.service.draft_repo.get_by_idempotency_key(draft_key)
                if body.idempotency_key
                else case.initial_draft,
            )
            return service.explain_decision(decision, actor_role=role)

    @api.post("/api/v1/procurement/v2/plan")
    def procurement_v2_plan(request: Request, body: _StorePlanRequest) -> object:
        with purchases.inventory():
            try:
                scope = (
                    "default"
                    if body.scenario_id is not None
                    else purchases.resolve_store(body.store_name)
                )
                result = c.procurement_v2_service.plan(
                    **body.model_dump(), open_purchases=purchases.open_purchases(scope)
                )
            except UnknownProcurementScenarioError as exc:
                raise HTTPException(404, "Unknown procurement scenario") from exc
            if any(
                issue.code == "currency_mismatch"
                for plan in result.plans
                for issue in plan.validation_issues
            ):
                raise HTTPException(422, "Budget currency requires a matching exchange rate")
            payload = _json_value(result)
            account = getattr(request.state, "account", None)
            if account and result.status == "planned" and isinstance(payload, dict):
                payload["preview_id"] = purchases.remember(account, result, scope)
            return payload

    @api.post("/api/v1/supply-chain/runs")
    def start_run(
        body: s.SupplyChainReplenishRequest, key: KeyHeader = None
    ) -> s.SupplyChainRunResponse:
        with purchases.inventory():
            role = authenticated_role(key)
            case = supply_scenario(body)
            request_key = body.idempotency_key or uuid4().hex
            with purchases.replenishing(
                case.sku, request_key, store_name=case.store_name, actor_role=role
            ) as orders:
                case = supply_scenario(body)
                checkpoint = case.service.run_end_to_end(
                    case.sku,
                    body.as_of or case.as_of,
                    actor_role=role,
                    idempotency_key=request_key,
                    open_purchases=orders,
                )
            return s.SupplyChainRunResponse.model_validate(checkpoint, from_attributes=True)

    @api.post("/api/v1/supply-chain/runs/{run_id}/resume")
    def resume_run(
        request: Request,
        run_id: str,
        body: s.SupplyChainResumeRequest | None = None,
        key: KeyHeader = None,
    ) -> s.SupplyChainRunResponse:
        with purchases.tracking(
            getattr(request.state, "account", None),
            run_id=run_id,
            action="更新到货" if body and body.as_of else "执行采购单",
            detail=str(body.as_of) if body and body.as_of else "",
        ):
            checkpoint = c.supply_chain_service.resume_run(
                run_id, actor_role=authenticated_role(key), as_of=body.as_of if body else None
            )
        return s.SupplyChainRunResponse.model_validate(checkpoint, from_attributes=True)

    @api.get("/api/v1/approvals/pending-purchases")
    def pending_purchases(request: Request) -> list[s.PendingPurchase]:
        """Restrict pending decisions to outstanding roles on the current ticket."""
        account = _actor(request)
        pending = []
        for run in purchases.pending_checkpoints():
            assert run.approval_id
            if not run.approval_policy or run.approval_policy.approval_id != run.approval_id:
                continue
            approval = c.control_plane.get_approval(run.approval_id)
            if approval.state is not ApprovalState.PENDING:
                continue
            try:
                derive_supply_chain_role(account, for_approval=True, approval=approval)
            except PermissionDenied:
                continue
            pending.append(
                s.PendingPurchase(
                    run=s.SupplyChainRunResponse.model_validate(run, from_attributes=True),
                    approvals_received=approval.approved_by,
                    required_approvers=approval.required_approvers,
                )
            )
        return pending

    @api.post("/api/v1/approvals/{approval_id}/decide")
    def decide_approval(
        request: Request, approval_id: str, body: s.ApprovalDecisionRequest, key: KeyHeader = None
    ) -> s.ApprovalDecisionResponse:
        account = getattr(request.state, "account", None)
        if account is None:
            role = authenticated_role(key)
            RBACGuard.require(role, body.decision)
        service = c.supply_chain_service
        try:
            with purchases.tracking(
                account,
                approval_id=approval_id,
                detail=body.reason,
                approving=body.decision == "approve",
                action="批准" if body.decision == "approve" else "驳回",
            ):
                try:
                    approval = c.control_plane.get_approval(approval_id)
                except KeyError as exc:
                    raise HTTPException(404, "Unknown approval") from exc
                if account is not None:
                    role = derive_supply_chain_role(
                        account, for_approval=True, approval=approval, decision=body.decision
                    )
                    RBACGuard.require(role, body.decision)
                po_id = approval.intent_id
                po = service.po_repo.get(po_id)
                if po is not None and po.approval_id != approval_id:
                    raise HTTPException(404, "Unknown purchase order approval")
                if po is None:
                    if body.decision == "approve":
                        c.control_plane.approve_request(approval_id, role)
                    else:
                        c.control_plane.reject_request(approval_id, role, body.reason)
                    snapshot = c.control_plane.get_approval(approval_id)
                elif body.decision == "approve":
                    snapshot = service.approve_purchase_order(po_id, role)
                else:
                    service.reject_purchase_order(po_id, role, body.reason)
                    snapshot = c.control_plane.get_approval(approval_id)
        except UnauthorizedApproverError as exc:
            raise PermissionDenied("Not a required approver") from exc
        except (InvalidStateTransitionError, PurchaseOrderStateError) as exc:
            raise HTTPException(409, "Approval state conflict") from exc
        return s.ApprovalDecisionResponse(
            approval_id=snapshot.approval_id,
            state=snapshot.state,
            approvals_received=snapshot.approved_by,
            required_approvers=snapshot.required_approvers,
        )

    @api.post("/api/v1/supply-chain/replenish")
    def replenish(
        body: s.SupplyChainReplenishRequest, key: KeyHeader = None
    ) -> s.SupplyChainReplenishResponse:
        with purchases.inventory():
            actor_role = authenticated_role(key)
            case = supply_scenario(body)

            def implicit_key(orders: Sequence[OpenPurchase]) -> str:
                # Implicit retries follow current demand. Explicit keys retain quantity checks.
                if orders and not case.initial_draft:
                    return f"{case.key}:open:{sum(order.qty for order in orders)}"
                return case.key

            with purchases.replenishing(
                case.sku,
                body.idempotency_key,
                implicit_key=implicit_key,
                store_name=case.store_name,
                actor_role=actor_role,
            ) as orders:
                case = supply_scenario(body)
                service = (
                    c.supply_chain_service
                    if not purchases.stores and case is next(iter(c.supply_cases.values()))
                    else case.service
                )
                run = service.run_replenishment(
                    sku_key=case.sku,
                    as_of=body.as_of or case.as_of,
                    idempotency_key=body.idempotency_key or implicit_key(orders),
                    actor_role=actor_role,
                    open_purchases=orders,
                )
            logging.getLogger(__name__).info("Replenishment actor_role=%s", actor_role.value)
            d = run.decision
            calc = d.calculation
            policy = run.control_plane_decision
            approval = (
                policy.outcome in (PolicyOutcome.APPROVAL, PolicyOutcome.MULTI_APPROVAL)
                if policy
                else d.approval_route in (ApprovalRoute.APPROVAL, ApprovalRoute.MULTI_APPROVAL)
            )
            return s.SupplyChainReplenishResponse(
                sku=d.sku_key,
                as_of=d.as_of,
                status=d.status.value,
                net_gap=calc.net_gap if calc else None,
                open_purchase_qty=calc.open_purchase_qty if calc else 0,
                pending_approval_qty=calc.pending_approval_qty if calc else 0,
                remaining_gap=calc.remaining_gap if calc else None,
                suggested_qty=calc.suggested_qty if calc else None,
                stop_reason=d.stop_reason.value if d.stop_reason else None,
                requires_approval=approval,
            )

    @api.get("/api/v1/supply-chain/overview")
    def stock_overview(
        request: Request, key: KeyHeader = None, case_id: str | None = None
    ) -> list[s.StockPreview]:
        with purchases.inventory():
            """Use the same first matching scenario as replenish, without running a draft."""
            role = governance_role(key)
            RBACGuard.require(role, "supply_chain_read")
            account = getattr(request.state, "account", None)
            if account is not None:
                role = derive_supply_chain_role(account)
            cases = c.supply_cases
            if case_id is not None:
                if case_id not in cases:
                    raise HTTPException(404, "Unknown supply scenario")
                cases = {case_id: cases[case_id]}
            policy = c.control_plane.policy_registry.active
            items: dict[tuple[str, str], s.StockPreview] = {}
            by_store = {
                name: purchases.open_purchases(name)
                for name in {case.store_name for case in cases.values()}
            }
            for case in cases.values():
                if (case.store_name, case.sku) in items:
                    continue
                decision = case.service._preview_replenishment(
                    case.sku,
                    case.as_of,
                    case.key,
                    policy,
                    open_purchases=by_store[case.store_name].get(case.sku, ()),
                    existing_draft=case.initial_draft,
                )
                stock, calc = decision.inventory, decision.calculation
                rule = case.service.rule_repo.get_rule(case.sku)
                draft_policy = None
                suppliers = None
                review = None
                if calc and calc.suggested_qty and not decision.stop_reason:
                    # Replay never creates an approval, persists a draft or appends to the ledger.
                    if role in (Role.PLANNER, Role.BUYER, Role.ADMIN):
                        draft_policy = c.control_plane.replay(
                            ActionIntent(
                                "preview",
                                ActionType.DRAFT,
                                case.sku,
                                calc.cargo_value,
                                True,
                                case.key,
                                role,
                            ),
                            policy.version,
                        )
                    suppliers = case.screen_suppliers(c.procurement_v2_service.resolve_fx)
                    if suppliers.selected and rule and rule.carton > 0:
                        review = case.service.preview_purchase(
                            case.sku, suppliers.selected, calc.suggested_qty, rule.carton, role
                        )
                items[case.store_name, case.sku] = s.StockPreview(
                    sku=case.sku,
                    product_name=case.product_name,
                    stock_source=case.stock_source,
                    unverified_inbound=case.unverified_inbound,
                    as_of=case.as_of,
                    status=decision.status.value,
                    stop_reason=decision.stop_reason.value if decision.stop_reason else None,
                    on_hand=stock.on_hand if stock else None,
                    fba=stock.fba if stock else None,
                    reserved=stock.reserved if stock else None,
                    unavailable=stock.unavailable if stock else None,
                    daily_avg=calc.daily_avg if calc else None,
                    in_transit=calc.effective_in_transit if calc else None,
                    target_qty=calc.target_qty if calc else None,
                    net_gap=calc.net_gap if calc else None,
                    open_purchase_qty=calc.open_purchase_qty if calc else 0,
                    pending_approval_qty=calc.pending_approval_qty if calc else 0,
                    remaining_gap=calc.remaining_gap if calc else None,
                    suggested_qty=calc.suggested_qty if calc else None,
                    arrival=calc.target_arrival_date if calc else None,
                    carton=rule.carton if rule else None,
                    moq=rule.moq if rule else None,
                    cargo_amount=calc.cargo_value.to_display_str() if calc else None,
                    currency=calc.cargo_value.currency if calc else None,
                    lead_time_days=rule.lead_time_days if rule else None,
                    safety_days=rule.safety_days if rule else None,
                    rule_budget=rule.budget if rule else None,
                    deducted_shipment_ids=decision.deducted_shipment_ids,
                    draft_policy=draft_policy,
                    suppliers=suppliers,
                    purchase_review=review,
                )
            return list(items.values())

    @api.get("/api/v1/audit/ledger")
    def ledger() -> list[s.LedgerEntry]:
        return [
            s.LedgerEntry(
                record_id=r.record_id,
                policy_version=r.policy_version,
                action_type=r.action_type.value,
                decision=r.outcome.value,
                risk_level=r.risk_level.value,
                approval_id=r.approval_id,
                idempotency_key=r.idempotency_key,
                object_ref=r.object_ref,
                created_at=r.created_at,
            )
            for r in c.control_plane.ledger.query()
        ]

    @api.post("/api/v1/profit/month-end-refresh")
    def month_end_refresh(body: s.MonthEndRefreshRequest) -> MonthEndRefreshResult:
        return c.profit_service.refresh_month_end_report(
            prior=body.prior.to_domain(),
            adjustments=tuple(a.to_domain() for a in body.adjustments),
            new_caliber_version=body.new_caliber_version,
            new_as_of=body.new_as_of,
        )

    @api.post("/api/v1/profit/explain")
    def explain_profit(body: s.FinancialExplanationRequest) -> s.FinancialExplanationResponse:
        result = c.profit_service.explain_financial_result(**body.model_dump())
        return s.FinancialExplanationResponse.model_validate(result)

    @api.post("/api/v1/profit/hypotheses")
    def profit_hypotheses(body: s.DiscrepancyHypothesesRequest) -> EvidenceBackedHypothesisPack:
        return c.profit_service.propose_discrepancy_hypotheses(**body.model_dump())

    def bridge_response(
        result: ProfitBridgeResult, summaries: Sequence[CaliberSummary]
    ) -> s.ProfitBridgeResponse:
        response = s.ProfitBridgeResponse.model_validate(result)
        response.calibers = [s.Caliber.model_validate(item) for item in summaries]
        return response

    @api.post("/api/v1/profit/preview")
    def preview_bridge(body: s.ProfitDetailRequest) -> s.ProfitBridgeResponse:
        return bridge_response(*c.profit_service.preview_profit_bridge(body.record()))

    @api.post("/api/v1/profit/sku")
    def sku_profit(body: s.SkuProfitRequest) -> s.SkuProfitResponse:
        rows = c.profit_service.sku_profit_bridges(**body.model_dump())
        if not rows:
            raise HTTPException(404, "sku_not_found")
        summary = compute_multi_sku_contribution([result for result, _ in rows])
        return s.SkuProfitResponse(
            lines=[bridge_response(*row) for row in rows],
            summary=s.MultiSkuProfitResponse.model_validate(summary),
        )

    @api.post("/api/v1/profit/bridge")
    def bridge(body: s.ProfitBridgeRequest) -> s.ProfitBridgeResponse:
        results = c.profit_service.compute_order_profit_bridge(body.order_no)
        if not results:
            raise HTTPException(404, "order_not_found")
        if len(results) != 1:
            raise ValueError("Expected a single golden order")
        (summaries,) = c.profit_service.summarize_order_calibers(body.order_no)
        return bridge_response(results[0], summaries)

    @api.post("/api/v1/profit/reconcile")
    def reconcile(body: s.ReconciliationRequest) -> ReconciliationReport:
        return c.profit_service.reconcile_period(**body.model_dump())

    @api.post("/api/v1/profit/refund-evidence")
    def refund_evidence(body: s.RefundEvidenceRequest) -> RefundCostReversalResult:
        results = c.profit_service.compute_order_profit_bridge(body.order_no)
        if len(results) != 1 or results[0].cogs_usd is None:
            raise HTTPException(422, "single_order_cost_required")
        return c.profit_service.evaluate_refund_reversal(
            RefundCostReversalInput(
                **body.model_dump(),
                sku_key=results[0].sku_key,
                original_net_cost=results[0].cogs_usd,
            )
        )

    @api.post("/api/v1/profit/multi-sku")
    def multi_sku(body: s.MultiSkuProfitRequest) -> s.MultiSkuProfitResponse:
        summary = c.profit_service.compute_multi_sku_profit(body.order_nos)
        coverage = c.profit_service.analyze_order_caliber_penetration(body.order_nos)
        response = s.MultiSkuProfitResponse.model_validate(summary)
        response.orders_requiring_backfill = list(coverage.orders_requiring_backfill)
        response.caliber_differences = list(coverage.caliber_differences)
        return response

    @api.post("/api/v1/profit/sensitivity")
    def sensitivity(body: s.SensitivityRequest) -> list[s.SensitivityResponse]:
        scenarios = c.profit_service.analyze_order_sensitivity(
            body.order_no or s.ProfitBridgeRequest().order_no,
            Money.from_str(body.delta, body.currency),
        )
        return [s.SensitivityResponse.model_validate(item) for item in scenarios]

    @api.post("/api/v1/profit/dispute")
    def dispute(body: s.FeeDisputeRequest) -> s.FeeDisputeResponse:
        item = FeeDisputeInput(
            transaction_id=body.transaction_id,
            fee_type=body.fee_type,
            region=body.region,
            transaction_date=body.transaction_date,
            product_spec=body.product_spec,
            expected_amount=Money.from_str(body.expected_amount, body.currency),
            actual_amount=Money.from_str(body.actual_amount, body.currency),
            fee_schedule_version=body.fee_schedule_version,
            attachments=tuple(body.attachments),
            owner=body.owner,
            cross_period_possible=body.cross_period_possible,
            spec_changed_possible=body.spec_changed_possible,
        )
        return s.FeeDisputeResponse.model_validate(c.profit_service.evaluate_dispute(item))

    @api.post("/api/v1/ads/funnel")
    def funnel(body: s.AdsFunnelRequest) -> s.AdsFunnelResponse:
        name = body.case_id or DEFAULT_ADS_CASE
        case = c.ads_cases.get(name)
        if case is None:
            raise ValueError("Unknown scenario")
        service = c.ads_service if name == DEFAULT_ADS_CASE else case.service
        result = service.analyze_funnel(
            body.store_id or case.store_id,
            observation_cutoff=body.observation_cutoff or case.cutoff,
            start_date=body.start_date,
            end_date=body.end_date,
            campaign_id=body.campaign_id,
            sku=body.sku,
        )
        return s.AdsFunnelResponse.model_validate(result)

    def ads_scenario(name: str) -> AdsScenario:
        case = c.ads_cases.get(name)
        if case is None:
            raise ValueError("Unknown ads scenario")
        return case

    @api.post("/api/v1/ads/drilldown")
    def drilldown(body: s.AdsDrilldownRequest) -> DrilldownResult:
        case = ads_scenario(body.case_id)
        return case.service.drilldown_anomaly(
            body.store_id or case.store_id,
            campaign_id=body.campaign_id,
            dimension=body.dimension,
            observation_cutoff=body.observation_cutoff or case.cutoff,
            start_date=body.start_date,
            end_date=body.end_date,
            sku=body.sku,
            attribution_window_days=body.attribution_window_days,
            currency=body.currency,
        )

    def ads_metrics(body: s.AdsFunnelRequest) -> tuple[AdsScenario, FunnelAggregationResult]:
        case = ads_scenario(body.case_id or DEFAULT_ADS_CASE)
        if body.start_date and body.end_date and body.start_date > body.end_date:
            raise ValueError("Invalid date range")
        return case, case.service.analyze_funnel(
            body.store_id or case.store_id,
            observation_cutoff=body.observation_cutoff or case.cutoff,
            start_date=body.start_date,
            end_date=body.end_date,
            campaign_id=body.campaign_id,
            sku=body.sku,
        )

    @api.post("/api/v1/ads/diagnose")
    def diagnose(body: s.AdsFunnelRequest) -> s.AdsDiagnosisResponse:
        case, result = ads_metrics(body)
        return s.AdsDiagnosisResponse(
            groups=[case.service.diagnose_funnel(group) for group in result.groups],
            metrics=[s.FunnelGroup.model_validate(group) for group in result.groups],
            blocked_records=[s.BlockedRecord.model_validate(r) for r in result.blocked_records],
            is_partial=result.is_partial,
        )

    @api.post("/api/v1/ads/mode-decision")
    def mode_decision(body: s.AdsModeRequest) -> BusinessModelDecision:
        case, result = ads_metrics(body)
        groups = [
            g
            for g in result.groups
            if (not body.currency or body.currency.upper() == g.group_key.currency)
            and (
                not body.attribution_window_days
                or body.attribution_window_days == g.group_key.attribution_window_days
            )
        ]
        if result.is_partial or len(groups) != 1:
            raise ValueError("Expected one complete currency and attribution group")
        return case.service.recommend_by_business_model(
            body.business_model,
            groups[0],
            constraints=BusinessModelConstraints(
                body.pre_ad_contribution_margin,
                body.inventory_cover_days,
                body.restock_eta_days,
                body.brand_search_share,
            ),
        )

    @api.post("/api/v1/ads/breakeven")
    def breakeven(body: s.AdsBreakevenRequest) -> BreakevenBudgetEstimate:
        return c.ads_service.estimate_breakeven_budget(
            pre_ad_contribution_margin=body.pre_ad_contribution_margin,
            attributed_sales=Money(body.attributed_sales.cents, body.attributed_sales.currency),
            profit_scope=ProfitScopeNote(**body.profit_scope.model_dump()),
        )

    @api.post("/api/v1/ads/inventory-card")
    def inventory_card(body: s.AdsInventoryCardRequest) -> InventoryAdsDecisionCard:
        case = ads_scenario(body.case_id or DEFAULT_ADS_CASE)
        store = body.store_id or case.store_id
        facts = case.service.read_dimension_facts(
            store,
            dimension=AdDimension.KEYWORDS,
            start_date=body.start_date,
            end_date=body.end_date,
            campaign_id=body.campaign_id,
            sku=body.sku,
        )
        # A currency or window filter must never hide unclassifiable facts.
        if any(not f.currency or (f.attribution_window_days or 0) <= 0 for f in facts):
            raise ValueError("Incomplete currency or attribution window")
        facts = tuple(
            f
            for f in facts
            if (not body.currency or f.currency == body.currency.upper())
            and (
                not body.attribution_window_days
                or f.attribution_window_days == body.attribution_window_days
            )
        )
        if any(fact.attributed_sales_cents > 0 and fact.spend_cents == 0 for fact in facts):
            raise HTTPException(400, "sales_without_spend_sync")
        return case.service.build_inventory_decision_card(
            sku=body.sku,
            store_id=store,
            available_inventory=body.available_inventory,
            cover_days=body.cover_days,
            restock_eta_days=body.restock_eta_days,
            scale_up_requested=body.scale_up_requested,
            metrics=aggregate_single_group(
                facts, observation_cutoff=body.observation_cutoff or case.cutoff
            ),
        )

    @api.post("/api/v1/ads/brand-split")
    def brand_split(body: s.AdsBrandSplitRequest) -> BrandSplitReport:
        case = ads_scenario(body.case_id or "drilldown_anomaly_case")
        if body.start_date and body.end_date and body.start_date > body.end_date:
            raise ValueError("Invalid date range")
        return case.service.analyze_brand_split(
            body.store_id or case.store_id,
            brand_terms=body.brand_terms,
            observation_cutoff=body.observation_cutoff or case.cutoff,
            start_date=body.start_date,
            end_date=body.end_date,
            campaign_id=body.campaign_id,
            sku=body.sku,
        )

    @api.post("/api/v1/ads/search-term-review")
    def search_term_review(body: s.AdsSearchReviewRequest) -> tuple[SearchTermReviewItem, ...]:
        policy = SearchTermReviewPolicy(**body.policy.model_dump()) if body.policy else None
        return c.ads_service.review_search_terms(body.search_terms, policy=policy)

    @api.post("/api/v1/ads/data-quality")
    def data_quality(body: s.AdsQualityRequest) -> DataQualityAuditReport:
        case = ads_scenario(body.case_id)
        return case.service.audit_data_quality(
            case.store_id,
            expected_campaign_ids=body.expected_campaign_ids,
            expected_currencies=body.expected_currencies,
            expected_attribution_windows=body.expected_attribution_windows,
        )

    @api.post("/api/v1/ads/experiments/preview")
    def preview_experiment(
        body: s.AdsExperimentRequest, key: KeyHeader = None
    ) -> ExperimentSubmission:
        return c.ads_service.preview_experiment(body.design(authenticated_role(key)))

    @api.post("/api/v1/ads/experiments")
    def experiment(body: s.AdsExperimentRequest, key: KeyHeader = None) -> ExperimentSubmission:
        role = authenticated_role(key)
        if role not in (Role.ADS_OPERATOR, Role.PLANNER, Role.ADMIN):
            raise PermissionDenied("ad_adjustment")
        return c.ads_service.design_experiment(
            body.design(role), idempotency_key=body.idempotency_key
        )

    def knowledge_date(requested: date | None) -> date:
        if c.settings.service_api_key:
            return date.today()
        return requested or c.knowledge_date

    def service_credential(key: str | None) -> str:
        if not key:
            raise HTTPException(status_code=401, detail="Missing credential")
        return key

    @api.exception_handler(CaseConflictError)
    async def case_conflict(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse({"detail": "Conflicting customer service record"}, 409)

    @api.exception_handler(MissingCaseError)
    async def case_missing(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse({"detail": "Unknown customer service record"}, 404)

    @api.get("/api/v1/service/cases")
    def list_cases(request: Request) -> list[CaseSummary]:
        return service_journal(_actor(request).account_id).summaries()

    # Keep search terms (including order references) out of URL and access logs.
    @api.post("/api/v1/service/cases/search")
    def search_cases(request: Request, body: CaseQuery) -> CasePage:
        return service_journal(_actor(request).account_id).search(body)

    @api.get("/api/v1/service/cases/{case_id}/links")
    def case_links(request: Request, case_id: str) -> list[CaseLink]:
        return service_journal(_actor(request).account_id).links(case_id)

    @api.get("/api/v1/service/cases/{case_id}")
    def read_case(request: Request, case_id: str) -> Case:
        return service_journal(_actor(request).account_id).read(case_id)

    @api.post("/api/v1/service/cases")
    def record_case(request: Request, body: CaseAction) -> Case:
        account = _actor(request)

        def disposed(rma: RMARecord) -> None:
            key = canonical_rma_effect_key(rma.order_no, rma.return_no, rma.rma_id)
            try:
                _, shops, all_shops = operations_scope(account)
            except Exception:
                logging.getLogger(__name__).warning("RMA store resolution failed")
                return
            try:
                store_id, alias = resolve_rma_order_store(all_shops, rma)
                if not all_shops:
                    # Demo catalogs can omit store metadata. Check the persisted snapshot.
                    store = purchases.store
                    with purchases.inventory(), store.transaction():
                        if not hasattr(store, "stock"):
                            raise ValueError("Inventory scope unavailable")
                        snapshot = store.stock(require_existing=True)
                        if len({item.store_name for item in snapshot.products}) == 1:
                            purchases.apply_rma_restock(
                                rma.rma_id, rma.sku, rma.restock_qty, idempotency_key=key
                            )
                elif store_id is not None and any(shop.store_id == store_id for shop in shops):
                    result = purchases.apply_rma_restock(
                        rma.rma_id,
                        rma.sku,
                        rma.restock_qty,
                        store_name=store_id,
                        idempotency_key=key,
                    )
                    if result.get("reason") == "sku_not_found" and alias:
                        purchases.apply_rma_restock(
                            rma.rma_id,
                            rma.sku,
                            rma.restock_qty,
                            store_name=alias,
                            idempotency_key=key,
                        )
            except Exception:
                logging.getLogger(__name__).warning("RMA inventory linkage failed")
            if rma.refund_executed:
                try:
                    record_rma_refund_linkage(
                        operations_db, shops, rma, actor=account.username, idempotency_key=key
                    )
                except Exception:
                    logging.getLogger(__name__).warning("RMA refund linkage failed")

        return service_journal(account.account_id).record(body, on_rma_disposed=disposed)

    @api.post("/api/v1/service/conversations/turn")
    def reply_to_buyer(request: Request, body: ChatTurn, key: KeyHeader = None) -> Case:
        journal = service_journal(_actor(request).account_id)
        with c.knowledge_limiter.acquire_slot():
            return journal.respond(
                body,
                active_customer_service(),
                credential=service_credential(key),
                as_of=knowledge_date(None),
                region=c.region,
                category=c.category,
            )

    @api.get("/api/v1/service/knowledge/rules")
    def list_rules(request: Request) -> list[KnowledgeRule]:
        role = request.state.credential
        with knowledge_rules(active_customer_service().knowledge_store, role=role) as store:
            return [_display_rule(rule) for rule in store.list_rules()]

    @api.post("/api/v1/service/knowledge/rules/get")
    def get_rule(body: s.KnowledgeRuleIdRequest, request: Request) -> KnowledgeRule:
        role = request.state.credential
        with knowledge_rules(active_customer_service().knowledge_store, role=role) as store:
            rule = store.get_rule(body.rule_id)
        if rule is None:
            raise HTTPException(404, "Unknown rule")
        return _display_rule(rule)

    @api.post("/api/v1/service/knowledge/rules/upsert")
    def put_rule(body: s.KnowledgeRuleRequest, request: Request) -> KnowledgeRule:
        rule = body.to_rule()
        with (
            c.knowledge_limiter.acquire_slot(),
            knowledge_rules(
                active_customer_service().knowledge_store, role=request.state.credential, write=True
            ) as store,
        ):
            store.upsert_rule(rule)
        return rule

    @api.post("/api/v1/service/knowledge/rules/delete")
    def delete_rule(body: s.KnowledgeRuleIdRequest, request: Request) -> dict[str, bool]:
        with knowledge_rules(
            active_customer_service().knowledge_store, role=request.state.credential, write=True
        ) as store:
            deleted = store.delete_rule(body.rule_id)
        if not deleted:
            raise HTTPException(404, "Unknown rule")
        return {"deleted": True}

    @api.post("/api/v1/service/returns/root-cause")
    def root_cause(
        body: s.ObservedRootCauseRequest, key: KeyHeader = None
    ) -> p1.ReturnRootCauseReport:
        service_credential(key)
        with c.knowledge_limiter.acquire_slot():
            records = [
                p1.ReturnDetailRecord(
                    **row.model_dump(exclude={"review_text", "inspection_note"}),
                    review_text=redact_pii(row.review_text),
                    inspection_note=redact_pii(row.inspection_note),
                )
                for row in body.records
            ]
            counts = dict(body.fulfilled_by_slice)
            dimension = body.dimension.value
            groups = {getattr(row, dimension) for row in records}
            if any(counts.get(group) is None for group in groups):
                source = active_customer_service().fulfillment_reader
                available: Mapping[str, int | None] = {}
                if source is not None:
                    try:
                        role = active_customer_service().api_key_resolver.resolve_role(
                            service_credential(key)
                        )
                        available = source(role, body.window_label, body.dimension, tuple(records))
                    except (OSError, ValueError):
                        available = {}
                for group in groups:
                    value = available.get(group)
                    if counts.get(group) is None and type(value) is int and value >= 0:
                        counts[group] = value
            return active_customer_service().analyze_return_root_cause(
                records,
                dimension=body.dimension,
                fulfilled_by_slice=counts,
                window_label=body.window_label,
                min_fulfilled_sample=body.min_fulfilled_sample,
                observation_mature=body.observation_mature,
            )

    @api.post("/api/v1/service/draft")
    def customer_draft(
        body: s.CustomerDraftRequest, key: KeyHeader = None
    ) -> p1.CustomerDraftResult:
        credential = service_credential(key)
        facts = body.order_facts
        # 请求只提供查询线索。退款批准、完成、到账及回执必须从服务端取得。
        status = (
            facts.order_status
            if classify_refund_order_status(facts.order_status) == "conflicting"
            else ""
        )
        with c.knowledge_limiter.acquire_slot():
            return active_customer_service().generate_customer_draft(
                body.message,
                api_key=credential,
                as_of=knowledge_date(body.as_of),
                region=body.region or c.region,
                category=body.category or c.category,
                model=body.model,
                batch=body.batch,
                usage_context=body.usage_context,
                return_no=body.return_no,
                language=body.language,
                order_facts=p1.OrderFactSnapshot(
                    redact_pii(facts.order_no),
                    redact_pii(facts.item_summary),
                    facts.purchased_on,
                    redact_pii(status),
                    False,
                ),
            )

    @api.post("/api/v1/service/apparel-sizing")
    def apparel_sizing(
        body: s.ApparelSizingRequest, key: KeyHeader = None
    ) -> p1.ApparelSizingDecision:
        service_credential(key)
        with c.knowledge_limiter.acquire_slot():
            return active_customer_service().evaluate_apparel_sizing(
                p1.ApparelSizingCaseInput(**body.model_dump())
            )

    # 离线预审使用独立的合规索引，其他检索适配器沿用容器配置。
    precheck = load_service_p1_cases().acc_039_compliance_precheck_case
    # Keep the dated sample policy out of buyer replies and configured knowledge stores.
    history = load_service_p2_cases().acc_046_knowledge_version_history if demo_store else None

    @api.post("/api/v1/service/compliance-precheck")
    def compliance_precheck(
        body: s.CompliancePrecheckRequest, key: KeyHeader = None
    ) -> p1.CompliancePrecheckReport:
        credential = service_credential(key)
        with c.knowledge_limiter.acquire_slot():
            compliance_svc = active_customer_service()
            if isinstance(compliance_svc.knowledge_store, LocalHybridKnowledgeStore):
                compliance_svc = replace(
                    compliance_svc, knowledge_store=LocalHybridKnowledgeStore(precheck.rules)
                )
            return compliance_svc.run_compliance_precheck(
                api_key=credential,
                as_of=knowledge_date(body.as_of),
                region=body.region,
                category=body.category,
                product_name=body.product_name,
                product_features=body.product_features,
                requirement_specs=precheck.requirement_specs,
                submitted_materials=[
                    p1.ComplianceMaterial(**m.model_dump()) for m in body.submitted_materials
                ],
            )

    @api.post("/api/v1/service/privacy-check")
    def privacy_check(body: s.PrivacyCheckRequest, key: KeyHeader = None) -> p2.PrivacyAuditResult:
        service_credential(key)
        with c.knowledge_limiter.acquire_slot():
            return active_customer_service().audit_privacy(**body.model_dump())

    @api.post("/api/v1/service/history-audit")
    def history_audit(
        body: s.HistoryAuditRequest, key: KeyHeader = None
    ) -> p2.KnowledgeVersionAuditResult:
        credential = service_credential(key)
        with c.knowledge_limiter.acquire_slot():
            service = active_customer_service()
            if (
                history
                and service.knowledge_store is demo_store
                and body.historical_record.rule_source == history.historical_record.rule_source
                and body.historical_record.rule_section == history.historical_record.rule_section
            ):
                service = replace(service, knowledge_store=LocalHybridKnowledgeStore(history.rules))
            return service.audit_historical_conclusion(
                historical_record=p2.HistoricalConclusionRecord(
                    **body.historical_record.model_dump()
                ),
                raw_query=body.raw_query,
                new_task_date=body.new_task_date,
                limit=body.limit,
                api_key=credential,
            )

    @api.post("/api/v1/service/multilingual")
    def multilingual(
        body: s.MultilingualRequest, key: KeyHeader = None
    ) -> p2.MultilingualReplyResult:
        service_credential(key)
        with c.knowledge_limiter.acquire_slot():
            return active_customer_service().render_multilingual_reply(
                source_reply=body.source_reply,
                anchor=body.anchor.to_domain(),
                target_language=body.target_language,
                candidate_translation=body.candidate_translation,
            )

    @api.post("/api/v1/service/metrics")
    def service_metrics(
        body: s.ServiceMetricsRequest, key: KeyHeader = None
    ) -> p2.ServiceEffectivenessMetrics:
        service_credential(key)
        with c.knowledge_limiter.acquire_slot():
            return active_customer_service().compute_effectiveness_metrics(
                [p2.ServiceInteractionOutcome(**row.model_dump()) for row in body.records]
            )

    @api.post("/api/v1/service/inquiry")
    def inquiry(body: s.ServiceInquiryRequest, key: KeyHeader = None) -> s.ServiceInquiryResponse:
        credential = service_credential(key)
        with c.knowledge_limiter.acquire_slot():
            state = active_inquiry_graph().invoke(
                body.message,
                session_id=body.session_id,
                order_no=body.order_no,
                return_no=body.return_no,
                language=body.language,
                api_key=credential,
                as_of=knowledge_date(body.as_of),
                region=body.region or c.region,
                category=body.category or c.category,
                model=body.model,
                batch=body.batch,
                usage_context=body.usage_context,
            )
        trace = state.retrieval_trace
        # Only expose a positive match. The domain's compatibility fallback for
        # unrelated questions is not evidence of a 3C complaint.
        ticket = state.safety_escalation
        triage = ticket if ticket and ticket.matched_signals else None
        return s.ServiceInquiryResponse(
            intent=state.parsed_intent.intent.value if state.parsed_intent else None,
            secondary_intents=tuple(i.value for i in state.parsed_intent.secondary_intents)
            if state.parsed_intent
            else (),
            route=state.route.value,
            next_action=state.next_action,
            used_fallback=bool(state.parsed_intent and state.parsed_intent.used_fallback),
            isolated_message=_redact_isolated(state.isolated_message),
            injection_detected=bool(
                state.injection_assessment and state.injection_assessment.injection_detected
            ),
            safety_escalated=bool(state.safety_escalation and state.safety_escalation.escalated),
            triage_category=triage.category.value if triage else None,
            triage_next_steps=triage.next_steps if triage else None,
            prohibited_actions=triage.prohibited_actions if triage else (),
            handoff_required=state.handoff_required,
            handoff_reason=state.handoff_reason,
            hits_count=len(trace.hits) if trace else 0,
            rule_conflicts=trace.rule_conflicts if trace else (),
        )

    @api.post("/data-lab/knowledge/search")
    def search(body: s.KnowledgeSearchRequest, key: KeyHeader = None) -> s.KnowledgeSearchResponse:
        credential = service_credential(key)
        with c.knowledge_limiter.acquire_slot():
            trace = active_customer_service().search_knowledge(
                body.query,
                api_key=credential,
                as_of=knowledge_date(body.as_of),
                region=body.region or c.region,
                category=body.category or c.category,
                limit=body.limit,
            )
            return s.KnowledgeSearchResponse.model_validate(trace)

    return api


def create_service_app() -> FastAPI:
    """Explicitly configured customer-service endpoints, isolated from the demo API."""
    from .service_runtime import build_configured_service_container

    api = create_app(build_configured_service_container(get_settings()))
    api.router.routes[:] = [
        route
        for route in api.router.routes
        if getattr(route, "path", "").startswith(
            ("/api/v1/service/", "/data-lab/knowledge/", "/openapi.json", "/docs", "/redoc")
        )
    ]
    return api


app = create_app(research_from_env=True)
