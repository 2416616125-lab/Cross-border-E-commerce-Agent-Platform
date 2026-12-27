import asyncio
import html
import json
import logging
from collections.abc import AsyncIterator, Mapping
from dataclasses import fields, is_dataclass, replace
from datetime import date
from decimal import Decimal
from enum import Enum
from threading import Lock
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from jun_commerce.application import ServiceComplianceGraphRunner, ServiceComplianceService
from jun_commerce.application.ads_operations_service import ExperimentSubmission
from jun_commerce.application.procurement_v2_service import UnknownProcurementScenarioError
from jun_commerce.config import get_settings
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
)
from jun_commerce.domain.profit_reconciliation import FeeDisputeInput
from jun_commerce.domain.profit_reconciliation.p2_governance import (
    EvidenceBackedHypothesisPack,
    MonthEndRefreshResult,
)
from jun_commerce.domain.service_compliance import p1_workflows as p1
from jun_commerce.domain.service_compliance import p2_governance as p2
from jun_commerce.domain.service_compliance.commitment_policy import classify_refund_order_status
from jun_commerce.domain.service_compliance.ports import ApiKeyRoleResolverPort
from jun_commerce.domain.shared import Money
from jun_commerce.domain.shared.accounts import (
    Account,
    AccountAlreadyExistsError,
    AccountNotFoundError,
    AccountType,
    AuthenticationError,
    FeatureCode,
    derive_service_role,
    derive_supply_chain_role,
    require_account_type,
    require_feature,
)
from jun_commerce.domain.shared.control_plane import (
    ActionIntent,
    ActionType,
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
from jun_commerce.domain.supply_chain import DecisionExplanation, PurchaseOrderStateError
from jun_commerce.domain.supply_chain.models import ApprovalRoute
from jun_commerce.infrastructure.knowledge import LocalHybridKnowledgeStore
from jun_commerce.infrastructure.repositories.service_compliance_golden import load_service_p1_cases
from jun_commerce.logging import redact_pii

from . import schemas as s
from .deps import (
    DEFAULT_ADS_CASE,
    AdsScenario,
    AppContainer,
    ConcurrencyLimitExceeded,
    SupplyScenario,
    build_default_container,
    stage_listener,
)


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
    ("POST", "/api/v1/auth/login"): "public",
    ("POST", "/api/v1/auth/logout"): "auth",
    ("GET", "/api/v1/auth/me"): "auth",
    ("GET", "/api/v1/admin/accounts"): "admin",
    ("POST", "/api/v1/admin/accounts"): "admin",
    ("POST", "/api/v1/admin/accounts/{account_id}/features"): "admin",
    ("POST", "/api/v1/admin/accounts/{account_id}/status"): "admin",
    ("GET", "/api/v1/maintainer/overview"): "maintainer",
    ("GET", "/health"): "public",
    ("GET", "/api/v1/tools"): "public",
    ("POST", "/api/v1/product-research/chat"): "product-research",
    ("POST", "/api/v1/product-research/pipeline/stream"): "product-research",
    ("POST", "/api/v1/supply-chain/autonomy"): "configure_policy",
    ("POST", "/api/v1/supply-chain/policies/rollback"): "configure_policy",
    ("POST", "/api/v1/supply-chain/policies/replay"): "replay",
    ("POST", "/api/v1/procurement/v2/plan"): "procurement_v2_plan",
    ("POST", "/api/v1/supply-chain/audit-dashboard"): "supply_chain_read",
    ("POST", "/api/v1/supply-chain/explain"): "supply_chain_read",
    ("POST", "/api/v1/supply-chain/runs"): "run",
    ("POST", "/api/v1/supply-chain/runs/{run_id}/resume"): "resume",
    ("POST", "/api/v1/approvals/{approval_id}/decide"): "approve",
    ("POST", "/api/v1/supply-chain/replenish"): "replenish",
    ("GET", "/api/v1/audit/ledger"): "supply_chain_read",
    ("POST", "/api/v1/profit/month-end-refresh"): "profit",
    ("POST", "/api/v1/profit/explain"): "profit",
    ("POST", "/api/v1/profit/hypotheses"): "profit",
    ("POST", "/api/v1/profit/bridge"): "profit",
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
    account: Account, policy: str, request: Request, c: AppContainer
) -> str | None:
    if policy == "product-research":
        require_feature(account, FeatureCode.RESEARCH_USE)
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
    elif policy == "supply_chain_read":
        require_feature(account, FeatureCode.SUPPLY_CHAIN_VIEW)
        return Role.VIEWER
    elif policy in {"run", "resume", "replenish"}:
        role = derive_supply_chain_role(account, for_resume=policy == "resume")
        RBACGuard.require(role, "resume" if policy == "resume" else "run")
        return role
    elif policy == "approve":
        derive_supply_chain_role(account, for_approval=True)
        try:
            c.control_plane.get_approval(request.path_params["approval_id"])
        except KeyError as exc:
            raise HTTPException(404, "Unknown approval") from exc
        return None
    elif policy in {"service", "compliance"}:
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


def _stage_results(run: PipelineRunResult) -> list[dict[str, object]]:
    stages: list[dict[str, object]] = []
    for stage in PIPELINE_STAGE_ORDER:
        result = run.stage_results.get(stage)
        if result is None:
            status = "skipped"
        elif (
            result.error is not None
            or getattr(result.data, "failed", False)
            or (isinstance(result.data, Mapping) and result.data.get("failed"))
        ):
            status = "failed"
        else:
            status = "completed"
        stages.append(
            {
                "stage": stage.value,
                "status": status,
                "error": result.error if result else None,
                "data": _json_value(result.data) if result else None,
            }
        )
    return stages


def _redact_isolated(message: str) -> str:
    start, end = "<untrusted_customer_text>", "</untrusted_customer_text>"
    content = message.removeprefix(start).removesuffix(end)
    masked = html.escape(redact_pii(html.unescape(content)))
    return f"{start}{masked}{end}"


def _event(name: str, **data: object) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _stream(c: AppContainer, body: s.ProductResearchPipelineRequest) -> AsyncIterator[str]:
    loop = asyncio.get_running_loop()
    stages: asyncio.Queue[PipelineStage | None] = asyncio.Queue()
    params = body.additional_params.copy()
    if body.timeframe:
        params["timeframe"] = body.timeframe

    def emit(stage: PipelineStage) -> None:
        loop.call_soon_threadsafe(stages.put_nowait, stage)

    def run() -> PipelineRunResult:
        token = stage_listener.set(emit)
        try:
            return c.product_research_service.run_full_pipeline(
                body.keyword, body.marketplace, additional_params=params
            )
        finally:
            stage_listener.reset(token)
            loop.call_soon_threadsafe(stages.put_nowait, None)

    task = asyncio.create_task(asyncio.to_thread(run))
    try:
        sent = 0
        while (stage := await stages.get()) is not None:
            sent += 1
            yield _event("stage", index=sent, stage=stage.value)
        result = await task
        # Injected services may only expose the completed run.
        for index, item in enumerate(result.executed_stages[sent:], sent + 1):
            yield _event("stage", index=index, stage=item.value)
        stop = result.early_stop
        yield _event(
            "complete",
            early_stop=stop is not None,
            early_stop_reason=stop.reason_code if stop else None,
            report_markdown=result.report_markdown,
        )
    except Exception:
        yield _event("error", detail="Research failed")
    finally:
        task.cancel()


def create_app(
    container: AppContainer | None = None,
    *,
    knowledge_max_concurrent: int = 2,
    knowledge_queue_timeout_seconds: float = 5.0,
) -> FastAPI:
    c = container or build_default_container(
        knowledge_max_concurrent=knowledge_max_concurrent,
        knowledge_queue_timeout_seconds=knowledge_queue_timeout_seconds,
    )
    accounts = c.account_service
    inquiry_cache: tuple[ServiceComplianceService, ServiceComplianceGraphRunner] | None = None
    inquiry_lock = Lock()

    def active_customer_service() -> ServiceComplianceService:
        svc = c.service_compliance_service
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
        if policy == "public":
            return
        protected = policy in {"admin", "maintainer", "auth"}
        if not protected and "authorization" not in request.headers:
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
        account = accounts.authenticate_token(_bearer(request))
        request.state.account = account
        if policy == "admin":
            require_account_type(account, AccountType.ADMIN)
        elif policy == "maintainer":
            require_account_type(account, AccountType.MAINTAINER)
        elif not protected:
            request.state.credential = _authorize_business(account, policy, request, c)

    api = FastAPI(dependencies=[Depends(authorize)], swagger_ui_oauth2_redirect_url=None)
    api.state.container = c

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
        token, account = accounts.login(body.username, body.password.get_secret_value())
        return s.LoginResponse(access_token=token, account=s.AccountSummary.model_validate(account))

    @api.post("/api/v1/auth/logout")
    def logout(request: Request) -> dict[str, bool]:
        accounts.logout(_bearer(request))
        return {"ok": True}

    @api.get("/api/v1/auth/me")
    def me(request: Request) -> s.AccountSummary:
        return s.AccountSummary.model_validate(_actor(request))

    @api.get("/api/v1/admin/accounts")
    def account_list(request: Request) -> s.AccountList:
        actor = _actor(request)
        return s.AccountList(
            accounts=[s.AccountSummary.model_validate(a) for a in accounts.list_accounts(actor)],
            audit_entries=accounts.list_audit_entries(actor)[:50],
        )

    @api.post("/api/v1/admin/accounts")
    def create_account(request: Request, body: s.CreateBusinessAccount) -> s.AccountSummary:
        account = accounts.create_business_account(
            _actor(request),
            body.username,
            body.display_name,
            body.password.get_secret_value(),
            body.granted_features,
            body.approver_roles,
        )
        return s.AccountSummary.model_validate(account)

    @api.post("/api/v1/admin/accounts/{account_id}/features")
    def features(request: Request, account_id: str, body: s.FeatureAssignment) -> s.AccountSummary:
        account = accounts.assign_features(
            _actor(request), account_id, body.granted_features, body.approver_roles
        )
        return s.AccountSummary.model_validate(account)

    @api.post("/api/v1/admin/accounts/{account_id}/status")
    def status(request: Request, account_id: str, body: s.AccountStatus) -> s.AccountSummary:
        return s.AccountSummary.model_validate(
            accounts.set_account_active(_actor(request), account_id, body.is_active)
        )

    @api.get("/api/v1/maintainer/overview")
    def overview() -> s.MaintainerOverview:
        return s.MaintainerOverview(
            **health().model_dump(), policy_versions=c.control_plane.policy_registry.list_versions()
        )

    @api.exception_handler(PermissionDenied)
    async def forbidden(request: Request, exc: PermissionDenied) -> JSONResponse:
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
            settings=c.settings.safe_summary(),
            modules=list(dict.fromkeys(t.module for t in tools)),
            tools_count=len(tools),
        )

    @api.get("/api/v1/tools")
    def catalog(module: str | None = None) -> s.ToolListResponse:
        registry = c.tool_registry
        return s.ToolListResponse(
            tools=registry.list_all() if module is None else registry.list_by_module(module)
        )

    @api.post("/api/v1/product-research/chat")
    def chat(body: s.ProductResearchChatRequest) -> s.ProductResearchChatResponse:
        response = c.product_research_service.handle_query(body.query)
        run = response.pipeline_result
        tool = _json_value(response.tool_result)
        if tool is not None and not isinstance(tool, dict):
            raise TypeError("Expected a structured tool result")
        return s.ProductResearchChatResponse(
            intent=response.parsed_intent.intent.value,
            mode=response.route,
            answer=response.answer,
            tool_result=tool,
            early_stop_reason=run.early_stop.reason_code if run and run.early_stop else None,
            pipeline_stage_results=_stage_results(run) if run else [],
            pipeline_stages=[stage.value for stage in run.executed_stages] if run else [],
            report_markdown=run.report_markdown if run else "",
        )

    @api.post("/api/v1/product-research/pipeline/stream")
    async def stream(body: s.ProductResearchPipelineRequest) -> StreamingResponse:
        return StreamingResponse(
            _stream(c, body),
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
        case = (
            c.supply_cases.get(body.case_id)
            if body.case_id
            else next((v for v in c.supply_cases.values() if body.sku in (None, v.sku)), None)
        )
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
        if body.register is None:
            active = service.rollback_policy_version(body.version, actor_role=role)
        else:
            policy = PolicyVersion(version=body.version, **body.register.model_dump())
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
        return s.AuditDashboardResponse(
            total_count=report.total_count,
            records=report.records,
            by_outcome=dict(report.by_outcome),
            by_risk_level=dict(report.by_risk_level),
            by_policy_version=dict(report.by_policy_version),
        )

    @api.post("/api/v1/supply-chain/explain")
    def explain_supply(
        body: s.ExplainRunRequest | s.ExplainScenarioRequest, key: KeyHeader = None
    ) -> DecisionExplanation:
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
            existing_draft=case.service.draft_repo.get_by_idempotency_key(draft_key),
        )
        return service.explain_decision(decision, actor_role=role)

    @api.post("/api/v1/procurement/v2/plan")
    def procurement_v2_plan(body: s.ProcurementV2PlanRequest) -> object:
        try:
            result = c.procurement_v2_service.plan(**body.model_dump())
        except UnknownProcurementScenarioError as exc:
            raise HTTPException(404, "Unknown procurement scenario") from exc
        if any(
            issue.code == "currency_mismatch"
            for plan in result.plans
            for issue in plan.validation_issues
        ):
            raise HTTPException(422, "Budget currency requires a matching exchange rate")
        return _json_value(result)

    @api.post("/api/v1/supply-chain/runs")
    def start_run(
        body: s.SupplyChainReplenishRequest, key: KeyHeader = None
    ) -> s.SupplyChainRunResponse:
        role = authenticated_role(key)
        case = supply_scenario(body)
        checkpoint = case.service.run_end_to_end(
            case.sku,
            body.as_of or case.as_of,
            actor_role=role,
            idempotency_key=body.idempotency_key or uuid4().hex,
        )
        return s.SupplyChainRunResponse.model_validate(checkpoint, from_attributes=True)

    @api.post("/api/v1/supply-chain/runs/{run_id}/resume")
    def resume_run(
        run_id: str, body: s.SupplyChainResumeRequest | None = None, key: KeyHeader = None
    ) -> s.SupplyChainRunResponse:
        checkpoint = c.supply_chain_service.resume_run(
            run_id, actor_role=authenticated_role(key), as_of=body.as_of if body else None
        )
        return s.SupplyChainRunResponse.model_validate(checkpoint, from_attributes=True)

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
        try:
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
        actor_role = authenticated_role(key)
        case = supply_scenario(body)
        service = (
            c.supply_chain_service if case is next(iter(c.supply_cases.values())) else case.service
        )
        run = service.run_replenishment(
            sku_key=case.sku,
            as_of=body.as_of or case.as_of,
            idempotency_key=body.idempotency_key or case.key,
            actor_role=actor_role,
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
            suggested_qty=calc.suggested_qty if calc else None,
            stop_reason=d.stop_reason.value if d.stop_reason else None,
            requires_approval=approval,
        )

    @api.get("/api/v1/audit/ledger")
    def ledger() -> list[s.LedgerEntry]:
        return [
            s.LedgerEntry(
                record_id=r.record_id,
                policy_version=r.policy_version,
                action_type=r.action_type.value,
                decision=r.outcome.value,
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

    @api.post("/api/v1/profit/bridge")
    def bridge(body: s.ProfitBridgeRequest) -> s.ProfitBridgeResponse:
        results = c.profit_service.compute_order_profit_bridge(body.order_no)
        if len(results) != 1:
            raise ValueError("Expected a single golden order")
        response = s.ProfitBridgeResponse.model_validate(results[0])
        (summaries,) = c.profit_service.summarize_order_calibers(body.order_no)
        response.calibers = [s.Caliber.model_validate(item) for item in summaries]
        return response

    @api.post("/api/v1/profit/multi-sku")
    def multi_sku(body: s.MultiSkuProfitRequest) -> s.MultiSkuProfitResponse:
        summary = c.profit_service.compute_multi_sku_profit(body.order_nos)
        return s.MultiSkuProfitResponse.model_validate(summary)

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
        )

    @api.post("/api/v1/ads/diagnose")
    def diagnose(body: s.AdsFunnelRequest) -> s.AdsDiagnosisResponse:
        case, result = ads_metrics(body)
        return s.AdsDiagnosisResponse(
            groups=[case.service.diagnose_funnel(group) for group in result.groups],
            blocked_records=[s.BlockedRecord.model_validate(r) for r in result.blocked_records],
            is_partial=result.is_partial,
        )

    @api.post("/api/v1/ads/mode-decision")
    def mode_decision(body: s.AdsModeRequest) -> BusinessModelDecision:
        case, result = ads_metrics(body)
        if result.is_partial or len(result.groups) != 1:
            raise ValueError("Expected one complete currency and attribution group")
        return case.service.recommend_by_business_model(
            body.business_model,
            result.groups[0],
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

    @api.post("/api/v1/service/returns/root-cause")
    def root_cause(body: s.RootCauseRequest, key: KeyHeader = None) -> p1.ReturnRootCauseReport:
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
            return active_customer_service().analyze_return_root_cause(
                records,
                dimension=body.dimension,
                fulfilled_by_slice=body.fulfilled_by_slice,
                window_label=body.window_label,
                min_fulfilled_sample=body.min_fulfilled_sample,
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
            return active_customer_service().audit_historical_conclusion(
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


app = create_app()
