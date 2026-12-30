"""Typed JSON contracts shared by the local and HTTP workbenches."""

from collections.abc import Callable, Mapping, Sequence
from datetime import date
from types import TracebackType
from typing import Any, Literal, NotRequired, Self, TypeVar
from urllib.parse import quote, urlsplit

import httpx
from fastapi.testclient import TestClient
from pydantic import TypeAdapter
from typing_extensions import TypedDict

from jun_commerce.application.purchase_plans import ScreenedCatalog
from jun_commerce.application.research_history import RecordPage, Snapshot
from jun_commerce.application.service_cases import (
    Case,
    CaseAction,
    CaseLink,
    CasePage,
    CaseQuery,
    CaseSummary,
    ChatTurn,
)
from jun_commerce.domain.procurement_v2.models import ProfitMetric
from jun_commerce.domain.shared.control_plane import Role
from jun_commerce.infrastructure.knowledge.service_compliance_golden import (
    load_golden_service_cases,
)
from jun_commerce.interfaces.api import LLM_PATHS
from jun_commerce.interfaces.api import schemas as s

T = TypeVar("T")
Row = dict[str, object]
# A single online stage can include retries and several product detail lookups.
_RESEARCH_TIMEOUT = (30.0, 600.0, 30.0, 30.0)
# A customer inquiry can involve classification, rewriting and tone selection.
_LLM_TIMEOUT = (30.0, 300.0, 30.0, 30.0)


class Health(TypedDict):
    status: str
    settings: Row
    modules: list[str]
    tools_count: int
    golden_ready: bool


class Catalog(TypedDict):
    tools: list[Row]


class Chat(TypedDict):
    intent: str
    intent_source: NotRequired[str | None]
    keyword: NotRequired[str]
    marketplace: NotRequired[str | None]
    additional_params: NotRequired[dict[str, str]]
    mode: str
    answer: str
    tool_result: Row | None
    early_stop_reason: str | None
    pipeline_stages: list[str]
    report_markdown: str


class Plan(TypedDict):
    sku: str
    as_of: str
    status: str
    net_gap: str | None
    open_purchase_qty: NotRequired[int]
    pending_approval_qty: NotRequired[int]
    remaining_gap: NotRequired[str | None]
    suggested_qty: int | None
    stop_reason: str | None
    requires_approval: bool


class Scope(TypedDict):
    caliber: str
    items: list[Row]


class Bridge(TypedDict):
    order_no: str
    sku_key: NotRequired[str]
    gross_sales: NotRequired[str]
    cogs_cny: NotRequired[str | None]
    cogs_usd: NotRequired[str | None]
    fx_metadata: NotRequired[Row | None]
    currency: str
    as_of: str
    business_date: str
    caliber_version: str
    net_sales: str
    contribution_profit: str | None
    contribution_rate: str | None
    contribution_rate_display: str | None
    deduction_scope: Scope
    stop_reason: str | None
    note: str | None
    calibers: list[Row]


class SkuProfit(TypedDict):
    lines: list[Bridge]
    summary: Row


class Funnel(TypedDict):
    observation_cutoff: str
    groups: list[Row]
    blocked_records: list[Row]
    is_partial: bool


class Inquiry(TypedDict):
    intent: NotRequired[str | None]
    secondary_intents: NotRequired[list[str]]
    route: NotRequired[str]
    next_action: NotRequired[str]
    used_fallback: NotRequired[bool]
    isolated_message: str
    injection_detected: bool
    safety_escalated: bool
    triage_category: NotRequired[str | None]
    triage_next_steps: NotRequired[str | None]
    prohibited_actions: NotRequired[list[str]]
    handoff_required: bool
    handoff_reason: str | None
    hits_count: int
    rule_conflicts: list[str]


class Search(TypedDict):
    hits: list[Row]
    filtered_out_rule_ids: list[str]
    rule_conflicts: list[str]


def golden_service_key() -> str:
    roles = load_golden_service_cases().api_keys
    return next(key for key, role in roles.items() if role is Role.CS_AGENT)


def _golden_cli_key() -> str | None:
    # Only the in-process golden commands run without an interactive login.
    from typer._click.globals import get_current_context

    context = get_current_context(silent=True)
    if context is None:
        return None
    callback = context.command.callback
    if callback is None or callback.__module__ != "jun_commerce.interfaces.cli.main":
        return None
    return {"profit": "finance-analyst-key", "ads": "ads-operator-key"}.get(callback.__name__)


def _segment(value: str) -> str:
    if not value.strip() or value in (".", "..") or "/" in value or "\\" in value:
        raise ValueError("无效编号")
    return quote(value, safe="")


def validate_remote_base_url(base_url: str) -> tuple[httpx.URL, bool]:
    if not base_url or any(ch.isspace() or ord(ch) < 32 for ch in base_url):
        raise ValueError("无效服务地址")
    try:
        # Validate the original port spelling before HTTPX normalizes it.
        netloc = urlsplit(base_url).netloc
        if "@" in netloc:
            raise ValueError("无效服务地址")
        raw_port = None
        if netloc.startswith("["):
            _, closing, remainder = netloc.partition("]")
            if not closing or (remainder and not remainder.startswith(":")):
                raise ValueError("无效服务地址")
            if remainder:
                raw_port = remainder[1:]
        elif ":" in netloc:
            if netloc.count(":") != 1:
                raise ValueError("无效服务地址")
            raw_port = netloc.rsplit(":", 1)[1]
        if raw_port is not None and (
            not raw_port
            or raw_port.startswith("0")
            or not (raw_port.isascii() and raw_port.isdigit())
            or not 1 <= int(raw_port) <= 65535
        ):
            raise ValueError("无效服务地址")
        url = httpx.URL(base_url)
        host = url.host.lower().rstrip(".")
    except (httpx.InvalidURL, ValueError):
        raise ValueError("无效服务地址") from None
    if url.port is not None and not 1 <= url.port <= 65535:
        raise ValueError("无效服务地址")
    if url.scheme not in ("http", "https") or not host or url.userinfo or url.query or url.fragment:
        raise ValueError("无效服务地址")
    if url.scheme == "http" and host not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("远程服务地址必须使用 HTTPS，仅本机回环地址允许 HTTP")
    return url, url.scheme == "http"


class WorkbenchApiClient:
    def __init__(
        self,
        base_url: str | None = None,
        bearer_token: str | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.offline = base_url is None
        self._cli_key = _golden_cli_key() if self.offline and bearer_token is None else None
        self._client: httpx.Client | TestClient
        if base_url is None:
            from jun_commerce.interfaces.api.app import create_app

            self._client = TestClient(create_app(), follow_redirects=False)
        else:
            url, is_loopback_http = validate_remote_base_url(base_url)
            self._client = httpx.Client(
                base_url=url,
                timeout=30,
                follow_redirects=False,
                verify=True,
                trust_env=not is_loopback_http,
                transport=transport,
            )
        self.bearer_token = bearer_token

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self.clear_token()
        self._client.close()

    def _request(
        self,
        path: str,
        schema: type[T],
        body: s.RequestModel | Row | None = None,
        *,
        module: str | None = None,
        case_id: str | None = None,
        query: dict[str, str] | None = None,
        key: str | None = None,
        method: Literal["POST", "PUT"] = "POST",
    ) -> T:
        headers = (
            {"X-API-Key": key}
            if path.startswith("/data-lab/") and key is not None
            else self._headers(key)
        )
        if body is None:
            params = dict(query or {})
            if module is not None:
                params["module"] = module
            if case_id is not None:
                params["case_id"] = case_id
            response = self._client.get(path, headers=headers, params=params)
        else:
            payload = (
                body
                if isinstance(body, dict)
                else body.model_dump(mode="json", exclude_unset=True, by_alias=True)
            )
            if method == "PUT":
                response = self._client.put(path, headers=headers, json=payload)
            elif path in LLM_PATHS and isinstance(self._client, httpx.Client):
                timeout = (
                    _RESEARCH_TIMEOUT
                    if isinstance(body, s.ProductResearchChatRequest)
                    else _LLM_TIMEOUT
                )
                response = self._client.post(path, headers=headers, json=payload, timeout=timeout)
            else:
                response = self._client.post(path, headers=headers, json=payload)
        self._check(
            response.status_code,
            path,
            "GET" if body is None else method,
            response.headers.get("Retry-After"),
        )
        adapter: TypeAdapter[T] = TypeAdapter(schema)
        return adapter.validate_json(response.content)

    def health(self) -> Health:
        return self._request("/health", Health)

    def list_tools(self, module: str | None = None) -> Catalog:
        return self._request("/api/v1/tools", Catalog, module=module)

    def research_handoff(self, payload: Mapping[str, object]) -> dict[str, Any]:
        return self._request("/api/v1/product-research/handoff", Row, dict(payload))

    def save_research_history(self, item: Snapshot, kind: str, status: str) -> None:
        self._request(
            "/api/v1/product-research/history",
            Row,
            {"snapshot": item.model_dump(mode="json"), "kind": kind, "status": status},
        )

    def search_research_history(
        self,
        keyword: str = "",
        kind: str = "",
        market: str = "",
        number: int = 1,
        page_size: int | None = 10,
    ) -> RecordPage:
        return self._request(
            "/api/v1/product-research/history/search",
            RecordPage,
            {
                "keyword": keyword,
                "kind": kind,
                "market": market,
                "number": number,
                "page_size": page_size,
            },
        )

    def read_research_history(self, record_id: str) -> Snapshot | None:
        try:
            return self._request(
                f"/api/v1/product-research/history/{_segment(record_id)}", Snapshot
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return None
            raise

    def research_chat(self, query: str) -> Chat:
        return self._request(
            "/api/v1/product-research/chat", Chat, s.ProductResearchChatRequest(query=query)
        )

    def procurement_v2_plan(
        self,
        query: str,
        *,
        scenario_id: str | None = None,
        as_of: date | None = None,
        sku_keys: list[str] | None = None,
        budget_currency: str | None = None,
        profit_metric: str | None = None,
        api_key: str | None = None,
    ) -> dict[str, Any]:
        body = s.ProcurementV2PlanRequest(
            query=query,
            scenario_id=scenario_id,
            as_of=as_of,
            sku_keys=sku_keys,
            budget_currency=budget_currency,
            profit_metric=ProfitMetric(profit_metric) if profit_metric is not None else None,
        )
        return self._request("/api/v1/procurement/v2/plan", dict[str, Any], body, key=api_key)

    def operations(self, endpoint: str, **fields: object) -> dict[str, Any]:
        return self._request("/api/v1/operations/" + _segment(endpoint), dict[str, Any], fields)

    def operations_evidence_import(self, **fields: object) -> dict[str, Any]:
        return self._request("/api/v1/operations/evidence/import", dict[str, Any], fields)

    def operations_evidence_list(self, store_id: str, month: str) -> dict[str, Any]:
        return self._request(
            "/api/v1/operations/evidence/list", dict[str, Any], dict(store_id=store_id, month=month)
        )

    def operations_search_policy_get(self, store_id: str) -> dict[str, Any]:
        return self._request(
            "/api/v1/operations/search-policy/get", dict[str, Any], dict(store_id=store_id)
        )

    def operations_search_policy_upsert(self, **fields: object) -> dict[str, Any]:
        return self._request("/api/v1/operations/search-policy/upsert", dict[str, Any], fields)

    def admin_get_runtime_config(self) -> Row:
        return self._request("/api/v1/admin/runtime-config", Row)

    def admin_update_runtime_config(self, **fields: object) -> Row:
        return self._request("/api/v1/admin/runtime-config", Row, fields, method="PUT")

    def data_lab_knowledge_status(self, *, api_key: str | None = None) -> Row:
        return self._request("/data-lab/knowledge/status", Row, key=api_key)

    def data_lab_documents(self, *, api_key: str | None = None) -> Row:
        return self._request("/data-lab/documents", Row, key=api_key)

    def data_lab_document(self, name: str, *, api_key: str | None = None) -> bytes:
        path = "/data-lab/documents/" + _segment(name)
        response = self._client.get(
            path, headers={"X-API-Key": api_key} if api_key is not None else {}
        )
        self._check(response.status_code, path, "GET", response.headers.get("Retry-After"))
        return response.content

    def data_lab_warehouse_tables(self, *, api_key: str | None = None) -> Row:
        return self._request("/data-lab/warehouse/tables", Row, key=api_key)

    def procurement_plans(self) -> list[Row]:
        return self._request("/api/v1/procurement/plans", list[Row])

    def procurement_catalog(self) -> list[Row]:
        return self._request("/api/v1/procurement/catalog", list[Row])

    def supplier_screening(self) -> ScreenedCatalog:
        return self._request(
            "/api/v1/procurement/catalog", ScreenedCatalog, query={"include_screening": "true"}
        )

    def create_plan(self, body: Row) -> Row:
        return self._request("/api/v1/procurement/plans", Row, body)

    def change_plan(self, plan_id: str, action: str, body: Row) -> Row:
        if action not in {"edit", "submit", "execute", "withdraw"}:
            raise ValueError("Invalid plan action")
        return self._request(f"/api/v1/procurement/plans/{_segment(plan_id)}/{action}", Row, body)

    def supply_chain_replenish(self, sku: str | None = None, api_key: str | None = None) -> Plan:
        return self._request(
            "/api/v1/supply-chain/replenish",
            Plan,
            s.SupplyChainReplenishRequest(sku=sku),
            key=api_key,
        )

    def stock_overview(self, case_id: str | None = None) -> list[s.StockPreview]:
        return self._request("/api/v1/supply-chain/overview", list[s.StockPreview], case_id=case_id)

    def audit_ledger(self) -> list[Row]:
        return self._request("/api/v1/audit/ledger", list[Row])

    def profit_bridge(self, order_no: str | None = None) -> Bridge:
        body = (
            s.ProfitBridgeRequest()
            if order_no is None
            else s.ProfitBridgeRequest(order_no=order_no)
        )
        return self._request("/api/v1/profit/bridge", Bridge, body, key=self._cli_key)

    def profit_sku(self, **fields: object) -> SkuProfit:
        body = s.SkuProfitRequest.model_validate(fields)
        return self._request("/api/v1/profit/sku", SkuProfit, body)

    def profit_preview(self, **fields: object) -> Bridge:
        body = s.ProfitDetailRequest.model_validate(fields)
        return self._request("/api/v1/profit/preview", Bridge, body)

    def ads_funnel(self, case_id: str | None = None, **fields: object) -> Funnel:
        body = s.AdsFunnelRequest.model_validate({"case_id": case_id, **fields})
        return self._request("/api/v1/ads/funnel", Funnel, body, key=self._cli_key)

    def service_inquiry(
        self,
        message: str,
        api_key: str | None = None,
        *,
        session_id: str = "demo",
        region: str | None = None,
        category: str | None = None,
        model: str = "",
        batch: str = "",
        usage_context: str = "",
    ) -> Inquiry:
        body = s.ServiceInquiryRequest(
            message=message,
            session_id=session_id,
            region=region,
            category=category,
            model=model,
            batch=batch,
            usage_context=usage_context,
        )
        return self._request("/api/v1/service/inquiry", Inquiry, body, key=api_key)

    def knowledge_search(
        self,
        query: str,
        api_key: str | None = None,
        *,
        limit: int = 5,
        region: str | None = None,
        category: str | None = None,
    ) -> Search:
        body = s.KnowledgeSearchRequest(query=query, limit=limit, region=region, category=category)
        return self._request("/data-lab/knowledge/search", Search, body, key=api_key)

    def set_token(self, token: str) -> None:
        self._cli_key = None
        self.bearer_token = token

    def clear_token(self) -> None:
        self._cli_key = None
        self.bearer_token = None

    def _headers(self, key: str | None = None) -> dict[str, str]:
        if self.bearer_token is not None:
            return {"Authorization": f"Bearer {self.bearer_token}"}
        return {"X-API-Key": key} if key is not None else {}

    @staticmethod
    def _check(status: int, path: str, method: str, retry: str | None = None) -> None:
        if not 200 <= status < 300:
            request = httpx.Request(method, path)
            headers = {}
            if status == 429 and retry and len(retry) <= 6 and retry.isascii() and retry.isdigit():
                headers["Retry-After"] = str(max(1, int(retry)))
            raise httpx.HTTPStatusError(
                f"HTTP {status}",
                request=request,
                response=httpx.Response(status, request=request, headers=headers),
            )

    def login(self, username: str, password: str) -> Row:
        self.clear_token()
        result = self._request(
            "/api/v1/auth/login", Row, {"username": username, "password": password}
        )
        token = result.pop("access_token", None)
        if not isinstance(token, str) or not token or not isinstance(result.get("account"), dict):
            raise ValueError("无效登录响应")
        self.set_token(token)
        return {"account": result["account"]}

    def change_password(self, current_password: str, new_password: str) -> None:
        self._request(
            "/api/v1/auth/change-password",
            Row,
            {"current_password": current_password, "new_password": new_password},
        )

    def admin_reset_password(self, account_id: str, new_password: str) -> None:
        self._request(
            f"/api/v1/admin/accounts/{_segment(account_id)}/password",
            Row,
            {"new_password": new_password},
        )

    def logout(self) -> None:
        try:
            self._request("/api/v1/auth/logout", Row, {})
        finally:
            self.clear_token()

    def me(self) -> Row:
        return self._request("/api/v1/auth/me", Row)

    def admin_list_accounts(self) -> Row:
        return self._request("/api/v1/admin/accounts", Row)

    def admin_create_account(
        self,
        username: str,
        display_name: str,
        password: str,
        granted_features: Sequence[str],
        approver_roles: Sequence[str] = (),
    ) -> Row:
        return self._request(
            "/api/v1/admin/accounts",
            Row,
            {
                "username": username,
                "display_name": display_name,
                "password": password,
                "granted_features": list(granted_features),
                "approver_roles": list(approver_roles),
            },
        )

    def admin_assign_features(
        self, account_id: str, granted_features: Sequence[str], approver_roles: Sequence[str] = ()
    ) -> Row:
        return self._request(
            f"/api/v1/admin/accounts/{_segment(account_id)}/features",
            Row,
            {"granted_features": list(granted_features), "approver_roles": list(approver_roles)},
        )

    def admin_set_account_status(self, account_id: str, is_active: bool) -> Row:
        return self._request(
            f"/api/v1/admin/accounts/{_segment(account_id)}/status", Row, {"is_active": is_active}
        )

    def maintainer_overview(self) -> Row:
        return self._request("/api/v1/maintainer/overview", Row)

    def research_profit(self, market: str, params: dict[str, str]) -> Row:
        body = s.ResearchProfitRequest.model_validate({**params, "marketplace": market})
        return self._request("/api/v1/product-research/profit", Row, body)

    def research_pipeline_stream(
        self,
        keyword: str,
        marketplace: str = "US",
        timeframe: str | None = None,
        *,
        additional_params: dict[str, str] | None = None,
        on_event: Callable[[Row], None] | None = None,
        target_profit_margin: str | None = None,
        include_details: bool = False,
        paid_request_limit: int = 0,
        use_llm: bool = True,
    ) -> list[Row]:
        path = "/api/v1/product-research/pipeline/stream"
        body = s.ProductResearchPipelineRequest.model_validate(
            dict(
                keyword=keyword,
                marketplace=marketplace,
                timeframe=timeframe,
                additional_params=additional_params or {},
                target_profit_margin=target_profit_margin,
                include_details=include_details,
                paid_request_limit=paid_request_limit,
                use_llm=use_llm,
            )
        )
        events: list[Row] = []
        with self._client.stream(
            "POST",
            path,
            json=body.model_dump(
                mode="json",
                exclude_none=True,
                exclude={"include_details"} if not include_details else set(),
            ),
            headers=self._headers(),
            timeout=_RESEARCH_TIMEOUT,
        ) as response:
            self._check(response.status_code, path, "POST")
            name = "message"
            lines: list[str] = []
            for line in response.iter_lines():
                if line.startswith("event:"):
                    name = line[6:].strip()
                elif line.startswith("data:"):
                    lines.append(line[5:].lstrip())
                elif not line and lines:
                    event: Row = {
                        "event": name,
                        "data": TypeAdapter(Row).validate_json("\n".join(lines)),
                    }
                    events.append(event)
                    if on_event:
                        on_event(event)
                    name = "message"
                    lines.clear()
        return events

    def supply_chain_run(self, sku: str | None = None, **fields: object) -> Row:
        if sku is not None:
            fields["sku"] = sku
        body = s.SupplyChainReplenishRequest.model_validate(fields)
        return self._request("/api/v1/supply-chain/runs", Row, body)

    def supply_chain_resume(self, run_id: str, as_of: str | None = None, **fields: object) -> Row:
        if as_of is not None:
            fields["as_of"] = as_of
        body = s.SupplyChainResumeRequest.model_validate(fields)
        return self._request(f"/api/v1/supply-chain/runs/{_segment(run_id)}/resume", Row, body)

    def pending_purchases(self) -> list["s.PendingPurchase"]:
        # Streamlit can reload this module while a sibling API module is still cached.
        # Keep the approval contract out of the login path, but always validate the response.
        from jun_commerce.interfaces.api.schemas import PendingPurchase

        return self._request("/api/v1/approvals/pending-purchases", list[PendingPurchase])

    def approve_or_reject(
        self, approval_id: str, decision: str, reason: str | None = None, **fields: object
    ) -> Row:
        fields["decision"] = decision
        if reason is not None:
            fields["reason"] = reason
        body = s.ApprovalDecisionRequest.model_validate(fields)
        return self._request(f"/api/v1/approvals/{_segment(approval_id)}/decide", Row, body)

    def supply_chain_audit_dashboard(self, **fields: object) -> Row:
        body = s.AuditDashboardRequest.model_validate(fields)
        return self._request("/api/v1/supply-chain/audit-dashboard", Row, body)

    def supply_chain_policy_replay(self, **fields: object) -> list[Row]:
        body = s.PolicyReplayRequest.model_validate(fields)
        return self._request("/api/v1/supply-chain/policies/replay", list[Row], body)

    def supply_chain_policy_rollback(self, version: str, **fields: object) -> Row:
        fields["version"] = version
        body = s.PolicyRollbackRequest.model_validate(fields)
        return self._request("/api/v1/supply-chain/policies/rollback", Row, body)

    def supply_chain_autonomy(self, autonomy_level: str, **fields: object) -> Row:
        fields["autonomy_level"] = autonomy_level
        body = s.AutonomyRequest.model_validate(fields)
        return self._request("/api/v1/supply-chain/autonomy", Row, body)

    def supply_chain_explain(self, run_id: str | None = None, **fields: object) -> Row:
        if run_id is not None:
            fields["run_id"] = run_id
        body = (
            s.ExplainRunRequest if run_id is not None else s.ExplainScenarioRequest
        ).model_validate(fields)
        return self._request("/api/v1/supply-chain/explain", Row, body)

    def profit_reconcile(self, **fields: object) -> Row:
        body = s.ReconciliationRequest.model_validate(fields)
        return self._request("/api/v1/profit/reconcile", Row, body)

    def profit_refund_evidence(self, **fields: object) -> Row:
        body = s.RefundEvidenceRequest.model_validate(fields)
        return self._request("/api/v1/profit/refund-evidence", Row, body)

    def profit_multi_sku(self, order_nos: Sequence[str], **fields: object) -> Row:
        fields["order_nos"] = order_nos
        body = s.MultiSkuProfitRequest.model_validate(fields)
        return self._request("/api/v1/profit/multi-sku", Row, body)

    def profit_sensitivity(
        self,
        order_no: str | None = None,
        delta: str | None = None,
        currency: str | None = None,
        **fields: object,
    ) -> list[Row]:
        if order_no is not None:
            fields["order_no"] = order_no
        if delta is not None:
            fields["delta"] = delta
        if currency is not None:
            fields["currency"] = currency
        body = s.SensitivityRequest.model_validate(fields)
        return self._request("/api/v1/profit/sensitivity", list[Row], body)

    def profit_dispute(self, **fields: object) -> Row:
        body = s.FeeDisputeRequest.model_validate(fields)
        return self._request("/api/v1/profit/dispute", Row, body)

    def profit_month_end_refresh(self, **fields: object) -> Row:
        body = s.MonthEndRefreshRequest.model_validate(fields)
        return self._request("/api/v1/profit/month-end-refresh", Row, body)

    def profit_explain(self, order_nos: Sequence[str], **fields: object) -> Row:
        fields["order_nos"] = order_nos
        body = s.FinancialExplanationRequest.model_validate(fields)
        return self._request("/api/v1/profit/explain", Row, body)

    def profit_hypotheses(self, **fields: object) -> Row:
        body = s.DiscrepancyHypothesesRequest.model_validate(fields)
        return self._request("/api/v1/profit/hypotheses", Row, body)

    def ads_drilldown(self, campaign_id: str, dimension: str, **fields: object) -> Row:
        fields["campaign_id"] = campaign_id
        fields["dimension"] = dimension
        body = s.AdsDrilldownRequest.model_validate(fields)
        return self._request("/api/v1/ads/drilldown", Row, body)

    def ads_diagnose(self, case_id: str | None = None, **fields: object) -> Row:
        if case_id is not None:
            fields["case_id"] = case_id
        body = s.AdsFunnelRequest.model_validate(fields)
        return self._request("/api/v1/ads/diagnose", Row, body)

    def ads_mode_decision(self, business_model: str, **fields: object) -> Row:
        fields["business_model"] = business_model
        body = s.AdsModeRequest.model_validate(fields)
        return self._request("/api/v1/ads/mode-decision", Row, body)

    def ads_breakeven(self, **fields: object) -> Row:
        body = s.AdsBreakevenRequest.model_validate(fields)
        return self._request("/api/v1/ads/breakeven", Row, body)

    def ads_inventory_card(self, **fields: object) -> Row:
        body = s.AdsInventoryCardRequest.model_validate(fields)
        return self._request("/api/v1/ads/inventory-card", Row, body)

    def ads_brand_split(self, brand_terms: Sequence[str], **fields: object) -> Row:
        fields["brand_terms"] = brand_terms
        body = s.AdsBrandSplitRequest.model_validate(fields)
        return self._request("/api/v1/ads/brand-split", Row, body)

    def ads_search_term_review(self, search_terms: Sequence[str], **fields: object) -> list[Row]:
        fields["search_terms"] = search_terms
        body = s.AdsSearchReviewRequest.model_validate(fields)
        return self._request("/api/v1/ads/search-term-review", list[Row], body)

    def ads_data_quality(self, case_id: str, **fields: object) -> Row:
        fields["case_id"] = case_id
        body = s.AdsQualityRequest.model_validate(fields)
        return self._request("/api/v1/ads/data-quality", Row, body)

    def ads_experiments(self, **fields: object) -> Row:
        body = s.AdsExperimentRequest.model_validate(fields)
        return self._request("/api/v1/ads/experiments", Row, body)

    def ads_experiment_preview(self, **fields: object) -> Row:
        body = s.AdsExperimentRequest.model_validate(fields)
        return self._request("/api/v1/ads/experiments/preview", Row, body)

    def service_cases(self) -> list[CaseSummary]:
        return self._request("/api/v1/service/cases", list[CaseSummary])

    def service_page(self, query: CaseQuery) -> CasePage:
        return self._request(
            "/api/v1/service/cases/search", CasePage, query.model_dump(mode="json")
        )

    def service_links(self, case_id: str) -> list[CaseLink]:
        return self._request(f"/api/v1/service/cases/{_segment(case_id)}/links", list[CaseLink])

    def service_case(self, case_id: str) -> Case:
        return self._request("/api/v1/service/cases/" + _segment(case_id), Case)

    def service_record(self, command: CaseAction) -> Case:
        body = command.model_dump(mode="json", exclude_unset=True)
        return self._request("/api/v1/service/cases", Case, body)

    def service_turn(self, command: ChatTurn) -> Case:
        body = command.model_dump(mode="json", exclude_unset=True)
        return self._request("/api/v1/service/conversations/turn", Case, body)

    def service_draft(self, message: str, **fields: object) -> Row:
        fields["message"] = message
        body = s.CustomerDraftRequest.model_validate(fields)
        return self._request("/api/v1/service/draft", Row, body)

    def service_returns_root_cause(
        self,
        records: Sequence[Row],
        dimension: str,
        fulfilled_by_slice: Row,
        window_label: str,
        **fields: object,
    ) -> Row:
        fields["records"] = records
        fields["dimension"] = dimension
        fields["fulfilled_by_slice"] = fulfilled_by_slice
        fields["window_label"] = window_label
        body = s.ObservedRootCauseRequest.model_validate(fields)
        return self._request("/api/v1/service/returns/root-cause", Row, body)

    def service_apparel_sizing(self, **fields: object) -> Row:
        body = s.ApparelSizingRequest.model_validate(fields)
        return self._request("/api/v1/service/apparel-sizing", Row, body)

    def service_compliance_precheck(self, **fields: object) -> Row:
        body = s.CompliancePrecheckRequest.model_validate(fields)
        return self._request("/api/v1/service/compliance-precheck", Row, body)

    def service_privacy_check(self, text: str, **fields: object) -> Row:
        fields["text"] = text
        body = s.PrivacyCheckRequest.model_validate(fields)
        return self._request("/api/v1/service/privacy-check", Row, body)

    def service_history_audit(self, **fields: object) -> Row:
        body = s.HistoryAuditRequest.model_validate(fields)
        return self._request("/api/v1/service/history-audit", Row, body)

    def service_multilingual(self, **fields: object) -> Row:
        body = s.MultilingualRequest.model_validate(fields)
        return self._request("/api/v1/service/multilingual", Row, body)

    def service_metrics(self, records: Sequence[Row], **fields: object) -> Row:
        fields["records"] = records
        body = s.ServiceMetricsRequest.model_validate(fields)
        return self._request("/api/v1/service/metrics", Row, body)
