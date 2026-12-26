"""Typed JSON contracts shared by the local and HTTP workbenches."""

from types import TracebackType
from typing import NotRequired, Self, TypeVar

import httpx
from fastapi.testclient import TestClient
from pydantic import TypeAdapter
from typing_extensions import TypedDict

from jun_commerce.domain.shared.control_plane import Role
from jun_commerce.infrastructure.knowledge.service_compliance_golden import (
    load_golden_service_cases,
)
from jun_commerce.interfaces.api import schemas as s

T = TypeVar("T")
Row = dict[str, object]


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
    suggested_qty: int | None
    stop_reason: str | None
    requires_approval: bool


class Scope(TypedDict):
    caliber: str
    items: list[Row]


class Bridge(TypedDict):
    order_no: str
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


class WorkbenchApiClient:
    def __init__(self, base_url: str | None = None) -> None:
        self._client: httpx.Client | TestClient
        if base_url is None:
            from jun_commerce.interfaces.api.app import create_app

            self._client = TestClient(create_app(), follow_redirects=False)
        else:
            url = httpx.URL(base_url)
            if url.scheme not in ("http", "https") or not url.host or url.userinfo:
                raise ValueError("无效服务地址")
            self._client = httpx.Client(base_url=url, timeout=30, follow_redirects=False)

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
        self._client.close()

    def _request(
        self,
        path: str,
        schema: type[T],
        body: s.RequestModel | None = None,
        *,
        module: str | None = None,
        key: str | None = None,
    ) -> T:
        if body is None:
            response = self._client.get(
                path, params={"module": module} if module is not None else {}
            )
        else:
            response = self._client.post(
                path,
                json=body.model_dump(mode="json", exclude_none=True),
                headers={"X-API-Key": key} if key is not None else {},
            )
        # Starlette's TestClient may return an httpx2 response.
        if response.status_code >= 400 and not isinstance(response, httpx.Response):
            raise httpx.HTTPStatusError(
                f"Client error '{response.status_code}'",
                request=httpx.Request("POST" if body is not None else "GET", str(response.url)),
                response=httpx.Response(response.status_code, content=response.content),
            )
        response.raise_for_status()
        adapter: TypeAdapter[T] = TypeAdapter(schema)
        return adapter.validate_json(response.content)

    def health(self) -> Health:
        return self._request("/health", Health)

    def list_tools(self, module: str | None = None) -> Catalog:
        return self._request("/api/v1/tools", Catalog, module=module)

    def research_chat(self, query: str) -> Chat:
        return self._request(
            "/api/v1/product-research/chat", Chat, s.ProductResearchChatRequest(query=query)
        )

    def supply_chain_replenish(self, sku: str | None = None, api_key: str = "planner-key") -> Plan:
        return self._request(
            "/api/v1/supply-chain/replenish",
            Plan,
            s.SupplyChainReplenishRequest(sku=sku),
            key=api_key,
        )

    def audit_ledger(self) -> list[Row]:
        return self._request("/api/v1/audit/ledger", list[Row])

    def profit_bridge(self, order_no: str | None = None) -> Bridge:
        body = (
            s.ProfitBridgeRequest()
            if order_no is None
            else s.ProfitBridgeRequest(order_no=order_no)
        )
        return self._request("/api/v1/profit/bridge", Bridge, body)

    def ads_funnel(self, case_id: str | None = None) -> Funnel:
        return self._request("/api/v1/ads/funnel", Funnel, s.AdsFunnelRequest(case_id=case_id))

    def service_inquiry(
        self,
        message: str,
        api_key: str,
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
        api_key: str,
        *,
        limit: int = 5,
        region: str | None = None,
        category: str | None = None,
    ) -> Search:
        body = s.KnowledgeSearchRequest(query=query, limit=limit, region=region, category=category)
        return self._request("/data-lab/knowledge/search", Search, body, key=api_key)
