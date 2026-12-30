import logging
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import date
from math import ceil, isfinite
from threading import BoundedSemaphore
from typing import cast

from jun_commerce.application.account_service import AccountService
from jun_commerce.application.ads_operations_service import AdsOperationsService
from jun_commerce.application.checkpoint import InMemoryCheckpointStore
from jun_commerce.application.procurement_v2_service import ProcurementV2Service
from jun_commerce.application.product_research_service import ProductResearchService
from jun_commerce.application.profit_reconciliation_service import ProfitReconciliationService
from jun_commerce.application.service_compliance_service import ServiceComplianceService
from jun_commerce.application.supply_chain_service import SupplyChainService
from jun_commerce.config import RESEARCH_MAX_PAID_REQUESTS_CEILING, AccountSettings, Settings
from jun_commerce.domain.product_research.models import (
    ParsedIntent,
    PipelineStage,
    ProfitInput,
    ToolResult,
)
from jun_commerce.domain.service_compliance.ports import ApiKeyRoleResolverPort
from jun_commerce.domain.shared.accounts import AccountStorageError, AccountType
from jun_commerce.domain.shared.control_plane import ControlPlane, Role
from jun_commerce.domain.shared.fx import ExchangeRate
from jun_commerce.domain.shared.ports import LLMPort
from jun_commerce.domain.shared.tools import ToolRegistry, build_default_tool_registry
from jun_commerce.domain.supply_chain.models import ReplenishmentDraft
from jun_commerce.domain.supply_chain.supplier_scoring import (
    SupplierExclusion,
    SupplierSelectionResult,
)
from jun_commerce.infrastructure.erp import (
    ERPAdTrafficRepository,
    ERPStubAdapter,
    JunCommerceERPAdapter,
    build_erp_adapter,
    validate_erp_base_url,
)
from jun_commerce.infrastructure.erp.procurement_snapshot import screen_prices
from jun_commerce.infrastructure.erp.refund_evidence import ERPRefundEvidenceAdapter
from jun_commerce.infrastructure.knowledge import InMemoryApiKeyRoleResolver
from jun_commerce.infrastructure.knowledge.service_compliance_golden import (
    build_service_compliance_from_golden,
    load_golden_service_cases,
)
from jun_commerce.infrastructure.llm.openai_compatible import LLMProviderError, build_llm_adapter
from jun_commerce.infrastructure.llm.stub import StubLLMAdapter
from jun_commerce.infrastructure.repositories.accounts_golden import golden_accounts
from jun_commerce.infrastructure.repositories.accounts_memory import ScryptPasswordHasher
from jun_commerce.infrastructure.repositories.accounts_postgres import (
    PostgresAccountWork,
    initialize_accounts,
)
from jun_commerce.infrastructure.repositories.ads_operations_golden import (
    build_ads_p1_service_from_golden,
    build_ads_service_from_golden,
    load_ad_traffic_cases,
    load_ads_p1_cases,
)
from jun_commerce.infrastructure.repositories.procurement_v2_golden import load_procurement_v2_cases
from jun_commerce.infrastructure.repositories.profit_reconciliation_golden import (
    build_profit_service_from_golden,
)
from jun_commerce.infrastructure.repositories.supply_chain_golden import (
    GoldenMainScenario,
    GoldenStopCase,
    InMemorySupplierCatalogRepository,
    build_service_from_golden,
    load_main_scenarios,
    load_stop_cases,
    load_supplier_cases,
)
from jun_commerce.infrastructure.scrapers import (
    InMemoryResearchDataProvider,
    ResearchTTLCache,
    build_research_data_provider,
    load_golden_fee_schedules,
)
from jun_commerce.infrastructure.scrapers.http_scrapers import resolve_research_paid_limit


class ConcurrencyLimitExceeded(Exception):  # noqa: N818
    def __init__(self, retry_after_seconds: int) -> None:
        super().__init__("Knowledge search busy")
        self.retry_after_seconds = retry_after_seconds


class ConcurrencySlotLimiter:
    def __init__(self, max_concurrent: int = 2, queue_timeout_seconds: float = 5.0) -> None:
        if max_concurrent < 1 or not isfinite(queue_timeout_seconds) or queue_timeout_seconds < 0:
            raise ValueError("Invalid concurrency settings")
        self._slots = BoundedSemaphore(max_concurrent)
        self.queue_timeout_seconds = queue_timeout_seconds

    @contextmanager
    def acquire_slot(self) -> Iterator[None]:
        if not self._slots.acquire(timeout=self.queue_timeout_seconds):
            raise ConcurrencyLimitExceeded(max(1, ceil(self.queue_timeout_seconds)))
        try:
            yield
        finally:
            self._slots.release()


# The application owns the loop and early stops. Observe completed stages per request.
stage_listener: ContextVar[Callable[[PipelineStage, ToolResult[object]], None] | None] = ContextVar(
    "stage_listener", default=None
)


class StreamingResearchService(ProductResearchService):
    def _execute(
        self,
        stage: PipelineStage,
        request: ParsedIntent,
        profit: ProfitInput | None,
        previous: Mapping[PipelineStage, ToolResult[object]] | None = None,
    ) -> ToolResult[object]:
        result = super()._execute(stage, request, profit, previous)
        listener = stage_listener.get()
        if listener is not None:
            listener(stage, result)
        return result


@dataclass(frozen=True)
class SupplyScenario:
    service: SupplyChainService
    sku: str
    as_of: date
    key: str
    initial_draft: ReplenishmentDraft | None = None
    product_name: str = ""
    stock_source: str = "演示案例"
    unverified_inbound: int | None = None
    excluded_suppliers: tuple[SupplierExclusion, ...] = ()
    store_name: str = "default"

    def screen_suppliers(
        self, resolve_fx: Callable[[date | None], ExchangeRate | None] | None = None
    ) -> SupplierSelectionResult:
        catalog = self.service.supplier_catalog
        candidates = catalog.list_candidates(self.sku) if catalog else ()
        mixed = len({q.unit_price.currency for q in candidates}) > 1
        fx = resolve_fx(date.today()) if mixed and resolve_fx else None
        return screen_prices(candidates, fx=fx, exclusions=self.excluded_suppliers)


@dataclass(frozen=True)
class AdsScenario:
    service: AdsOperationsService
    store_id: str
    cutoff: date


@dataclass
class AppContainer:
    settings: Settings
    _accounts: AccountService | None = field(init=False, default=None, repr=False)
    api_key_resolver: ApiKeyRoleResolverPort
    llm: LLMPort
    tool_registry: ToolRegistry
    control_plane: ControlPlane
    product_research_service: ProductResearchService
    procurement_v2_service: ProcurementV2Service
    supply_chain_service: SupplyChainService
    profit_service: ProfitReconciliationService
    ads_service: AdsOperationsService
    service_compliance_service: ServiceComplianceService
    knowledge_limiter: ConcurrencySlotLimiter
    supply_cases: dict[str, SupplyScenario]
    ads_cases: dict[str, AdsScenario]
    knowledge_date: date
    region: str
    category: str
    erp_client: JunCommerceERPAdapter | None = None

    @property
    def research_paid_limit(self) -> int:
        return max(
            0, min(self.settings.research_max_paid_requests, RESEARCH_MAX_PAID_REQUESTS_CEILING)
        )

    @property
    def account_service(self) -> AccountService:
        if self._accounts is None:
            raise AccountStorageError
        return self._accounts

    def bind_accounts(self, accounts: AccountService) -> None:
        self._accounts = accounts


def runtime_accounts(audience: str, *, disallow_demo_identities: bool = False) -> AccountService:
    try:
        settings = AccountSettings()
    except ValueError:
        raise AccountStorageError("Invalid account settings") from None
    url = initialize_accounts(settings, seed=audience != "service")
    if audience == "workbench" and disallow_demo_identities:
        audience = "workbench-erp"
    if audience == "workbench-erp":
        disallow_demo_identities = True
    demo = golden_accounts() if disallow_demo_identities else ()
    return AccountService(
        PostgresAccountWork(url, audience),
        ScryptPasswordHasher(),
        disallow_demo_identities=disallow_demo_identities,
        demo_business_usernames=frozenset(
            a.username for a in demo if a.account_type is AccountType.BUSINESS
        ),
        demo_all_usernames=frozenset(a.username for a in demo),
    )


DEFAULT_ADS_CASE = "acc_034_weighted_vs_row_avg"


def build_procurement_v2_service_from_golden(
    llm: LLMPort | None = None, *, blocked: frozenset[str] = frozenset()
) -> ProcurementV2Service:
    cases = load_procurement_v2_cases()
    if blocked:
        for key, scenario in cases.items():
            facts = tuple(
                replace(fact, supplier_compliant=False, supplier_id=None, unit_cost=None)
                if fact.supplier_id in blocked
                else fact
                for fact in scenario.port.facts
            )
            cases[key] = replace(scenario, port=replace(scenario.port, facts=facts))
    default = cases["budget_insufficient"]
    cases.update(
        constraint_conflict_replan=cases["constraint_conflict"],
        constraint_conflict_infeasible=cases["constraint_infeasible"],
        missing_data_mixed=cases["missing_data"],
        missing_data_all=cases["all_missing"],
    )
    return ProcurementV2Service(
        default.port, llm=llm, golden_cases=cases, default_as_of=default.as_of
    )


def _research_settings(settings: Settings) -> Settings:
    return settings.model_copy(
        update={
            "erp_mode": "stub",
            "erp_base_url": None,
            "erp_app_id": None,
            "erp_app_secret": None,
        }
    )


def build_research_service(
    settings: Settings,
    llm: LLMPort | None,
    fx_resolver: Callable[[date | None], ExchangeRate | None] | None = None,
) -> StreamingResearchService:
    provider = build_research_data_provider(settings)
    if isinstance(provider, InMemoryResearchDataProvider):
        fees = provider
    else:
        fees = InMemoryResearchDataProvider()
        for schedule in load_golden_fee_schedules():
            fees.set_fee_schedule(schedule)
    return StreamingResearchService(
        provider,
        provider,
        provider,
        fees,
        llm,
        fx_resolver=fx_resolver,
        cache=ResearchTTLCache(ttl_seconds=settings.cache_ttl_hours * 3600),
        target_profit_margin=settings.default_target_profit_margin,
    )


def _ad_traffic_repository(
    erp: JunCommerceERPAdapter, settings: Settings
) -> ERPAdTrafficRepository:
    store = (settings.service_store_name or "").strip()
    return ERPAdTrafficRepository(
        erp, allowed_store_ids=frozenset({store}) if store else frozenset()
    )


def build_default_container(
    settings: Settings | None = None,
    *,
    llm: LLMPort | None = None,
    knowledge_max_concurrent: int = 2,
    knowledge_queue_timeout_seconds: float = 5.0,
) -> AppContainer:
    if settings is None:
        # Only trusted defaults here. Skip environment and dotenv sources for offline use.
        settings = Settings.model_construct(llm_provider="stub")
    offline = llm is None and settings.llm_provider == "stub"
    if llm is None:
        llm = (
            StubLLMAdapter(record_calls=False)
            if settings.llm_provider == "stub"
            else build_llm_adapter(settings)
        )
    procurement = build_procurement_v2_service_from_golden(llm)

    # ERP refresh can replace the procurement service after the container is built.
    def resolve_fx(day: date | None) -> ExchangeRate | None:
        return container.procurement_v2_service.resolve_fx(day)

    research = build_research_service(_research_settings(settings), llm, resolve_fx)
    main_scenarios = load_main_scenarios()
    main = main_scenarios[0]
    supply = build_service_from_golden(main)
    plane = supply.control_plane
    cases: dict[str, SupplyScenario] = {}
    scenarios: list[GoldenMainScenario | GoldenStopCase] = list(main_scenarios)
    scenarios.extend(load_stop_cases())
    suppliers = next(case for case in load_supplier_cases() if case.id == "ACC-013")
    catalog = {case.inputs.sku_key: suppliers.candidates for case in main_scenarios}
    catalog[suppliers.sku_key] = suppliers.candidates
    supply.supplier_catalog = InMemorySupplierCatalogRepository(catalog)
    supply.checkpoint_repo = InMemoryCheckpointStore()
    for case in scenarios:
        if isinstance(case, GoldenStopCase) and case.existing_draft is not None:
            supply.draft_repo.save(case.existing_draft)
        service = (
            supply
            if case is main
            else replace(
                build_service_from_golden(case),
                draft_repo=supply.draft_repo,
                po_repo=supply.po_repo,
                checkpoint_repo=supply.checkpoint_repo,
                supplier_catalog=supply.supplier_catalog,
                control_plane=plane,
                policy_registry=plane.policy_registry,
                purchase_policy_lock=supply.purchase_policy_lock,
            )
        )
        inputs = case.inputs
        cases[case.id] = SupplyScenario(
            service,
            inputs.sku_key,
            inputs.as_of,
            inputs.idempotency_key,
            case.existing_draft if isinstance(case, GoldenStopCase) else None,
        )
    ads = {
        name: AdsScenario(
            build_ads_service_from_golden(name, plane), data.store_id, data.observation_cutoff
        )
        for name, data in load_ad_traffic_cases().items()
    }
    p1 = load_ads_p1_cases()
    for name, p1_case in p1.scenarios().items():
        if name in ads:
            raise ValueError("Duplicate ads scenario")
        ads[name] = AdsScenario(
            build_ads_p1_service_from_golden(name, plane, cases=p1),
            p1_case.store_id,
            p1_case.observation_cutoff,
        )
    knowledge = load_golden_service_cases()
    erp = (
        build_erp_adapter(
            settings,
            control_plane=plane,
            po_repositories=(supply.po_repo,),
        )
        if settings.erp_mode == "http"
        else ERPStubAdapter(
            {row.supplier_id for row in suppliers.candidates if row.compliance == "ok"}
            | {
                fact.supplier_id
                for scenario in load_procurement_v2_cases().values()
                for fact in scenario.port.facts
                if fact.supplier_id and fact.supplier_compliant
            }
        )
    )
    if isinstance(erp, JunCommerceERPAdapter):
        ads[DEFAULT_ADS_CASE].service.traffic_repo = _ad_traffic_repository(erp, settings)
    for scenario in cases.values():
        scenario.service.erp_port = erp
        if not offline:
            scenario.service.llm = llm
    container = AppContainer(
        erp_client=erp if isinstance(erp, JunCommerceERPAdapter) else None,
        settings=settings,
        api_key_resolver=InMemoryApiKeyRoleResolver(
            {
                **knowledge.api_keys,
                "planner-key": Role.PLANNER,
                "buyer-key": Role.BUYER,
                "viewer-key": Role.VIEWER,
                "procurement-manager-key": Role.APPROVER_MANAGER,
                "finance-key": Role.APPROVER_FINANCE,
                "finance-analyst-key": Role.FINANCE,
                "ads-operator-key": Role.ADS_OPERATOR,
                "director-key": Role.APPROVER_DIRECTOR,
            }
        ),
        llm=llm,
        tool_registry=build_default_tool_registry(),
        control_plane=plane,
        product_research_service=research,
        procurement_v2_service=procurement,
        supply_chain_service=supply,
        profit_service=replace(build_profit_service_from_golden(), llm=None if offline else llm),
        ads_service=ads[DEFAULT_ADS_CASE].service,
        service_compliance_service=build_service_compliance_from_golden(llm),
        knowledge_limiter=ConcurrencySlotLimiter(
            knowledge_max_concurrent, knowledge_queue_timeout_seconds
        ),
        supply_cases=cases,
        ads_cases=ads,
        knowledge_date=knowledge.as_of,
        region=knowledge.region,
        category=knowledge.category,
    )
    return container


def validate_workbench_erp_settings(configured: Settings) -> None:
    if configured.erp_mode != "http":
        return
    if configured.seed_demo_accounts:
        raise ValueError("Disable SEED_DEMO_ACCOUNTS before enabling HTTP ERP")
    validate_erp_base_url(configured.erp_base_url or "")
    if (
        not (configured.erp_app_id or "").strip()
        or not configured.erp_app_secret
        or not configured.erp_app_secret.get_secret_value().strip()
    ):
        raise ValueError("Missing ERP HTTP configuration")
    store = configured.service_store_name
    if store and store.strip() and not store.isprintable():
        raise ValueError("Invalid ERP store name")


def build_workbench_container(
    configured: Settings,
    *,
    knowledge_max_concurrent: int,
    knowledge_queue_timeout_seconds: float,
) -> AppContainer:
    """Enable online models and collection only for the local workbench.

    Keep ERP and knowledge repositories isolated from the configured service. In particular
    never attach production ERP credentials to the workbench's demo accounts.
    """
    paid_limit = resolve_research_paid_limit(configured)
    validate_workbench_erp_settings(configured)
    provider = configured.llm_provider
    if (
        "llm_provider" not in configured.model_fields_set
        and configured.research_data_mode == "http"
    ):
        provider = "deepseek"
    llm = None
    if provider != "stub":
        try:
            llm = build_llm_adapter(configured.model_copy(update={"llm_provider": provider}))
        except (ValueError, NotImplementedError, LLMProviderError):
            logging.getLogger(__name__).warning(
                "Cannot configure %s. Using local rules for the workbench.", provider
            )
            provider = "stub"
    runtime = build_default_container(
        llm=llm,
        knowledge_max_concurrent=knowledge_max_concurrent,
        knowledge_queue_timeout_seconds=knowledge_queue_timeout_seconds,
    )
    runtime.settings = runtime.settings.model_copy(
        update={
            "llm_provider": provider,
            "research_max_paid_requests": paid_limit,
            "deepseek_model": configured.deepseek_model,
            "openai_model": configured.openai_model,
        }
    )
    if configured.erp_mode == "http":
        erp = build_erp_adapter(
            configured,
            control_plane=runtime.control_plane,
            po_repositories=(runtime.supply_chain_service.po_repo,),
        )
        if not isinstance(erp, JunCommerceERPAdapter):
            raise ValueError("Expected HTTP ERP adapter")
        runtime.erp_client = erp
        runtime.ads_service.traffic_repo = _ad_traffic_repository(erp, configured)
        runtime.supply_chain_service.erp_port = erp
        for scenario in runtime.supply_cases.values():
            scenario.service.erp_port = erp
        # Research shares these settings. Keep ERP credentials inside the adapters.
        runtime.settings = runtime.settings.model_copy(
            update={
                "erp_mode": "http",
                "erp_safety_days": configured.erp_safety_days,
                "erp_budget_cny": configured.erp_budget_cny,
            }
        )
        empty_keys = InMemoryApiKeyRoleResolver({})
        runtime.api_key_resolver = empty_keys
        evidence = None
        store = (configured.service_store_name or "").strip()
        if store:
            refund_client = build_erp_adapter(configured)
            if not isinstance(refund_client, JunCommerceERPAdapter):
                raise ValueError("Expected HTTP ERP adapter")
            evidence = ERPRefundEvidenceAdapter(refund_client, store_name=store)
        runtime.service_compliance_service = replace(
            runtime.service_compliance_service,
            api_key_resolver=empty_keys,
            refund_evidence=evidence,
        )
    if configured.research_data_mode == "http":
        runtime.settings = runtime.settings.model_copy(
            update=configured.model_dump(
                include={
                    "research_data_mode",
                    "searchapi_api_key",
                    "serpapi_api_key",
                    "trends_proxy",
                    "supplier_catalog_path",
                    "cache_ttl_hours",
                    "scraper_delay_seconds",
                    "scraper_max_retries",
                    "scraper_timeout_seconds",
                    "default_target_profit_margin",
                }
            )
        )
        runtime.product_research_service = build_research_service(
            _research_settings(runtime.settings), llm, runtime.product_research_service.fx_resolver
        )
    return runtime


def refreshed_purchase_erp(container: AppContainer) -> JunCommerceERPAdapter:
    """Rotate only a live HTTP workbench. Never promote a demo or read dotenv."""
    previous = container.erp_client
    if not previous or previous is not container.supply_chain_service.erp_port:
        raise ValueError("HTTP ERP unavailable")
    configured = cast(Callable[..., Settings], Settings)(_env_file=None)
    validate_workbench_erp_settings(configured)
    replacement = build_erp_adapter(
        configured,
        control_plane=container.control_plane,
        po_repositories=(container.supply_chain_service.po_repo,),
    )
    if not isinstance(replacement, JunCommerceERPAdapter):
        raise ValueError("ERP mode change requires restart")
    replacement.restore_state(previous.snapshot_state())
    return replacement
