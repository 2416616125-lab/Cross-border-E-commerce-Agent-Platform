from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import date
from math import ceil, isfinite
from threading import BoundedSemaphore

from jun_commerce.application.account_service import AccountService
from jun_commerce.application.ads_operations_service import AdsOperationsService
from jun_commerce.application.checkpoint import InMemoryCheckpointStore
from jun_commerce.application.procurement_v2_service import ProcurementV2Service
from jun_commerce.application.product_research_service import ProductResearchService
from jun_commerce.application.profit_reconciliation_service import ProfitReconciliationService
from jun_commerce.application.service_compliance_service import ServiceComplianceService
from jun_commerce.application.supply_chain_service import SupplyChainService
from jun_commerce.config import Settings
from jun_commerce.domain.product_research.models import (
    ParsedIntent,
    PipelineStage,
    ProfitInput,
    ToolResult,
)
from jun_commerce.domain.service_compliance.ports import ApiKeyRoleResolverPort
from jun_commerce.domain.shared.control_plane import ControlPlane, Role
from jun_commerce.domain.shared.ports import LLMPort
from jun_commerce.domain.shared.tools import ToolRegistry, build_default_tool_registry
from jun_commerce.infrastructure.erp import ERPStubAdapter, JunCommerceERPAdapter, build_erp_adapter
from jun_commerce.infrastructure.knowledge import InMemoryApiKeyRoleResolver
from jun_commerce.infrastructure.knowledge.service_compliance_golden import (
    build_service_compliance_from_golden,
    load_golden_service_cases,
)
from jun_commerce.infrastructure.llm.openai_compatible import build_llm_adapter
from jun_commerce.infrastructure.llm.stub import StubLLMAdapter
from jun_commerce.infrastructure.repositories.accounts_golden import load_golden_accounts
from jun_commerce.infrastructure.repositories.accounts_memory import (
    InMemoryAccountRepository,
    InMemorySessionRepository,
    ScryptPasswordHasher,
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
stage_listener: ContextVar[Callable[[PipelineStage], None] | None] = ContextVar(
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
            listener(stage)
        return result


@dataclass(frozen=True)
class SupplyScenario:
    service: SupplyChainService
    sku: str
    as_of: date
    key: str


@dataclass(frozen=True)
class AdsScenario:
    service: AdsOperationsService
    store_id: str
    cutoff: date


@dataclass
class AppContainer:
    settings: Settings
    account_service: AccountService = field(init=False)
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

    def __post_init__(self) -> None:
        # A configured service may be built by replacing the offline container's settings.
        # Always give the new runtime its own sessions and credentials.
        offline = (
            self.settings.llm_provider == "stub"
            and self.settings.erp_mode == "stub"
            and self.settings.research_data_mode == "golden"
            and self.settings.service_knowledge_mode == "golden"
            and not self.settings.service_api_key
        )
        self.account_service = AccountService(
            load_golden_accounts() if offline else InMemoryAccountRepository(),
            InMemorySessionRepository(),
            ScryptPasswordHasher(),
        )


DEFAULT_ADS_CASE = "acc_034_weighted_vs_row_avg"


def build_procurement_v2_service_from_golden(llm: LLMPort | None = None) -> ProcurementV2Service:
    cases = load_procurement_v2_cases()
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
    if llm is None:
        llm = (
            StubLLMAdapter(record_calls=False)
            if settings.llm_provider == "stub"
            else build_llm_adapter(settings)
        )
    provider = build_research_data_provider(settings)
    if isinstance(provider, InMemoryResearchDataProvider):
        fees = provider
    else:
        fees = InMemoryResearchDataProvider()
        for schedule in load_golden_fee_schedules():
            fees.set_fee_schedule(schedule)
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
            )
        )
        inputs = case.inputs
        cases[case.id] = SupplyScenario(
            service, inputs.sku_key, inputs.as_of, inputs.idempotency_key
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
            candidate.supplier_id
            for candidate in suppliers.candidates
            if candidate.compliance == "ok"
        )
    )
    for scenario in cases.values():
        scenario.service.erp_port = erp
    return AppContainer(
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
        product_research_service=StreamingResearchService(
            provider,
            provider,
            provider,
            fees,
            llm,
            cache=ResearchTTLCache(ttl_seconds=settings.cache_ttl_hours * 3600),
            target_profit_margin=settings.default_target_profit_margin,
        ),
        procurement_v2_service=build_procurement_v2_service_from_golden(llm),
        supply_chain_service=supply,
        profit_service=build_profit_service_from_golden(),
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
