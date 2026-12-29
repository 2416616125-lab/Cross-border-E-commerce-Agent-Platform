"""Workstation purchase catalog and authenticated plan document endpoints."""

from __future__ import annotations

import os
from collections.abc import Callable
from copy import copy
from dataclasses import replace
from datetime import UTC, date, datetime
from threading import RLock

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, StrictBool

from jun_commerce.application.purchase_plans import (
    CreatePlan,
    EditPlan,
    OpenPurchaseConflictError,
    Plan,
    PlanConflictError,
    PlanNotFoundError,
    PurchasePlans,
    Quote,
    RetryLine,
    ScreenedCatalog,
    SupplierChange,
    SupplierRecord,
    Version,
    Withdrawal,
    stock_key,
)
from jun_commerce.application.supply_chain_service import SupplyChainService
from jun_commerce.config import AccountSettings
from jun_commerce.domain.shared.money import Money
from jun_commerce.domain.supply_chain.models import (
    InventorySnapshot,
    ReplenishmentRule,
    SalesWindow,
)
from jun_commerce.domain.supply_chain.supplier_scoring import SupplierExclusion
from jun_commerce.infrastructure.erp import ERPStubAdapter, JunCommerceERPAdapter
from jun_commerce.infrastructure.erp.procurement_snapshot import Snapshot
from jun_commerce.infrastructure.llm.stub import StubLLMAdapter
from jun_commerce.infrastructure.repositories.procurement_v2_golden import load_procurement_v2_cases
from jun_commerce.infrastructure.repositories.procurement_v2_snapshot import (
    ERPExchangeRates,
    SnapshotProcurementV2DataPort,
)
from jun_commerce.infrastructure.repositories.purchase_plans import (
    PostgresPlanStore,
    SQLitePlanStore,
)
from jun_commerce.infrastructure.repositories.supply_chain_golden import (
    InMemorySupplierCatalogRepository,
)
from jun_commerce.infrastructure.repositories.supply_chain_memory import (
    InMemoryInTransitRepository,
    InMemoryInventoryRepository,
    InMemoryRuleRepository,
    InMemorySalesRepository,
)

from .deps import (
    AppContainer,
    SupplyScenario,
    build_procurement_v2_service_from_golden,
    refreshed_purchase_erp,
)


def _attach_stock(
    container: AppContainer, erp: ERPStubAdapter | JunCommerceERPAdapter, snapshot: Snapshot
) -> set[tuple[str, str]]:
    unpriced: set[tuple[str, str]] = set()
    # Use separate inventory repositories but the same PO store, checkpoint lock and approval plane.
    if isinstance(erp, JunCommerceERPAdapter) and snapshot.source == "模拟 ERP":
        container.supply_cases = {}
        return unpriced
    if snapshot.source != "模拟 ERP":
        container.supply_cases = {}
    stores = {p.store_name for p in snapshot.products}
    for name in sorted(stores):
        _attach_store(container, snapshot, name, len(stores) > 1, unpriced)
    return unpriced


def _attach_store(
    container: AppContainer,
    snapshot: Snapshot,
    store_name: str,
    multiple: bool,
    unpriced: set[tuple[str, str]],
) -> None:
    products = [p for p in snapshot.products if p.store_name == store_name]
    sales = {}
    inventory = {}
    rules = {}
    suppliers = {}
    excluded = {}
    today = date.today()
    for row in products:
        key = (row.sku, row.as_of)
        # The ERP gives a rate, not individual sales orders. Preserve it exactly as a ratio.
        units, days = row.daily_sales.as_integer_ratio()
        sales[key] = (SalesWindow(days, units),)
        inventory[key] = InventorySnapshot(row.local_available, row.fba_available)
        if row.cost_currency == row.budget_currency:
            rules[row.sku] = ReplenishmentRule(
                row.lead_days,
                row.safety_days,
                row.moq,
                row.carton,
                Money(row.cost_cents, row.cost_currency),
                Money(row.budget_cents, row.budget_currency),
            )
        exclusions = list(row.excluded_suppliers)
        candidates = []
        for q in row.offers:
            if (q.valid_from and q.valid_from > today) or (q.valid_to and q.valid_to < today):
                exclusions.append(
                    SupplierExclusion(q.supplier_code, q.supplier_name, "报价不在有效期内")
                )
            else:
                candidates.append(q.candidate())
        mixed = len({q.unit_price.currency for q in candidates}) > 1
        if mixed and container.procurement_v2_service.resolve_fx(today) is None:
            # Only the staged copy feeds budget previews. Keep raw quotes
            # intact for a later refresh, and retain the stock identity.
            unpriced.add((store_name, row.sku))
            row.offers = []
            candidates.clear()
            rules.pop(row.sku, None)
        suppliers[row.sku] = tuple(candidates)
        excluded[row.sku] = tuple(exclusions)
    service = replace(
        container.supply_chain_service,
        sales_repo=InMemorySalesRepository(sales),
        inventory_repo=InMemoryInventoryRepository(inventory),
        rule_repo=InMemoryRuleRepository(rules),
        in_transit_repo=InMemoryInTransitRepository({}),
        supplier_catalog=InMemorySupplierCatalogRepository(suppliers),
    )
    if snapshot.source != "模拟 ERP" and not multiple:
        container.supply_chain_service = service
    for row in products:
        case_id = "erp:" + (stock_key(store_name, row.sku) if multiple else row.sku)
        container.supply_cases[case_id] = SupplyScenario(
            service,
            row.sku,
            row.as_of,
            f"{case_id}:{row.as_of}",
            store_name=store_name,
            product_name=row.name,
            stock_source=snapshot.source,
            unverified_inbound=row.inbound,
            excluded_suppliers=excluded[row.sku],
        )


def _catalog(container: AppContainer, snapshot: Snapshot | None = None) -> ScreenedCatalog:
    products = {(p.store_name, p.sku): p for p in snapshot.products} if snapshot else {}
    multiple = len({store for store, _ in products}) > 1
    quotes = {}
    reviews = {}
    seen = set()
    for case in container.supply_cases.values():
        sku = case.sku
        key = stock_key(case.store_name, sku) if multiple else sku
        if key in seen:
            continue
        seen.add(key)
        product = products.get((case.store_name, sku))
        rule = case.service.rule_repo.get_rule(sku)
        catalog = case.service.supplier_catalog
        if product:
            moq, carton, budget = (
                product.moq,
                product.carton,
                Money(product.budget_cents, product.budget_currency),
            )
        elif rule:
            moq, carton, budget = rule.moq, rule.carton, rule.budget
        else:
            continue
        if carton <= 0 or not catalog:
            continue
        suppliers = case.screen_suppliers(container.procurement_v2_service.resolve_fx)
        reviews[key] = suppliers
        for rank, supplier in enumerate(suppliers.rankings):
            offer = (
                next((q for q in product.offers if q.supplier_code == supplier.supplier_id), None)
                if product
                else None
            )
            quotes[key, supplier.supplier_id] = Quote(
                store_name=case.store_name,
                budget_currency=product.budget_currency if product else "CNY",
                sku_key=sku,
                product_name=case.product_name,
                stock_source=case.stock_source,
                valid_from=offer.valid_from if offer else None,
                valid_to=offer.valid_to if offer else None,
                supplier_id=supplier.supplier_id,
                name=supplier.name,
                unit_price=supplier.unit_price,
                lead_time_days=supplier.lead_time_days,
                minimum_qty=moq,
                moq=supplier.moq,
                carton=carton,
                score=f"{supplier.total_score:.2f}",
                quality_note=supplier.quality_note,
                recommendation=suppliers.rationale if not rank else "",
                recommended=not rank,
                budget=budget,
            )
    if multiple or isinstance(container.supply_chain_service.erp_port, JunCommerceERPAdapter):
        return ScreenedCatalog(quotes=list(quotes.values()), reviews=reviews)
    for scenario in load_procurement_v2_cases().values():
        for item in scenario.port.facts:
            if item.sku_key in seen:
                continue
            if not (
                item.supplier_id
                and item.supplier_compliant
                and item.unit_cost
                and item.lead_time_days
                and item.moq
                and item.carton_qty
                and item.unit_profit is not None
            ):
                continue
            quotes.setdefault(
                (item.sku_key, item.supplier_id),
                Quote(
                    sku_key=item.sku_key,
                    supplier_id=item.supplier_id,
                    name=item.supplier_id,
                    stock_source="预算示例",
                    unit_price=item.unit_cost,
                    lead_time_days=item.lead_time_days,
                    minimum_qty=item.moq,
                    moq=item.moq,
                    carton=item.carton_qty,
                    score="",
                    recommended=True,
                ),
            )
    return ScreenedCatalog(quotes=list(quotes.values()), reviews=reviews)


def _effective_stock(stock: Snapshot, overrides: dict[str, SupplierRecord]) -> Snapshot:
    candidate = stock.model_copy(deep=True)
    names = {code: record.supplier_name for code, record in overrides.items()}

    def check_identity(code: str, name: str) -> None:
        if names.setdefault(code, name) != name:
            raise _CatalogValidationError("supplier_code_conflict")

    for product in candidate.products:
        for exclusion in product.excluded_suppliers:
            check_identity(exclusion.supplier_id, exclusion.name)
        for offer in product.offers + product.raw_offers:
            check_identity(offer.supplier_code, offer.supplier_name)
            if record := overrides.get(offer.supplier_code):
                offer.compliance = record.effective_status
                offer.quality_note = record.quality_note
                if record.valid_from:
                    offer.valid_from = max(record.valid_from, offer.valid_from or date.min)
                if record.valid_to:
                    offer.valid_to = min(record.valid_to, offer.valid_to or date.max)
    return Snapshot(source=candidate.source, products=candidate.products)


class _CatalogValidationError(ValueError):
    """A candidate inventory could not be priced safely."""


def _bind_inventory(
    plans: PurchasePlans,
    container: AppContainer,
    store: SQLitePlanStore | PostgresPlanStore,
    initial: Snapshot,
    adapter: ERPStubAdapter | JunCommerceERPAdapter,
    runtime_lock: RLock,
) -> None:
    baseline = copy(container)
    original_factory = container.procurement_v2_service.imported_port_factory
    baseline.supply_cases = dict(container.supply_cases)
    stock = initial
    applied_handoff_keys = set(store.handoff_event_keys())
    erp = adapter
    applied: dict[str, SupplierRecord] = {}
    day: date | None = None
    version = 1
    reloaded_at = datetime.now(UTC)

    def directory() -> dict[str, SupplierRecord]:
        records: dict[str, SupplierRecord] = {}
        for product in stock.products:
            for offer in product.offers + product.raw_offers:
                records[offer.supplier_code] = SupplierRecord(
                    supplier_id=offer.supplier_code,
                    supplier_name=offer.supplier_name,
                    compliance_status=offer.compliance or "unknown",
                    quality_note=offer.quality_note,
                )
        if stock.source == "模拟 ERP" and isinstance(erp, ERPStubAdapter):
            for case in baseline.supply_cases.values():
                if catalog := case.service.supplier_catalog:
                    for q in catalog.list_candidates(case.sku):
                        records.setdefault(
                            q.supplier_id,
                            SupplierRecord(
                                supplier_id=q.supplier_id,
                                supplier_name=q.name,
                                compliance_status=q.compliance,
                                quality_note=q.quality_note,
                            ),
                        )
            for scenario in load_procurement_v2_cases().values():
                for fact in scenario.port.facts:
                    if fact.supplier_id and fact.supplier_compliant:
                        records.setdefault(
                            fact.supplier_id,
                            SupplierRecord(
                                supplier_id=fact.supplier_id,
                                supplier_name=fact.supplier_id,
                                compliance_status="ok",
                            ),
                        )
        for key, record in store.supplier_overrides().items():
            if key in records:
                records[key] = record
        return records

    def publish(
        raw: Snapshot,
        client: ERPStubAdapter | JunCommerceERPAdapter,
        changes: dict[str, SupplierRecord],
        *,
        strict: bool = False,
    ) -> None:
        with runtime_lock:
            publish_locked(raw, client, changes, strict=strict)

    def publish_locked(
        raw: Snapshot,
        client: ERPStubAdapter | JunCommerceERPAdapter,
        changes: dict[str, SupplierRecord],
        *,
        strict: bool = False,
    ) -> None:
        nonlocal stock, erp, applied, day
        active_llm = container.llm
        offline = container.settings.llm_provider == "stub" or isinstance(
            active_llm, StubLLMAdapter
        )
        supply_llm = None if offline else active_llm
        baseline.procurement_v2_service._llm = active_llm
        effective = _effective_stock(raw, changes)
        staged = copy(container)
        staged.supply_chain_service = baseline.supply_chain_service
        staged.supply_cases = dict(baseline.supply_cases)
        blocked = frozenset(key for key, r in changes.items() if r.effective_status != "ok")
        planner = copy(baseline.procurement_v2_service)
        if blocked:
            planner = build_procurement_v2_service_from_golden(active_llm, blocked=blocked)
            planner.fx_port = baseline.procurement_v2_service.fx_port
        planner._llm = active_llm
        if client is not baseline.supply_chain_service.erp_port:
            staged.supply_chain_service = replace(baseline.supply_chain_service, erp_port=client)
        if changes and raw.source == "模拟 ERP" and isinstance(client, ERPStubAdapter):
            for key, case in baseline.supply_cases.items():
                catalog = case.service.supplier_catalog
                if not catalog:
                    continue
                candidates = [
                    replace(q, compliance=r.effective_status, quality_note=r.quality_note)
                    if (r := changes.get(q.supplier_id))
                    else q
                    for q in catalog.list_candidates(case.sku)
                ]
                service = replace(
                    case.service,
                    supplier_catalog=InMemorySupplierCatalogRepository({case.sku: candidates}),
                )
                staged.supply_cases[key] = replace(case, service=service)
                if case.service is baseline.supply_chain_service:
                    staged.supply_chain_service = service
        if isinstance(client, JunCommerceERPAdapter) and (
            planner.fx_port is None or isinstance(planner.fx_port, ERPExchangeRates)
        ):
            planner.fx_port = ERPExchangeRates(client)
        staged.procurement_v2_service = planner
        try:
            unpriced = _attach_stock(staged, client, effective)
        except ValueError:
            raise _CatalogValidationError from None
        if strict and unpriced:
            raise _CatalogValidationError
        staged.supply_chain_service = replace(staged.supply_chain_service, llm=supply_llm)
        for key, case in list(staged.supply_cases.items()):
            staged.supply_cases[key] = replace(case, service=replace(case.service, llm=supply_llm))
        stores = frozenset[str]()
        if effective.source != "模拟 ERP":
            stores = frozenset(p.store_name for p in effective.products)

        sources: dict[str, tuple[SupplyChainService, date]] = {}
        for case in staged.supply_cases.values():
            sources.setdefault(stock_key(case.store_name, case.sku), (case.service, case.as_of))

        def catalog_view() -> ScreenedCatalog:
            result = _catalog(staged, effective)
            result.quotes = [
                q
                for q in result.quotes
                if q.supplier_id not in changes or changes[q.supplier_id].effective_status == "ok"
            ]
            return result

        try:
            catalog_view()
        except ValueError:
            raise _CatalogValidationError from None

        if isinstance(client, ERPStubAdapter):
            # Only imported offers and reviewed overrides can extend the ERP catalog.
            client.include_suppliers(
                q.supplier_id
                for key, case in staged.supply_cases.items()
                if case.service.supplier_catalog
                for q in case.service.supplier_catalog.list_candidates(case.sku)
                if q.compliance == "ok"
                and (key not in baseline.supply_cases or q.supplier_id in changes)
            )
        if not blocked:
            # Keep references held by callers valid after successful validation.
            baseline.procurement_v2_service.fx_port = planner.fx_port
            planner = baseline.procurement_v2_service
            staged.procurement_v2_service = planner
        if stores:
            planner.imported_port_factory = lambda name: SnapshotProcurementV2DataPort(
                effective, name
            )
        else:
            planner.imported_port_factory = original_factory
        container.supply_cases = staged.supply_cases
        container.supply_chain_service = staged.supply_chain_service
        container.procurement_v2_service = planner
        if isinstance(client, JunCommerceERPAdapter):
            container.erp_client = client
            baseline.erp_client = client
            baseline.supply_chain_service.erp_port = client
            for case in baseline.supply_cases.values():
                case.service.erp_port = client
        plans.unpriced = unpriced
        plans.publish_inventory(
            staged.supply_chain_service, sources, stores, catalog_view, client.restore_confirmation
        )
        stock, erp, applied, day = raw, client, changes, date.today()

    def refresh() -> None:
        with store.transaction():
            changes = store.supplier_overrides()
            new_keys = store.handoff_event_keys() - applied_handoff_keys
            products = store.handoff_products_for(new_keys) if new_keys else []
        if new_keys:
            seen = {(p.store_name, p.sku) for p in stock.products}
            missing = []
            for product in products:
                identity = (product.store_name, product.sku)
                if identity not in seen:
                    missing.append(product)
                    seen.add(identity)
            merged = Snapshot(source=stock.source, products=[*stock.products, *missing])
            publish(merged, erp, changes)
            applied_handoff_keys.update(new_keys)
        elif applied != changes or day != date.today():
            publish(stock, erp, changes)

    def reload_stock(rotate: bool) -> dict[str, object]:
        nonlocal version, reloaded_at, applied_handoff_keys
        with store.transaction():
            candidate = store.stock(require_existing=True)
            changes = store.supplier_overrides()
            baseline_keys = set(store.handoff_event_keys())
        client = refreshed_purchase_erp(container) if rotate else erp
        publish(candidate, client, changes, strict=True)
        applied_handoff_keys = baseline_keys
        version += 1
        reloaded_at = datetime.now(UTC)
        return {
            "snapshot_version": version,
            "reloaded_at": reloaded_at,
            "source": stock.source,
            "erp_config_refreshed": rotate,
        }

    plans.refresh_suppliers = refresh
    plans.supplier_directory = directory
    plans.reload_stock = reload_stock
    publish(initial, adapter, store.supplier_overrides())


def plan_service(
    container: AppContainer,
    *,
    workbench: bool = False,
    use_environment: bool = True,
    runtime_lock: RLock | None = None,
) -> PurchasePlans:
    erp = container.supply_chain_service.erp_port
    path = None
    url = None
    if use_environment and not container.settings.service_api_key:
        path = os.environ.get("JUN_COMMERCE_PROCUREMENT_DB")
        if not path:
            url = container.settings.database_url or AccountSettings().database_url
    store = (
        PostgresPlanStore(url.get_secret_value())
        if url and url.get_secret_value().strip()
        else SQLitePlanStore(path or ":memory:")
    )
    try:
        plans = PurchasePlans(
            store,
            container.supply_chain_service,
            lambda: _catalog(container),
            None,
            {
                stock_key(c.store_name, c.sku): (c.service, c.as_of)
                for c in container.supply_cases.values()
            },
            lambda day: container.procurement_v2_service.resolve_fx(day),
        )
        if (
            isinstance(erp, (ERPStubAdapter, JunCommerceERPAdapter))
            and not container.settings.service_api_key
        ):
            with store.transaction():
                _bind_inventory(
                    plans, container, store, store.stock(), erp, runtime_lock or RLock()
                )
        plans.sync()
        return plans
    except BaseException:
        store.close()
        raise


BASE = "/api/v1/procurement"
PLANS = BASE + "/plans"
ITEM = PLANS + "/{plan_id}"


class ReloadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    refresh_erp_config: StrictBool = False


POLICIES = {
    ("POST", BASE + "/erp/reload"): "erp_reload",
    ("GET", BASE + "/suppliers"): "supplier_read",
    ("PATCH", BASE + "/suppliers/{supplier_id}/compliance"): "supplier_write",
    ("GET", BASE + "/catalog"): "plan_read",
    ("GET", PLANS): "plan_read",
    ("POST", PLANS): "plan_write",
    ("POST", ITEM + "/edit"): "plan_write",
    ("POST", ITEM + "/submit"): "plan_write",
    ("POST", ITEM + "/lines/{line_no}/retry"): "plan_write",
    ("POST", ITEM + "/execute"): "plan_write",
    ("POST", ITEM + "/withdraw"): "plan_write",
}


def bind_purchase_plans(api: FastAPI, current: Callable[[], PurchasePlans]) -> None:
    @api.exception_handler(PlanConflictError)
    async def conflict(request: Request, exc: PlanConflictError) -> JSONResponse:
        if str(exc) == "idempotency_conflict":
            return JSONResponse({"detail": "idempotency_conflict"}, 409)
        if isinstance(exc, OpenPurchaseConflictError):
            return JSONResponse({"detail": "Open purchase conflict"}, 409)
        return JSONResponse({"detail": "Purchase plan conflict"}, 409)

    @api.exception_handler(PlanNotFoundError)
    async def missing(request: Request, exc: PlanNotFoundError) -> JSONResponse:
        return JSONResponse({"detail": "Unknown purchase plan or preview"}, 404)

    @api.post(BASE + "/erp/reload")
    def reload_erp(body: ReloadRequest | None = None) -> dict[str, object]:
        try:
            return current().reload(bool(body and body.refresh_erp_config))
        except _CatalogValidationError:
            raise HTTPException(
                503, "ERP catalog validation failed. Check prices and exchange rates."
            ) from None
        except Exception:
            raise HTTPException(503, "ERP reload failed") from None

    @api.get(BASE + "/suppliers")
    def suppliers() -> list[dict[str, object]]:
        return [
            dict(r.model_dump(), effective_status=r.effective_status) for r in current().suppliers()
        ]

    @api.patch(BASE + "/suppliers/{supplier_id}/compliance")
    def maintain(request: Request, supplier_id: str, body: SupplierChange) -> dict[str, object]:
        record = current().maintain_supplier(request.state.account, supplier_id, body)
        return dict(record.model_dump(), effective_status=record.effective_status)

    @api.get(BASE + "/catalog")
    def supplier_catalog(include_screening: bool = False) -> list[Quote] | ScreenedCatalog:
        catalog = current().planning_catalog()
        return catalog if include_screening else catalog.quotes

    @api.get(PLANS)
    def plans() -> list[Plan]:
        return current().list_plans()

    @api.post(PLANS)
    def create_plan(request: Request, body: CreatePlan) -> Plan:
        return current().create(request.state.account, body)

    @api.post(ITEM + "/edit")
    def edit_plan(request: Request, plan_id: str, body: EditPlan) -> Plan:
        return current().update(request.state.account, plan_id, body)

    @api.post(ITEM + "/submit")
    def submit_plan(request: Request, plan_id: str, body: Version) -> Plan:
        return current().update(request.state.account, plan_id, body)

    @api.post(ITEM + "/withdraw")
    def withdraw_plan(request: Request, plan_id: str, body: Withdrawal) -> Plan:
        return current().withdraw(request.state.account, plan_id, body)

    @api.post(ITEM + "/lines/{line_no}/retry")
    def retry_line(request: Request, plan_id: str, line_no: int, body: RetryLine) -> Plan:
        return current().retry_line(request.state.account, plan_id, line_no, body)

    @api.post(ITEM + "/execute")
    def execute_plan(request: Request, plan_id: str, body: Version) -> Plan:
        return current().execute(request.state.account, plan_id, body)
