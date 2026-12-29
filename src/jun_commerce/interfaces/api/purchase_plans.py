"""Workstation purchase catalog and authenticated plan document endpoints."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import replace
from datetime import date

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from jun_commerce.application.purchase_plans import (
    CreatePlan,
    EditPlan,
    OpenPurchaseConflictError,
    Plan,
    PlanConflictError,
    PlanNotFoundError,
    PurchasePlans,
    Quote,
    ScreenedCatalog,
    Version,
    Withdrawal,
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
from jun_commerce.infrastructure.repositories.procurement_v2_golden import load_procurement_v2_cases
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

from .deps import AppContainer, SupplyScenario


def _attach_stock(
    container: AppContainer, erp: ERPStubAdapter | JunCommerceERPAdapter, snapshot: Snapshot
) -> None:
    # Use separate inventory repositories but the same PO store, checkpoint lock and approval plane.
    if isinstance(erp, JunCommerceERPAdapter) and snapshot.source == "模拟 ERP":
        container.supply_cases = {}
        return
    products = snapshot.products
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
        rules[row.sku] = ReplenishmentRule(
            row.lead_days,
            row.safety_days,
            row.moq,
            row.carton,
            Money(row.cost_cents, "CNY"),
            Money(row.budget_cents, "CNY"),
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
        suppliers[row.sku] = tuple(candidates)
        excluded[row.sku] = tuple(exclusions)
    if isinstance(erp, ERPStubAdapter):
        erp.include_suppliers(q.supplier_id for options in suppliers.values() for q in options)
    service = replace(
        container.supply_chain_service,
        sales_repo=InMemorySalesRepository(sales),
        inventory_repo=InMemoryInventoryRepository(inventory),
        rule_repo=InMemoryRuleRepository(rules),
        in_transit_repo=InMemoryInTransitRepository({}),
        supplier_catalog=InMemorySupplierCatalogRepository(suppliers),
    )
    if snapshot.source != "模拟 ERP":
        # Do not mix the demo inventory with an operator's imported export.
        container.supply_cases = {}
        container.supply_chain_service = service
    for row in products:
        case_id = "erp:" + row.sku
        container.supply_cases[case_id] = SupplyScenario(
            service,
            row.sku,
            row.as_of,
            f"{case_id}:{row.as_of}",
            product_name=row.name,
            stock_source=snapshot.source,
            unverified_inbound=row.inbound,
            excluded_suppliers=excluded[row.sku],
        )


def _catalog(container: AppContainer, snapshot: Snapshot | None = None) -> ScreenedCatalog:
    offers = (
        {(p.sku, q.supplier_code): q for p in snapshot.products for q in p.offers}
        if snapshot
        else {}
    )
    quotes = {}
    reviews = {}
    seen = set()
    for case in container.supply_cases.values():
        sku = case.sku
        if sku in seen:
            continue
        seen.add(sku)
        rule = case.service.rule_repo.get_rule(sku)
        catalog = case.service.supplier_catalog
        if not rule or rule.carton <= 0 or not catalog:
            continue
        suppliers = case.screen_suppliers()
        reviews[sku] = suppliers
        for rank, supplier in enumerate(suppliers.rankings):
            offer = offers.get((sku, supplier.supplier_id))
            quotes[sku, supplier.supplier_id] = Quote(
                sku_key=sku,
                product_name=case.product_name,
                stock_source=case.stock_source,
                valid_from=offer.valid_from if offer else None,
                valid_to=offer.valid_to if offer else None,
                supplier_id=supplier.supplier_id,
                name=supplier.name,
                unit_price=supplier.unit_price,
                lead_time_days=supplier.lead_time_days,
                minimum_qty=rule.moq,
                moq=supplier.moq,
                carton=rule.carton,
                score=f"{supplier.total_score:.2f}",
                quality_note=supplier.quality_note,
                recommendation=suppliers.rationale if not rank else "",
                recommended=not rank,
                budget=rule.budget,
            )
    if isinstance(container.supply_chain_service.erp_port, JunCommerceERPAdapter):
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


def plan_service(
    container: AppContainer, *, workbench: bool = False, use_environment: bool = True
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
        snapshot = None
        restore_receipt = None
        if (
            isinstance(erp, (ERPStubAdapter, JunCommerceERPAdapter))
            and not container.settings.service_api_key
        ):
            restore_receipt = erp.restore_confirmation
            snapshot = store.stock()
            _attach_stock(container, erp, snapshot)
        sources: dict[str, tuple[SupplyChainService, date]] = {}
        for case in container.supply_cases.values():
            sources.setdefault(case.sku, (case.service, case.as_of))
        return PurchasePlans(
            store,
            container.supply_chain_service,
            lambda: _catalog(container, snapshot),
            restore_receipt,
            sources,
        )
    except BaseException:
        store.close()
        raise


BASE = "/api/v1/procurement"
PLANS = BASE + "/plans"
ITEM = PLANS + "/{plan_id}"
POLICIES = {
    ("GET", BASE + "/catalog"): "plan_read",
    ("GET", PLANS): "plan_read",
    ("POST", PLANS): "plan_write",
    ("POST", ITEM + "/edit"): "plan_write",
    ("POST", ITEM + "/submit"): "plan_write",
    ("POST", ITEM + "/execute"): "plan_write",
    ("POST", ITEM + "/withdraw"): "plan_write",
}


def bind_purchase_plans(api: FastAPI, current: Callable[[], PurchasePlans]) -> None:
    @api.exception_handler(PlanConflictError)
    async def conflict(request: Request, exc: PlanConflictError) -> JSONResponse:
        if isinstance(exc, OpenPurchaseConflictError):
            return JSONResponse({"detail": "Open purchase conflict"}, 409)
        return JSONResponse({"detail": "Purchase plan conflict"}, 409)

    @api.exception_handler(PlanNotFoundError)
    async def missing(request: Request, exc: PlanNotFoundError) -> JSONResponse:
        return JSONResponse({"detail": "Unknown purchase plan or preview"}, 404)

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

    @api.post(ITEM + "/execute")
    def execute_plan(request: Request, plan_id: str, body: Version) -> Plan:
        return current().execute(request.state.account, plan_id, body)
