"""Authenticated transfer of research results into procurement inventory."""

from collections.abc import Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from jun_commerce.application.purchase_plans import PurchasePlans
from jun_commerce.application.research_handoff import (
    ResearchHandoffConflictError,
    ResearchHandoffRequest,
    ResearchHandoffResponse,
)
from jun_commerce.infrastructure.repositories.procurement_v2_golden import load_procurement_v2_cases

from .deps import AppContainer

_PATH = "/api/v1/product-research/handoff"
POLICIES = {("POST", _PATH): "research_handoff"}


def bind_research_handoff(
    api: FastAPI,
    current_plans: Callable[[], PurchasePlans],
    current_container: Callable[[], AppContainer],
) -> None:
    @api.exception_handler(ResearchHandoffConflictError)
    async def conflict(request: Request, exc: ResearchHandoffConflictError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, 409)

    @api.post(_PATH)
    def handoff(request: Request, body: ResearchHandoffRequest) -> ResearchHandoffResponse:
        plans = current_plans()
        with plans._local_lock:
            protected = {(c.store_name, c.sku) for c in current_container().supply_cases.values()}
            protected.update(
                ("default", fact.sku_key)
                for scenario in load_procurement_v2_cases().values()
                for fact in scenario.port.facts
            )
            return plans.apply_research_handoff(
                request.state.account.account_id,
                body,
                protected_skus=protected,
                protected_supplier_codes=set(plans.supplier_directory()),
            )
