"""Admin-only workbench settings."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from copy import copy
from dataclasses import dataclass, replace
from decimal import Decimal
from threading import RLock
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from jun_commerce.application.procurement_v2_service import ProcurementV2Service
from jun_commerce.application.product_research_service import ProductResearchService
from jun_commerce.application.profit_reconciliation_service import ProfitReconciliationService
from jun_commerce.application.service_compliance_service import ServiceComplianceService
from jun_commerce.config import RESEARCH_MAX_PAID_REQUESTS_CEILING, Settings
from jun_commerce.domain.shared.currencies import CURRENCY_CODES
from jun_commerce.domain.shared.ports import LLMPort
from jun_commerce.infrastructure.knowledge import LLMQueryRewriter
from jun_commerce.infrastructure.llm.openai_compatible import build_llm_adapter
from jun_commerce.infrastructure.llm.stub import StubLLMAdapter
from jun_commerce.infrastructure.repositories.runtime_config import (
    ALLOWED_RUNTIME_CONFIG_FIELDS as ALLOWED_RUNTIME_CONFIG_FIELDS,
)
from jun_commerce.infrastructure.repositories.runtime_config import (
    RuntimeConfigConflictError,
    RuntimeConfigRecord,
    RuntimeConfigStore,
)
from jun_commerce.infrastructure.scrapers.cache import ResearchTTLCache

from .deps import AppContainer, _research_settings, build_research_service

PATH = "/api/v1/admin/runtime-config"
POLICIES = {("GET", PATH): "admin", ("PUT", PATH): "admin"}


class RuntimeValues(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, hide_input_in_errors=True)
    default_marketplace: str = Field(pattern="^[A-Z]{2}$")
    default_currency: str
    default_target_profit_margin: Decimal = Field(ge=0, le=1)
    cache_ttl_hours: int = Field(strict=True, ge=1, le=720)
    research_max_paid_requests: int = Field(
        strict=True, ge=0, le=RESEARCH_MAX_PAID_REQUESTS_CEILING
    )
    scraper_delay_seconds: float = Field(strict=True, ge=0, le=60)
    scraper_max_retries: int = Field(strict=True, ge=0, le=10)
    scraper_timeout_seconds: float = Field(strict=True, gt=0, le=120)
    llm_provider: Literal["stub", "deepseek", "openai", "anthropic", "local_sft"]
    deepseek_model: str
    openai_model: str | None = None
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]

    @field_validator("default_currency")
    @classmethod
    def currency(cls, v: str) -> str:
        if v not in CURRENCY_CODES:
            raise ValueError("unsupported currency")
        return v

    @field_validator("default_target_profit_margin", mode="before")
    @classmethod
    def margin(cls, v: object) -> object:
        if isinstance(v, (bool, float)):
            raise ValueError("use decimal text")
        return v

    @field_validator("deepseek_model", "openai_model")
    @classmethod
    def model_name(cls, v: str | None) -> str | None:
        if v is None:
            return None
        name = v.strip()
        if (
            not name
            or len(name) > 128
            or not v.isprintable()
            or name.startswith(("/", ".", "~"))
            or ":" in name
            or "\\" in name
            or ".." in name.split("/")
            or any(ch.isspace() for ch in name)
        ):
            raise ValueError("invalid model name")
        return name


class RuntimeRequest(RuntimeValues):
    expected_version: int | None = Field(default=None, ge=0, strict=True)


class RuntimeResponse(RuntimeValues):
    version: int
    updated_by: str | None
    updated_at: str | None
    persisted: bool
    secrets_managed_via_env: Literal[True] = True


def _validated(c: AppContainer, values: Mapping[str, Any]) -> Settings:
    fields = c.settings.model_dump()
    fields.update({k: v for k, v in values.items() if k in ALLOWED_RUNTIME_CONFIG_FIELDS})
    public = RuntimeValues.model_validate({k: fields[k] for k in ALLOWED_RUNTIME_CONFIG_FIELDS})
    return Settings.model_validate(fields | public.model_dump())


@dataclass(frozen=True)
class _RuntimeBundle:
    settings: Settings
    llm: LLMPort
    research: ProductResearchService
    profit: ProfitReconciliationService
    procurement: ProcurementV2Service
    compliance: ServiceComplianceService
    supply_llm: LLMPort | None


def _prepare_runtime_bundle(container: AppContainer, values: Mapping[str, Any]) -> _RuntimeBundle:
    settings = _validated(container, values)
    old = container.settings
    llm_changed = (
        settings.llm_provider != old.llm_provider
        or settings.deepseek_model != old.deepseek_model
        or settings.openai_model != old.openai_model
    )
    llm = container.llm
    if settings.llm_provider == "stub":
        llm = StubLLMAdapter(record_calls=False)
    elif llm_changed:
        try:
            llm = build_llm_adapter(settings)
        except (ValueError, RuntimeError, ImportError):
            llm = StubLLMAdapter(record_calls=False)
    service_llm = None if isinstance(llm, StubLLMAdapter) else llm
    scraper_changed = (
        settings.scraper_delay_seconds != old.scraper_delay_seconds
        or settings.scraper_max_retries != old.scraper_max_retries
        or settings.scraper_timeout_seconds != old.scraper_timeout_seconds
    )
    research: ProductResearchService
    if settings.research_data_mode == "http" and (scraper_changed or llm_changed):
        research = build_research_service(
            _research_settings(settings),
            service_llm,
            fx_resolver=container.product_research_service.fx_resolver,
        )
    else:
        research = copy(container.product_research_service)
        research.llm = service_llm
        research.target = settings.default_target_profit_margin
        research.cache = ResearchTTLCache(ttl_seconds=settings.cache_ttl_hours * 3600)
    vars(research)["target_profit_margin"] = research.target

    procurement = copy(container.procurement_v2_service)
    procurement._llm = llm
    return _RuntimeBundle(
        settings=settings,
        llm=llm,
        research=research,
        profit=replace(container.profit_service, llm=service_llm),
        procurement=procurement,
        compliance=replace(
            container.service_compliance_service, llm=llm, query_rewriter=LLMQueryRewriter(llm)
        ),
        supply_llm=service_llm,
    )


def _publish_runtime_bundle(container: AppContainer, bundle: _RuntimeBundle) -> Settings:
    container.settings = bundle.settings
    container.llm = bundle.llm
    container.product_research_service = bundle.research
    container.profit_service = bundle.profit
    container.procurement_v2_service = bundle.procurement
    container.service_compliance_service = bundle.compliance
    container.supply_chain_service.llm = bundle.supply_llm
    for scenario in container.supply_cases.values():
        scenario.service.llm = bundle.supply_llm
    logging.getLogger("jun_commerce").setLevel(bundle.settings.log_level)
    return bundle.settings


def apply_runtime_config(container: AppContainer, values: Mapping[str, Any]) -> Settings:
    return _publish_runtime_bundle(container, _prepare_runtime_bundle(container, values))


def _response(settings: Settings, record: RuntimeConfigRecord) -> RuntimeResponse:
    return RuntimeResponse.model_validate(
        settings.model_dump(include=set(ALLOWED_RUNTIME_CONFIG_FIELDS))
        | dict(
            version=record.version,
            updated_by=record.updated_by,
            updated_at=record.updated_at,
            persisted=record.version > 0,
        )
    )


def bind_admin_config(
    api: FastAPI,
    current: Callable[[], AppContainer],
    store_getter: Callable[[], RuntimeConfigStore],
    runtime_lock: RLock | None = None,
) -> None:
    lock = runtime_lock or RLock()

    def load() -> RuntimeConfigRecord:
        try:
            return store_getter().load()
        except Exception:
            raise HTTPException(503, "Configuration unavailable") from None

    @api.get(PATH)
    def read() -> RuntimeResponse:
        with lock:
            record = load()
            return _response(_validated(current(), record.values), record)

    @api.put(PATH)
    def update(body: RuntimeRequest, request: Request) -> RuntimeResponse:
        with lock:
            c = current()
            values = body.model_dump(mode="json", exclude={"expected_version"})
            try:
                bundle = _prepare_runtime_bundle(c, values)
            except (ValueError, RuntimeError, ImportError):
                raise HTTPException(503, "Configuration unavailable") from None
            version = load().version if body.expected_version is None else body.expected_version
            try:
                record = store_getter().save(
                    values, updated_by=request.state.account.username, expected_version=version
                )
            except RuntimeConfigConflictError:
                raise HTTPException(409, "Configuration changed") from None
            except Exception:
                raise HTTPException(503, "Configuration unavailable") from None
            return _response(_publish_runtime_bundle(c, bundle), record)
