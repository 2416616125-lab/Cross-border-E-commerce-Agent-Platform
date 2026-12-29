import re
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

MAX_PAID_RESEARCH_REQUESTS = 4
RESEARCH_MAX_PAID_REQUESTS_CEILING = 12


def validate_trends_proxy(raw: str | None) -> None:
    if raw is None:
        return
    try:
        parts = urlsplit(raw)
        host = parts.hostname or ""
        if (
            parts.scheme == "http"
            and host
            and parts.port != 0
            and not parts.netloc.endswith(":")
            and not re.search(r"[\s\x00-\x1f]", raw)
            and (
                ":" in host
                or all(
                    re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
                    for label in host.removesuffix(".").split(".")
                )
            )
        ):
            return
    except ValueError:
        pass
    raise ValueError("仅支持 http:// 代理，请提供有效主机名")


class AccountSettings(BaseSettings):
    """Read only authentication settings when building an embedded API."""

    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", frozen=True, hide_input_in_errors=True
    )
    database_url: SecretStr | None = None
    seed_demo_accounts: bool = True
    admin_initial_password: SecretStr | None = None
    maintainer_initial_password: SecretStr | None = None

    def required_database(self) -> SecretStr:
        if not self.database_url or not self.database_url.get_secret_value().strip():
            raise ValueError("DATABASE_URL required")
        return self.database_url


class Settings(AccountSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="forbid",
        hide_input_in_errors=True,
        allow_inf_nan=False,
        frozen=True,
    )

    llm_provider: Literal["stub", "deepseek", "openai", "anthropic", "local_sft"] = "stub"
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None
    openai_model: str | None = None
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str | None = None
    deepseek_api_key: SecretStr | None = None
    deepseek_model: str = "deepseek-chat"
    deepseek_base_url: str | None = None
    cs_sft_base_model_path: Path | None = None
    cs_sft_lora_adapter_path: Path | None = None

    erp_mode: Literal["stub", "http"] = "stub"
    research_data_mode: Literal["golden", "http"] = "golden"
    erp_base_url: str | None = None
    erp_app_id: str | None = None
    erp_app_secret: SecretStr | None = None
    erp_safety_days: int = Field(default=14, ge=0)
    erp_budget_cny: Decimal = Field(default=Decimal("10000"), gt=0)
    erp_demo_as_of: date | None = None
    erp_demo_sku: str | None = None
    data_lab_base_url: str | None = None
    trends_proxy: SecretStr | None = None
    searchapi_api_key: SecretStr | None = None
    serpapi_api_key: SecretStr | None = None
    supplier_catalog_path: Path | None = None

    data_lab_api_key: SecretStr | None = None

    service_api_key: SecretStr | None = None
    service_admin_api_key: SecretStr | None = None
    service_store_name: str | None = None
    service_knowledge_mode: Literal["golden", "pgvector"] = "golden"
    embedding_api_base_url: str | None = None
    embedding_api_key: SecretStr | None = None
    embedding_model: str = "bge-m3"
    reranker_api_base_url: str | None = None
    reranker_api_key: SecretStr | None = None
    reranker_model: str = "bge-reranker-v2-m3"

    default_marketplace: str = Field(default="US", pattern=r"^[A-Z]{2}$")
    default_currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")
    default_target_profit_margin: Decimal = Field(default=Decimal("0.25"), ge=0, le=1)
    cache_ttl_hours: int = Field(default=6, gt=0)
    research_max_paid_requests: int = Field(
        default=MAX_PAID_RESEARCH_REQUESTS, ge=0, le=RESEARCH_MAX_PAID_REQUESTS_CEILING
    )
    scraper_delay_seconds: float = Field(default=1.5, ge=0)
    scraper_max_retries: int = Field(default=3, ge=0)
    scraper_timeout_seconds: float = Field(default=15.0, gt=0)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    @field_validator("trends_proxy")
    @classmethod
    def validate_proxy(cls, value: SecretStr | None) -> SecretStr | None:
        validate_trends_proxy(value.get_secret_value() if value is not None else None)
        return value

    @field_validator("erp_budget_cny", mode="before")
    @classmethod
    def validate_budget(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, (Decimal, str, int)):
            raise ValueError("Expected a decimal string, Decimal or integer budget")
        return value

    @field_validator("erp_safety_days", mode="before")
    @classmethod
    def validate_safety_days(cls, value: object) -> object:
        if isinstance(value, (bool, float)):
            raise ValueError("Expected integer safety days")
        return value

    @field_validator("default_target_profit_margin", mode="before")
    @classmethod
    def reject_float_margin(cls, value: object) -> object:
        if isinstance(value, float):
            raise ValueError("Use a decimal string or Decimal for the profit margin")
        return value

    def safe_summary(self) -> dict[str, object]:
        """Only expose operational settings, excluding credentials, paths and endpoints."""
        return self.model_dump(
            mode="json",
            include={
                "embedding_model",
                "reranker_model",
                "llm_provider",
                "deepseek_model",
                "openai_model",
                "erp_mode",
                "research_data_mode",
                "research_max_paid_requests",
                "erp_safety_days",
                "erp_budget_cny",
                "erp_demo_as_of",
                "erp_demo_sku",
                "default_marketplace",
                "default_currency",
                "default_target_profit_margin",
                "cache_ttl_hours",
                "scraper_delay_seconds",
                "scraper_max_retries",
                "scraper_timeout_seconds",
                "log_level",
            },
        ) | {"database_configured": bool(self.database_url)}


def get_settings() -> Settings:
    return Settings()
