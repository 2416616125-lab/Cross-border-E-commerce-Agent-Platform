from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        hide_input_in_errors=True,
        allow_inf_nan=False,
        frozen=True,
    )

    llm_provider: Literal["stub", "openai", "anthropic", "local_sft"] = "stub"
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None
    openai_model: str | None = None
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str | None = None
    deepseek_api_key: SecretStr | None = None
    deepseek_base_url: str | None = None
    cs_sft_base_model_path: Path | None = None
    cs_sft_lora_adapter_path: Path | None = None

    erp_mode: Literal["stub", "http"] = "stub"
    erp_base_url: str | None = None
    erp_app_id: str | None = None
    erp_app_secret: SecretStr | None = None
    data_lab_base_url: str | None = None
    data_lab_api_key: SecretStr | None = None

    default_marketplace: str = Field(default="US", pattern=r"^[A-Z]{2}$")
    default_currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")
    default_target_profit_margin: Decimal = Field(default=Decimal("0.25"), ge=0, le=1)
    cache_ttl_hours: int = Field(default=6, gt=0)
    scraper_delay_seconds: float = Field(default=1.5, ge=0)
    scraper_max_retries: int = Field(default=3, ge=0)
    scraper_timeout_seconds: float = Field(default=15.0, gt=0)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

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
                "llm_provider",
                "erp_mode",
                "default_marketplace",
                "default_currency",
                "default_target_profit_margin",
                "cache_ttl_hours",
                "scraper_delay_seconds",
                "scraper_max_retries",
                "scraper_timeout_seconds",
                "log_level",
            },
        )


def get_settings() -> Settings:
    return Settings()
