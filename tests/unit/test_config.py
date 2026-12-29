import os
from datetime import date
from decimal import Decimal

import pytest
from pydantic import SecretStr, ValidationError

from jun_commerce.config import Settings, get_settings


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for key in tuple(os.environ):
        if key.lower() in Settings.model_fields:
            monkeypatch.delenv(key)


def test_defaults():
    settings = get_settings()
    assert settings.llm_provider == settings.erp_mode == "stub"
    assert settings.default_marketplace == "US"
    assert settings.default_currency == "USD"
    assert isinstance(settings.default_target_profit_margin, Decimal)
    assert settings.default_target_profit_margin == Decimal("0.25")
    assert settings.cache_ttl_hours == 6
    assert settings.scraper_delay_seconds == 1.5
    assert settings.scraper_max_retries == 3
    assert settings.scraper_timeout_seconds == 15
    assert settings.log_level == "INFO"
    assert settings.erp_safety_days == 14
    assert settings.erp_budget_cny == Decimal("10000")
    assert settings.erp_demo_as_of is settings.erp_demo_sku is None


def test_overrides(monkeypatch):
    monkeypatch.setenv("ERP_SAFETY_DAYS", "0")
    monkeypatch.setenv("ERP_BUDGET_CNY", "12345.67")
    monkeypatch.setenv("ERP_DEMO_AS_OF", "2026-03-31")
    monkeypatch.setenv("ERP_DEMO_SKU", "TEE-RD-S")
    monkeypatch.setenv("DEFAULT_TARGET_PROFIT_MARGIN", "0.250000000000000001")
    monkeypatch.setenv("CACHE_TTL_HOURS", "12")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    settings = get_settings()
    assert settings.default_target_profit_margin == Decimal("0.250000000000000001")
    assert settings.cache_ttl_hours == 12
    assert settings.erp_safety_days == 0
    assert settings.erp_budget_cny == Decimal("12345.67")
    assert settings.erp_demo_as_of == date(2026, 3, 31)
    assert settings.erp_demo_sku == "TEE-RD-S"
    assert {
        "erp_safety_days": 0,
        "erp_budget_cny": "12345.67",
        "erp_demo_as_of": "2026-03-31",
        "erp_demo_sku": "TEE-RD-S",
    }.items() <= settings.safe_summary().items()
    assert settings.llm_provider == "openai"
    assert Settings(_env_file=None, cache_ttl_hours=2).cache_ttl_hours == 2


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("default_target_profit_margin", "-0.01"),
        ("default_target_profit_margin", "1.01"),
        ("default_target_profit_margin", 0.1),
        ("cache_ttl_hours", 0),
        ("scraper_delay_seconds", -1),
        ("scraper_max_retries", -1),
        ("scraper_timeout_seconds", 0),
        ("scraper_timeout_seconds", "inf"),
        ("erp_mode", "invalid"),
        ("erp_safety_days", -1),
        ("erp_safety_days", True),
        ("erp_safety_days", 1.0),
        ("erp_budget_cny", True),
        ("erp_budget_cny", 1.25),
        ("erp_budget_cny", 0),
        ("erp_budget_cny", "-1"),
        ("erp_demo_as_of", "2026-02-30"),
    ],
)
def test_invalid_settings(field, value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field: value})


def test_safe_summary():
    fields = [key for key in Settings.model_fields if key.endswith(("_api_key", "_app_secret"))]
    values = dict.fromkeys(fields, "private-marker")
    settings = Settings(
        _env_file=None,
        openai_base_url="private-marker",
        supplier_catalog_path="private-marker.csv",
        **values,
    )
    assert len(fields) == 11 and {"service_api_key", "service_admin_api_key"} <= set(fields)
    assert all(isinstance(getattr(settings, field), SecretStr) for field in fields)
    summary = settings.safe_summary()
    assert not set(summary).intersection(fields + ["supplier_catalog_path"])
    assert summary["default_currency"] == "USD"
    assert "private-marker" not in str(summary)


def test_service_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SERVICE_API_KEY", "private-marker")
    monkeypatch.setenv("SERVICE_ADMIN_API_KEY", "private-admin")
    monkeypatch.setenv("SERVICE_STORE_NAME", "private-store")
    monkeypatch.setenv("SERVICE_KNOWLEDGE_MODE", "pgvector")
    settings = get_settings()
    assert settings.service_api_key.get_secret_value() == "private-marker"
    assert settings.service_admin_api_key.get_secret_value() == "private-admin"
    assert "service_admin_api_key" not in settings.safe_summary()
    assert settings.service_store_name == "private-store"
    assert settings.service_knowledge_mode == "pgvector"
    assert "private-" not in str(settings.safe_summary())


def test_deepseek_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    assert get_settings().deepseek_model == "deepseek-chat"
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_MODEL", "custom-chat")
    for name in (
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_BASE_URL",
        "OPENAI_BASE_URL",
        "CS_SFT_BASE_MODEL_PATH",
    ):
        monkeypatch.setenv(name, "private-marker")
    settings = get_settings()
    assert settings.llm_provider == "deepseek"
    assert settings.deepseek_model == "custom-chat"
    summary = settings.safe_summary()
    assert summary["deepseek_model"] == "custom-chat"
    assert "private-marker" not in str(summary)
    assert not any(k.endswith(("_api_key", "_base_url", "_path")) for k in summary)


def test_database_and_models(monkeypatch: pytest.MonkeyPatch) -> None:
    assert get_settings().safe_summary()["database_configured"] is False
    names = (
        "DATABASE_URL",
        "EMBEDDING_API_KEY",
        "RERANKER_API_KEY",
        "EMBEDDING_API_BASE_URL",
        "RERANKER_API_BASE_URL",
    )
    for name in names:
        monkeypatch.setenv(name, "private-marker")
    settings = get_settings()
    assert isinstance(settings.database_url, SecretStr)
    summary = settings.safe_summary()
    assert summary["database_configured"] is True
    assert summary["embedding_model"] == "bge-m3"
    assert summary["reranker_model"] == "bge-reranker-v2-m3"
    assert "private-marker" not in str(summary)
    assert not any(name.lower() in summary for name in names)


def test_research_data_mode(monkeypatch):
    assert get_settings().safe_summary()["research_data_mode"] == "golden"
    monkeypatch.setenv("RESEARCH_DATA_MODE", "http")
    assert get_settings().safe_summary()["research_data_mode"] == "http"
    monkeypatch.setenv("RESEARCH_DATA_MODE", "invalid")
    with pytest.raises(ValidationError):
        get_settings()


def test_trends_proxy_secret(monkeypatch):
    proxy = "http://user:private-marker@127.0.0.1:7897"
    monkeypatch.setenv("TRENDS_PROXY", proxy)
    settings = get_settings()
    assert isinstance(settings.trends_proxy, SecretStr)
    assert settings.trends_proxy.get_secret_value() == proxy
    assert "trends_proxy" not in settings.safe_summary()
    assert "private-marker" not in repr(settings) + settings.model_dump_json()


@pytest.mark.parametrize(
    "proxy",
    [
        "ftp://user:private-marker@host",
        "https://user:private-marker@localhost:7897",
        "socks5://private-marker@localhost:7897",
        "socks5h://private-marker@localhost:7897",
        "https:///private-marker",
        "http://user:private-marker@:1234",
        "socks5://private-marker:65536",
        "http://private-marker bad",
        "https://[private-marker",
        "private-marker",
    ],
)
def test_trends_proxy_invalid(proxy):
    with pytest.raises(ValidationError, match="http://") as error:
        Settings(trends_proxy=proxy)
    assert "private-marker" not in str(error.value)


def test_bootstrap_settings_do_not_appear_in_summary(monkeypatch):
    monkeypatch.setenv("ADMIN_INITIAL_PASSWORD", "synthetic-marker")
    monkeypatch.setenv("MAINTAINER_INITIAL_PASSWORD", "synthetic-other")
    monkeypatch.setenv("SEED_DEMO_ACCOUNTS", "false")
    settings = get_settings()
    assert not settings.seed_demo_accounts
    assert isinstance(settings.admin_initial_password, SecretStr)
    assert isinstance(settings.maintainer_initial_password, SecretStr)
    assert "synthetic-" not in str(settings.safe_summary()) + repr(settings)
