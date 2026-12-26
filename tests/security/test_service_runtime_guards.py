from datetime import date
from unittest.mock import patch

import pytest
from pydantic import SecretStr

from jun_commerce.config import Settings
from jun_commerce.domain.shared.control_plane import PermissionDenied, Role
from jun_commerce.interfaces.api.service_runtime import build_configured_service_container

KEY = "service-runtime-test-only"


@pytest.mark.parametrize("key", ["", " ", "key-cs-agent", "key-admin", "planner-key", "buyer-key"])
def test_environment_mode_rejects_offline_credentials(key: str) -> None:
    with pytest.raises(ValueError):
        build_configured_service_container(Settings.model_construct(service_api_key=SecretStr(key)))


def test_both_service_resolvers_reject_every_demo_role() -> None:
    settings = Settings.model_construct(service_api_key=SecretStr(KEY))
    container = build_configured_service_container(settings)
    assert KEY not in repr(settings.safe_summary()) and KEY not in repr(container)
    assert container.api_key_resolver is container.service_compliance_service.api_key_resolver
    assert container.api_key_resolver.resolve_role(KEY) is Role.CS_AGENT
    for key in ("key-admin", "key-cs-agent", "planner-key", "buyer-key"):
        with pytest.raises(PermissionDenied):
            container.api_key_resolver.resolve_role(key)


@pytest.mark.parametrize(
    "fields",
    [
        {"erp_mode": "http"},
        {"service_knowledge_mode": "pgvector", "database_url": SecretStr("postgresql://hidden")},
        {"service_knowledge_mode": "pgvector", "embedding_api_base_url": "https://models.invalid"},
    ],
)
def test_incomplete_configuration_does_not_enable_an_unscoped_provider(fields: dict) -> None:
    with pytest.raises(ValueError):
        build_configured_service_container(
            Settings.model_construct(service_api_key=SecretStr(KEY), **fields)
        )


def test_failed_live_search_cannot_expose_sensitive_values_or_use_demo_rules() -> None:
    settings = Settings.model_construct(
        service_api_key=SecretStr(KEY),
        service_knowledge_mode="pgvector",
        database_url=SecretStr("postgresql://hidden"),
        embedding_api_base_url="https://models.invalid",
    )
    service = build_configured_service_container(settings).service_compliance_service
    with (
        patch(
            "jun_commerce.interfaces.api.service_runtime.open_postgres_connection",
            side_effect=RuntimeError("sensitive"),
        ),
        pytest.raises(ValueError, match="Knowledge search unavailable") as exc,
    ):
        service.search_knowledge("退货政策", api_key=KEY, as_of=date(2026, 6, 1))
    assert exc.value.__context__ is None and "sensitive" not in str(exc.value)
