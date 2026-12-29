from datetime import date
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from jun_commerce.config import Settings
from jun_commerce.domain.shared.control_plane import PermissionDenied, Role
from jun_commerce.interfaces.api.app import create_service_app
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


def test_order_reader_requires_exact_store_and_authorized_role() -> None:
    from unittest.mock import Mock

    from jun_commerce.interfaces.api.service_runtime import _OrderEvidence

    client = Mock()
    reader = _OrderEvidence(client, store_name="S")
    assert reader.read_order("O-1", Role.SAFETY_OFFICER) is None
    client.list_sales_orders.assert_not_called()
    row = {"order_sn": "O-1", "store_name": "Other", "state": "shipped", "local_only": False}
    client.list_sales_orders.return_value = {"total": 1, "offset": 0, "items": [row]}
    assert reader.read_order("O-1", Role.CS_AGENT) is None
    row["store_name"] = "S"
    assert reader.read_order("O-1", Role.ADMIN) == ("shipped", False)
    row.update(state="refunded", return_no="R-1")
    client.list_sales_returns.return_value = {
        "total": 1,
        "limit": 100,
        "offset": 0,
        "items": [
            {
                "return_no": "R-1",
                "state": "refunded",
                "currency": "USD",
                "local_only": False,
                "refund_reference": "receipt",
                "refund_view": {
                    "order_sn": "O-1",
                    "store_name": "S",
                    "evidence_status": "matched",
                    **{
                        name: {"currency": "USD", "amount": "1.00"}
                        for name in ("actual", "requested", "authorized")
                    },
                },
            }
        ],
    }
    assert reader.read_order("O-1", Role.CS_AGENT) == ("refunded", True)
    assert reader.read_order("O-1", Role.CS_AGENT, "R-2") == ("", False)
    assert reader.read_order("O-1", Role.CS_AGENT, "R-1") == ("refunded", True)
    row["return_no"] = "R-2"
    assert reader.read_order("O-1", Role.CS_AGENT, "R-2") == ("", False)
    pending = client.list_sales_returns.return_value["items"][0]
    pending.update(return_no="R-2", state="received", refund_reference=None)
    assert reader.read_order("O-1", Role.CS_AGENT, "R-2") == ("", False)
    client.list_sales_orders.side_effect = OSError
    assert reader.read_order("O-1", Role.ADMIN) is None
    assert {call[0] for call in client.method_calls} == {"list_sales_orders", "list_sales_returns"}


def test_fulfillment_requires_matching_scope_and_explicit_quantities() -> None:
    from unittest.mock import Mock

    from jun_commerce.domain.service_compliance.p1_workflows import (
        ReturnDetailRecord,
        ReturnSliceDimension,
    )
    from jun_commerce.interfaces.api.service_runtime import _OrderEvidence

    client = Mock()
    reader = _OrderEvidence(client, store_name="S")
    records = (ReturnDetailRecord("R", "X", "style", "L", "B", "US", 1, "size"),)
    args = ("May", ReturnSliceDimension.SIZE, records)
    assert reader.read_fulfillment(Role.VIEWER, *args) == {}
    client.get_sales_report.assert_not_called()
    summary = {
        "store_name": "S",
        "window_label": "May",
        "skus": ["X"],
        "fulfilled_by_dimension": {"size": {"L": 42, "M": True}, "batch": {"L": 77}},
    }
    client.get_sales_report.return_value = {"summary": summary}
    assert reader.read_fulfillment(Role.CS_AGENT, *args) == {"L": 42}
    for invalid in ({"store_name": "T"}, {"window_label": "June"}, {"skus": ["Y"]}):
        client.get_sales_report.return_value = {"summary": summary | invalid}
        assert reader.read_fulfillment(Role.CS_AGENT, *args) == {}
    client.get_sales_report.assert_called_with()


@pytest.mark.parametrize(
    "key", ["", " ", " leading", "a\nb", "密钥", KEY, "key-admin", "planner-key"]
)
def test_invalid_service_admin_key(key: str) -> None:
    settings = Settings.model_construct(
        service_api_key=SecretStr(KEY), service_admin_api_key=SecretStr(key)
    )
    with pytest.raises(ValueError):
        build_configured_service_container(settings)


def test_standalone_rule_management_requires_separate_admin_key() -> None:
    settings = Settings.model_construct(
        service_api_key=SecretStr(KEY), service_admin_api_key=SecretStr("test-service-admin")
    )
    with patch("jun_commerce.interfaces.api.app.get_settings", return_value=settings):
        app = create_service_app()
    path = "/api/v1/service/knowledge/rules"
    agent = {"X-API-Key": KEY}
    admin = {"X-API-Key": "test-service-admin"}
    identifier = {"rule_id": "exchange-test"}
    rule = dict(
        **identifier,
        source="售后规范",
        section="第二条",
        title="换货",
        text="支持换货。",
        version="v1",
        status="published",
        effective_from="2026-01-01",
        region="US",
        category="electronics",
        allowed_roles=["cs_agent"],
    )
    with TestClient(app) as client:
        assert path + "/{rule_id}" not in app.openapi()["paths"]
        for action, payload in (("get", identifier), ("upsert", rule), ("delete", identifier)):
            pii = "buyer@example.com"
            response = client.post(
                f"{path}/{action}", headers=admin, json={**payload, "rule_id": pii}
            )
            assert response.status_code == 422
            assert pii not in response.text and pii not in str(response.request.url)
        for action, payload in (("upsert", rule), ("delete", identifier)):
            url = f"{path}/{action}"
            assert client.post(url, headers=agent, json=payload).status_code == 403
            assert client.post(url, headers=admin, json=payload).status_code == 200
            read = client.post(path + "/get", headers=agent, json=identifier)
            assert read.status_code == (200 if action == "upsert" else 404)
