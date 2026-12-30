"""Authorization, data minimization and shared capacity at the HTTP boundary."""

from dataclasses import replace
from datetime import date, timedelta
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from jun_commerce.config import Settings
from jun_commerce.infrastructure.llm import StubLLMAdapter
from jun_commerce.infrastructure.repositories.runtime_config import InMemoryRuntimeConfigStore
from jun_commerce.interfaces.api import admin_config, data_lab, operations
from jun_commerce.interfaces.api.admin_config import ALLOWED_RUNTIME_CONFIG_FIELDS
from jun_commerce.interfaces.api.app import create_app
from jun_commerce.interfaces.api.deps import build_default_container

OPS = "/api/v1/operations/"
CONFIG = "/api/v1/admin/runtime-config"
BILL = dict(store_id="US-DEMO", month="2026-12")
CS = {"X-API-Key": "key-cs-agent"}
ADMIN = {"X-API-Key": "key-admin"}
LAB = "/data-lab/"
DOCUMENT = "documents/after-sales-manual.md"
PATHS = ("knowledge/status", "documents", DOCUMENT, "warehouse/tables")


@pytest.fixture
def client():
    with TestClient(create_app(knowledge_queue_timeout_seconds=0.05)) as api:
        yield api


def login(client, name):
    response = client.post("/api/v1/auth/login", json=dict(username=name, password=name + "-demo"))
    assert response.status_code == 200
    return {"Authorization": "Bearer " + response.json()["access_token"]}


@pytest.fixture
def scoped_stores(monkeypatch):
    shop = next(s for s in operations.read_stores()[1] if s.store_id == BILL["store_id"])
    visible = replace(shop, access=("finance_demo", "ads_demo"))
    hidden = replace(shop, store_id="unassigned", access=("ops_demo",))
    monkeypatch.setattr(operations, "read_stores", lambda: (False, [visible, hidden]))


@pytest.mark.usefixtures("scoped_stores")
def test_sod_and_review_state(client):
    finance = login(client, "finance_demo")
    bill = client.post(OPS + "statements", headers=finance, json=BILL).json()
    issue = next(i for i in bill["issues"] if i["difference"] == 8000)
    body = dict(
        **BILL,
        key=issue["key"],
        source=issue["source"],
        version=0,
        action="receipt",
        reference="B1",
        recovered="80.00",
        owner="finance_demo",
        due="2027-01-03",
        note="receipt",
    )

    def resolve(headers=finance, **changes):
        return client.post(OPS + "resolve", headers=headers, json=body | changes)

    for field in ("recorded_by", "actor"):
        assert resolve(**{field: "ops_demo"}).status_code == 422
    assert resolve(login(client, "ads_demo")).status_code == 403
    assert resolve(store_id="unassigned").status_code == 403
    assert resolve().json()["recorded_by"] == "finance_demo"
    assert resolve(action="verify", version=1).status_code == 403
    for action in ("assign", "normal", "receipt", "claim"):
        assert resolve(action=action, version=1).status_code == 422


@pytest.mark.usefixtures("scoped_stores")
def test_evidence_never_posts_cash_or_cost(client):
    auth = login(client, "finance_demo")
    denied = login(client, "ads_demo")
    body = dict(
        **BILL,
        evidence_type="bank_receipt",
        format="json",
        items=[dict(reference="R9", amount="99.99", evidence_date="2026-12-10")],
    )
    for endpoint, payload in (("evidence/import", body), ("evidence/list", BILL)):
        assert client.post(OPS + endpoint, headers=denied, json=payload).status_code == 403
        assert (
            client.post(
                OPS + endpoint, headers=auth, json=payload | {"store_id": "unassigned"}
            ).status_code
            == 403
        )

    def balances():
        bill = client.post(OPS + "statements", headers=auth, json=BILL).json()
        profit = client.post(
            OPS + "profit",
            headers=auth,
            json=dict(store_id="US-DEMO", start="2026-12-08", end="2026-12-14"),
        ).json()
        assert "cost" in profit["total"]
        assert any(
            line["bridge"]["cogs_usd"] is not None or line["bridge"]["cogs_converted"] is not None
            for line in profit["lines"]
        )
        return bill["received"], bill["recovered"], profit

    before = balances()
    result = client.post(OPS + "evidence/import", headers=auth, json=body).json()
    assert result["imported_count"] == 1
    assert result["external_bank_call"] is False and result["auto_cost_reversal"] is False
    assert balances() == before


def test_policy_rechecks_published_rules_on_every_read(client):
    ads = login(client, "ads_demo")
    finance = login(client, "finance_demo")
    scope = dict(store_id="US-DEMO")
    body = dict(
        **scope,
        version=0,
        brand_terms=["white"],
        trademarks=["jun"],
        prohibited_phrases=["shirt"],
        source="manual",
        policy_version="v1",
        note="reviewed",
        linked_rule_ids=["returns"],
    )
    get = OPS + "search-policy/get"
    save = OPS + "search-policy/upsert"
    assert client.post(get, headers=finance, json=scope).status_code == 403
    assert client.post(save, headers=finance, json=body).status_code == 403
    initial = client.post(get, headers=ads, json=scope).json()
    eligible = {r["rule_id"] for r in initial["available_knowledge_rules"]}
    assert "returns" in eligible
    for key in ("draft", "withdrawn", "missing", "expired", "future", "review", "internal"):
        assert key not in eligible
        response = client.post(save, headers=ads, json=body | {"linked_rule_ids": [key]})
        assert response.status_code == 422, key
    saved = client.post(save, headers=ads, json=body).json()
    assert saved["linked_rule_ids"] == ["returns"]
    assert saved["external_write"] is False and saved["auto_negative_keywords"] is False
    rules = "/api/v1/service/knowledge/rules/"
    rule = client.post(rules + "get", headers=ADMIN, json={"rule_id": "returns"}).json()
    assert rule["status"] == "published"
    withdrawn = rule | {"status": "withdrawn", "version": "v2"}
    assert client.post(rules + "upsert", headers=ADMIN, json=withdrawn).status_code == 200
    current = client.post(get, headers=ads, json=scope).json()
    assert current["linked_rule_ids"] == current["active_linked_rules"] == []
    assert current["filtered_linked_rule_ids"] == ["returns"]


def test_runtime_authentication_and_public_schema(client):
    for headers, status in (
        (ADMIN, 401),
        (login(client, "ops_demo"), 403),
        (login(client, "maintainer"), 403),
    ):
        assert client.get(CONFIG, headers=headers).status_code == status
        assert client.put(CONFIG, headers=headers, json={}).status_code == status
    auth = login(client, "admin")
    fields = (
        "openai_api_key",
        "deepseek_api_key",
        "database_url",
        "trends_proxy",
        "erp_app_secret",
        "service_api_key",
    )
    marker = "synthetic-private-value"
    c = client.app.state.container
    c.settings = c.settings.model_copy(
        update={k: SecretStr("http://" + marker + ".invalid") for k in fields}
    )
    response = client.get(CONFIG, headers=auth)
    assert response.status_code == 200 and marker not in response.text
    public = response.json()
    assert set(fields).isdisjoint(public)
    valid = {key: public[key] for key in ALLOWED_RUNTIME_CONFIG_FIELDS}
    invalid = [{key: marker} for key in fields] + [
        {"research_max_paid_requests": 13},
        {"default_target_profit_margin": 0.2},
    ]
    for change in invalid:
        result = client.put(CONFIG, headers=auth, json=valid | change)
        assert result.status_code == 422 and marker not in result.text
    assert client.get(CONFIG, headers=auth).json() == public


def test_research_request_obeys_server_ceiling(client):
    auth = login(client, "ops_demo")
    c = client.app.state.container
    # Keep the offline collectors. Only the HTTP budget path needs exercising.
    c.settings = c.settings.model_copy(
        update=dict(research_data_mode="http", research_max_paid_requests=1)
    )
    result = client.post(
        "/api/v1/product-research/chat",
        headers=auth,
        json=dict(query="台灯 产品调研", paid_request_limit=12, use_llm=False),
    )
    assert result.status_code == 200
    assert result.json()["paid_limit"] == 1 and result.json()["paid_attempts"] <= 1


def test_lab_authentication_and_capacity(client):
    bearer = login(client, "admin")
    limiter = client.app.state.container.knowledge_limiter
    for path in PATHS:
        url = LAB + path
        for headers in ({}, bearer, [*CS.items(), *ADMIN.items()]):
            assert client.get(url, headers=headers).status_code == 401
        assert client.get(url, headers={"X-API-Key": "invalid"}).status_code == 403
        with limiter.acquire_slot(), limiter.acquire_slot():
            busy = client.get(url, headers=CS)
            assert busy.status_code == 429 and int(busy.headers["Retry-After"]) >= 1
        assert client.get(url, headers=CS).status_code == 200


def test_lab_identity_cannot_be_overridden(client):
    results = {}
    for path in PATHS:
        response = client.get(LAB + path, headers=CS)
        assert response.status_code == 200
        for params, headers in (
            ({"role": "admin"}, CS),
            ({"claimed_role": "admin"}, CS),
            ({}, CS | {"X-Role": "admin"}),
        ):
            attempt = client.get(LAB + path, params=params, headers=headers)
            assert attempt.status_code == 200 and attempt.content == response.content
        if path == DOCUMENT:
            assert "退货内部复核流程" not in response.text
        else:
            results[path] = response.json()
            assert results[path]["role"] == "cs_agent"
    docs = results["documents"]["documents"]
    assert all("restricted" not in doc["name"] for doc in docs)
    count = results["knowledge/status"]["chunks_count"]
    assert count == sum(doc["chunks_count"] for doc in docs)
    assert count < client.get(LAB + "knowledge/status", headers=ADMIN).json()["chunks_count"]
    assert {t["table_name"] for t in results["warehouse/tables"]["tables"]} == {
        "knowledge_rules",
        "rma_records",
        "service_conversation_turns",
    }


def test_lab_document_disclosure(client):
    url = LAB + "documents/"
    missing = client.get(url + "absent.md", headers=CS)
    assert missing.status_code == 404
    for name in (
        "../.env",
        "..%2f.env",
        "AGENTS.md",
        "/etc/passwd",
        r"..\secret",
        "after-sales-manual-restricted.md",
    ):
        response = client.get(url + name, headers=CS)
        assert response.status_code == 404
        assert response.json() in ({"detail": "Not Found"}, {"detail": "Document not found"})
        if name.endswith("restricted.md"):
            assert response.content == missing.content


def test_lab_warehouse_scrubs_samples(client, monkeypatch):
    case = SimpleNamespace(message="Hello, I am Zhang Weiming buyer@example.com 13812345678")
    cases = replace(data_lab.load_golden_service_cases(), inquiry_cases={i: case for i in range(5)})
    monkeypatch.setattr(data_lab, "load_golden_service_cases", lambda: cases)
    for headers in (ADMIN, CS):
        result = client.get(LAB + "warehouse/tables", headers=headers)
        tables = {t["table_name"]: t for t in result.json()["tables"]}
        assert not tables.keys() & {
            "accounts",
            "account_sessions",
            "account_audit_entries",
            "account_login_attempts",
            "runtime_config",
        }
        assert all(len(t["sample_rows"]) <= 3 for t in tables.values())
        assert len(tables["service_conversation_turns"]["sample_rows"]) == 3
        assert result.json()["backend"] == "memory"
        assert all(
            row["redacted_user_text"] == "[REDACTED_TEXT]"
            for row in tables["service_conversation_turns"]["sample_rows"]
        )
        for marker in (
            "Zhang Weiming",
            "password_hash",
            "token_hash",
            "buyer@example.com",
            "13812345678",
        ):
            assert marker not in result.text


def test_runtime_save_failure_and_switch_to_stub(client):
    auth = login(client, "admin")
    c = client.app.state.container
    initial = client.get(CONFIG, headers=auth).json()
    payload = {k: initial[k] for k in ALLOWED_RUNTIME_CONFIG_FIELDS}
    c.settings = c.settings.model_copy(
        update={"deepseek_api_key": SecretStr("synthetic-test-token")}
    )
    with patch(
        "jun_commerce.infrastructure.llm.openai_compatible._post",
        return_value=(200, '{"choices":[{"message":{"content":"test"}}]}'),
    ) as transport:
        online = client.put(CONFIG, headers=auth, json=payload | {"llm_provider": "deepseek"})
    assert online.status_code == 200
    old = c.llm
    ops = login(client, "ops_demo")
    assert (
        client.post("/api/v1/profit/explain", headers=ops, json={"order_nos": ["P1"]}).status_code
        == 200
    )
    transport.assert_called_once()
    transport.reset_mock()
    assert c.llm is c.profit_service.llm is c.procurement_v2_service._llm is old
    assert c.product_research_service.llm is c.service_compliance_service.llm is old
    assert c.supply_chain_service.llm is old
    assert all(case.service.llm is old for case in c.supply_cases.values())

    def snapshot():
        return tuple(
            map(
                id,
                (
                    c.settings,
                    c.llm,
                    c.profit_service,
                    c.profit_service.llm,
                    c.product_research_service,
                    c.product_research_service.cache,
                    c.product_research_service.target,
                    c.product_research_service.llm,
                    c.procurement_v2_service,
                    c.procurement_v2_service._llm,
                    c.service_compliance_service,
                    c.service_compliance_service.llm,
                    c.service_compliance_service.query_rewriter,
                    c.service_compliance_service.query_rewriter.llm,
                    c.supply_chain_service,
                    c.supply_chain_service.llm,
                    *(case.service.llm for case in c.supply_cases.values()),
                ),
            )
        )

    before = snapshot()
    payload.update(llm_provider="stub", default_target_profit_margin="0.41")
    with (
        patch.object(admin_config, "ResearchTTLCache", side_effect=RuntimeError),
        patch.object(InMemoryRuntimeConfigStore, "save") as save,
        patch.object(InMemoryRuntimeConfigStore, "load") as load,
    ):
        assert client.put(CONFIG, headers=auth, json=payload).status_code == 503
        save.assert_not_called()
        load.assert_not_called()
    assert snapshot() == before
    with patch.object(InMemoryRuntimeConfigStore, "save", side_effect=RuntimeError):
        assert client.put(CONFIG, headers=auth, json=payload).status_code == 503
    assert snapshot() == before
    assert (
        client.put(CONFIG, headers=auth, json=payload | {"expected_version": 0}).status_code == 409
    )
    assert snapshot() == before
    assert client.get(CONFIG, headers=auth).json() == online.json()
    assert client.put(CONFIG, headers=auth, json=payload).status_code == 200
    assert isinstance(c.llm, StubLLMAdapter)
    assert c.profit_service.llm is c.supply_chain_service.llm is None
    assert all(case.service.llm is None for case in c.supply_cases.values())
    assert c.product_research_service.llm is None
    assert c.procurement_v2_service._llm is c.llm
    assert (
        c.service_compliance_service.llm is c.service_compliance_service.query_rewriter.llm is c.llm
    )
    profit = client.post("/api/v1/profit/explain", headers=ops, json={"order_nos": ["P1"]})
    assert profit.status_code == 200 and not profit.json()["used_llm"]
    c.product_research_service.answer_qna("什么是 FBA？")
    c.service_compliance_service.handle_customer_inquiry(
        "退货政策",
        session_id="offline",
        api_key="key-cs-agent",
        as_of=c.knowledge_date,
        region=c.region,
        category=c.category,
    )
    transport.assert_not_called()
    assert not c.llm.calls


def test_demo_credential_never_opens_database(client):
    c = client.app.state.container
    c.settings = c.settings.model_copy(
        update={"database_url": SecretStr("postgresql://unused.invalid")}
    )
    with patch.object(data_lab, "open_postgres_connection") as connect:
        for headers in (ADMIN, CS):
            assert (
                client.get(LAB + "warehouse/tables", headers=headers).json()["backend"] == "memory"
            )
        connect.assert_not_called()
    c.settings = c.settings.model_copy(update={"service_admin_api_key": SecretStr("key-admin")})
    for credential in (None, "", "key-admin", "key-cs-agent", "unknown"):
        assert not data_lab._is_provisioned_service_credential(c, credential)
    assert client.get(LAB + "warehouse/tables", headers=ADMIN).status_code == 403


def test_rule_metadata_never_reaches_warehouse(client):
    c = client.app.state.container
    store = c.service_compliance_service.knowledge_store
    rule = next(r for r in store.list_rules() if data_lab.Role.CS_AGENT in r.allowed_roles)
    prose = "Hello I am Zhang Weiming"
    store.upsert_rule(replace(rule, rule_id="000-probe", title=prose, source=prose, version=prose))
    digest = sha256(b"000-probe").hexdigest()[:12]
    for headers in (CS, ADMIN):
        demo = client.get(LAB + "warehouse/tables", headers=headers)
        assert demo.is_success and "Zhang Weiming" not in demo.text and digest not in demo.text
    c.settings = c.settings.model_copy(
        update={
            "service_api_key": SecretStr("live-agent"),
            "service_admin_api_key": SecretStr("live-admin"),
        }
    )
    for key in ("live-agent", "live-admin"):
        result = client.get(LAB + "warehouse/tables", headers={"X-API-Key": key})
        assert result.status_code == 200
        assert "Zhang Weiming" not in result.text and "000-probe" not in result.text
        table = next(t for t in result.json()["tables"] if t["table_name"] == "knowledge_rules")
        assert [col["name"] for col in table["columns"]] == [
            "rule_hash",
            "status",
            "region",
            "category",
            "chunk_index",
        ]
        assert table["columns"][-1]["type"] == "bigint"
        assert table["sample_rows"][0]["rule_hash"] == digest


def test_inventory_publications_cannot_restore_retired_model():
    retired = Mock()
    c = build_default_container(
        Settings.model_construct(
            llm_provider="deepseek", deepseek_api_key=SecretStr("synthetic-test-token")
        ),
        llm=retired,
    )
    with (
        patch("jun_commerce.interfaces.api.app.build_default_container", return_value=c),
        TestClient(create_app()) as api,
    ):
        auth = login(api, "admin")
        ops = login(api, "ops_demo")
        assert c.procurement_v2_service._llm is c.supply_chain_service.llm is retired
        initial = api.get(CONFIG, headers=auth).json()
        payload = {k: initial[k] for k in ALLOWED_RUNTIME_CONFIG_FIELDS}
        assert api.put(CONFIG, headers=auth, json=payload | {"llm_provider": "stub"}).is_success
        retired.reset_mock()
        base = "/api/v1/procurement"

        def check_plan():
            result = api.post(
                base + "/v2/plan",
                headers=ops,
                json={"query": "30天 预算10万元 高利润 单位贡献利润"},
            )
            assert result.is_success
            assert not retired.mock_calls
            assert isinstance(c.llm, StubLLMAdapter)
            assert c.procurement_v2_service._llm is c.llm
            assert c.supply_chain_service.llm is None
            assert all(case.service.llm is None for case in c.supply_cases.values())

        for version, status in enumerate(("blocked", "ok")):
            change = dict(
                version=version,
                reason="资质复核",
                compliance_status=status,
                quality_note="抽检通过",
            )
            response = api.patch(base + "/suppliers/SUP-B/compliance", headers=ops, json=change)
            assert response.is_success and response.json()["effective_status"] == status
            check_plan()
        with patch("jun_commerce.interfaces.api.purchase_plans.date", wraps=date) as clock:
            clock.today.return_value = date.today() + timedelta(days=1)
            check_plan()
            clock.today.assert_called()
        assert api.post(base + "/erp/reload", headers=login(api, "maintainer")).is_success
        check_plan()


def test_policy_checks_shop_and_catalog_scope(client):
    rules = "/api/v1/service/knowledge/rules/"
    base = client.post(rules + "get", headers=ADMIN, json={"rule_id": "returns"}).json()
    assert (base["status"], base["region"], base["category"]) == ("published", "US", "electronics")
    for key, region, category in (
        ("jp-only", "JP", "ALL"),
        ("global-rule", "ALL", "ALL"),
        ("us-apparel", "US", "apparel"),
    ):
        rule = dict(base, rule_id=key, region=region, category=category)
        assert client.post(rules + "upsert", headers=ADMIN, json=rule).status_code == 200

    ads = login(client, "ads_demo")
    scope = dict(store_id="US-DEMO")
    policy = OPS + "search-policy/"
    current = client.post(policy + "get", headers=ads, json=scope).json()
    eligible = {r["rule_id"] for r in current["available_knowledge_rules"]}
    assert {"returns", "global-rule"} <= eligible
    assert eligible.isdisjoint({"jp-only", "us-apparel"})
    body = dict(
        **scope,
        version=0,
        brand_terms=["white"],
        trademarks=["jun"],
        prohibited_phrases=["shirt"],
        source="manual",
        policy_version="v1",
        note="reviewed",
    )
    for key in ("jp-only", "us-apparel"):
        rejected = client.post(
            policy + "upsert", headers=ads, json=dict(body, linked_rule_ids=[key])
        )
        assert rejected.status_code == 422
    saved = client.post(
        policy + "upsert", headers=ads, json=dict(body, linked_rule_ids=["global-rule"])
    )
    assert saved.status_code == 200
    assert [r["rule_id"] for r in saved.json()["active_linked_rules"]] == ["global-rule"]


def test_shop_region_precedence_and_unknown():
    shop = operations.read_stores()[1][0]
    for store_id, currency, expected in (
        (" de_demo ", "EUR", "DE"),
        ("unknown", " cad ", "CA"),
        ("unknown", "XYZ", None),
    ):
        assert (
            operations._shop_region(replace(shop, store_id=store_id, currency=currency)) == expected
        )


def test_unimplemented_provider_does_not_report_research_calls(client):
    admin = login(client, "admin")
    initial = client.get(CONFIG, headers=admin).json()
    payload = {k: initial[k] for k in ALLOWED_RUNTIME_CONFIG_FIELDS}
    payload["llm_provider"] = "anthropic"
    assert client.put(CONFIG, headers=admin, json=payload).status_code == 200
    response = client.post(
        "/api/v1/product-research/chat",
        headers=login(client, "ops_demo"),
        json=dict(query="什么是 FBA？", use_llm=True),
    )
    assert response.status_code == 200
    assert response.json()["llm_provider"] is None
    assert response.json()["llm_attempts"] == 0
