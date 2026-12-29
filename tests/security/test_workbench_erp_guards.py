from dataclasses import replace
from datetime import date, timedelta
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from typer.testing import CliRunner

from jun_commerce.application.account_service import AccountOperationError
from jun_commerce.config import Settings
from jun_commerce.domain.shared.accounts import AccountType, AuthenticationError, FeatureCode
from jun_commerce.domain.shared.control_plane import PermissionDenied, Role
from jun_commerce.infrastructure.erp.refund_evidence import ERPRefundEvidenceAdapter
from jun_commerce.infrastructure.scrapers.http_scrapers import HttpResearchDataProvider
from jun_commerce.interfaces.api.app import create_app
from jun_commerce.interfaces.api.deps import build_default_container, runtime_accounts
from jun_commerce.interfaces.api.purchase_plans import plan_service
from jun_commerce.interfaces.api.service_runtime import build_configured_service_container
from jun_commerce.interfaces.cli.main import app as cli

API = "jun_commerce.interfaces.api.app."
CLI = "jun_commerce.interfaces.cli.main."
TRANSPORT = "jun_commerce.infrastructure.erp.jun_commerce_erp._transport"


def configured(**updates):
    return Settings(
        _env_file=None,
        erp_mode="http",
        llm_provider="stub",
        research_data_mode="golden",
        seed_demo_accounts=False,
        erp_base_url="https://guard.invalid",
        erp_app_id="guard-client",
        erp_app_secret=SecretStr("guard-secret"),
        service_api_key=None,
    ).model_copy(update=updates)


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"seed_demo_accounts": True}, "Disable SEED_DEMO_ACCOUNTS"),
        *[
            ({"erp_base_url": url}, "Invalid ERP base URL")
            for url in (
                "http://guard.invalid",
                "https://user:guard-secret@guard.invalid",
                "https://guard.invalid?q=guard-secret",
                "https://guard.invalid/\n",
            )
        ],
        ({"erp_app_id": None}, "Missing ERP HTTP configuration"),
        ({"erp_app_id": " "}, "Missing ERP HTTP configuration"),
        ({"erp_app_secret": None}, "Missing ERP HTTP configuration"),
        ({"erp_app_secret": SecretStr(" ")}, "Missing ERP HTTP configuration"),
        ({"service_store_name": "Store\n"}, "Invalid ERP store name"),
    ],
)
def test_invalid_configuration_precedes_database_and_transport(change, reason):
    settings = configured(**change)
    with (
        patch(API + "get_settings", return_value=settings),
        patch(CLI + "get_settings", return_value=settings),
        patch(API + "runtime_accounts") as accounts,
        patch(CLI + "_prepare_database") as database,
        patch(CLI + "uvicorn.run") as serve,
        patch(TRANSPORT) as remote,
    ):
        with (
            pytest.raises(ValueError, match=reason) as failure,
            TestClient(create_app(research_from_env=True)),
        ):
            pytest.fail("unexpected startup")
        result = CliRunner().invoke(cli, ["serve"])
        assert result.exit_code == 1 and "配置无效" in result.output
        for marker in ("guard.invalid", "guard-client", "guard-secret"):
            assert marker not in str(failure.value) + result.output
        for target in (accounts, database, serve, remote):
            target.assert_not_called()


@pytest.mark.parametrize("unsafe", ["business", "admin", "maintainer"])
def test_existing_accounts_are_preserved(account_database, monkeypatch, unsafe):
    for name in ("admin", "maintainer"):
        if unsafe != name:
            monkeypatch.setenv(name.upper() + "_INITIAL_PASSWORD", name + "-changed")
    accounts = runtime_accounts("workbench")
    _, admin = accounts.login("admin", "admin-demo" if unsafe == "admin" else "admin-changed")
    if unsafe != "business":
        for account in accounts.list_accounts(admin):
            if account.account_type is AccountType.BUSINESS:
                accounts.set_account_active(admin, account.account_id, False)
    before = accounts.list_accounts(admin)
    monkeypatch.setenv("SEED_DEMO_ACCOUNTS", "false")
    error = "Disable demo accounts" if unsafe == "business" else "Rotate default demo passwords"
    with (
        patch(API + "get_settings", return_value=configured()),
        patch(TRANSPORT) as remote,
        pytest.raises(ValueError, match=error),
        TestClient(create_app(research_from_env=True)),
    ):
        pytest.fail("unexpected startup")
    remote.assert_not_called()
    assert accounts.list_accounts(admin) == before


@pytest.mark.parametrize("injected,private_key", [(False, False), (True, False), (True, True)])
def test_public_keys_rejected(account_database, monkeypatch, injected, private_key):
    monkeypatch.setenv("SEED_DEMO_ACCOUNTS", "false")
    monkeypatch.setenv("ADMIN_INITIAL_PASSWORD", "admin-changed")
    monkeypatch.setenv("MAINTAINER_INITIAL_PASSWORD", "maintainer-changed")
    settings = configured(
        service_api_key=SecretStr("private-service-test") if private_key else None
    )
    with patch(API + "get_settings", return_value=settings), patch(TRANSPORT) as remote:
        app = (
            create_app(build_default_container(settings))
            if injected
            else create_app(research_from_env=True)
        )
        with TestClient(app) as client:
            c = client.app.state.container
            for resolver in (c.api_key_resolver, c.service_compliance_service.api_key_resolver):
                for demo_key in ("planner-key", "key-cs-agent"):
                    with pytest.raises(PermissionDenied):
                        resolver.resolve_role(demo_key)
            for key in (
                "planner-key",
                "buyer-key",
                "key-cs-agent",
                "key-admin",
                "procurement-manager-key",
            ):
                for method, path in (
                    ("GET", "supply-chain/overview"),
                    ("GET", "approvals/pending-purchases"),
                    ("POST", "approvals/unknown/decide"),
                    ("POST", "service/inquiry"),
                    ("POST", "product-research/chat"),
                ):
                    result = client.request(method, "/api/v1/" + path, headers={"X-API-Key": key})
                    assert result.status_code in (401, 403)
        remote.assert_not_called()


def test_dedicated_service_retains_private_key(account_database):
    settings = configured(
        service_api_key=SecretStr("private-service-test"), service_store_name="Store"
    )
    with (
        patch(TRANSPORT) as remote,
        TestClient(create_app(build_configured_service_container(settings))) as client,
    ):
        assert client.app.state.container.erp_client is None
        for key, status in (("private-service-test", 200), ("key-cs-agent", 403)):
            result = client.post(
                "/api/v1/service/privacy-check", headers={"X-API-Key": key}, json={"text": "你好"}
            )
            assert result.status_code == status
        remote.assert_not_called()


def test_runtime_demo_policy_after_startup(account_database, monkeypatch):
    monkeypatch.setenv("ADMIN_INITIAL_PASSWORD", "admin-changed")
    monkeypatch.setenv("MAINTAINER_INITIAL_PASSWORD", "maintainer-changed")
    external = runtime_accounts("workbench")
    _, admin = external.login("admin", "admin-changed")
    for account in external.list_accounts(admin):
        if account.account_type is AccountType.BUSINESS:
            external.set_account_active(admin, account.account_id, False)
    external.reset_password(admin, "ops_demo", "rotated-operator")
    monkeypatch.setenv("SEED_DEMO_ACCOUNTS", "false")
    with (
        patch(API + "get_settings", return_value=configured()),
        patch(TRANSPORT) as remote,
        TestClient(create_app(research_from_env=True)) as client,
    ):
        accounts = client.app.state.container.account_service
        token, actor = accounts.login("admin", "admin-changed")
        before = accounts.list_accounts(actor)
        audit = accounts.list_audit_entries(actor)
        with pytest.raises(AccountOperationError, match="Demo accounts cannot be enabled"):
            accounts.set_account_active(actor, "ops_demo", True, token=token)
        with pytest.raises(AccountOperationError, match="Default demo password"):
            accounts.change_password(actor, "admin-changed", "admin-demo", token=token)
        with pytest.raises(AccountOperationError, match="Default demo password"):
            accounts.reset_password(actor, "ops_demo", "ops_demo-demo", token=token)
        assert accounts.list_accounts(actor) == before
        assert accounts.list_audit_entries(actor) == audit
        external.set_account_active(admin, "ops_demo", True)
        bearer, _ = external.login("ops_demo", "rotated-operator")
        with pytest.raises(AuthenticationError):
            accounts.login("ops_demo", "rotated-operator")
        with pytest.raises(AuthenticationError):
            accounts.authenticate_token(bearer)
        response = client.get(
            "/api/v1/supply-chain/overview", headers={"Authorization": "Bearer " + bearer}
        )
        assert response.status_code == 401

        def admin_status(bearer):
            return client.get(
                "/api/v1/admin/accounts", headers={"Authorization": "Bearer " + bearer}
            ).status_code

        stub_token, _ = external.login("admin", "admin-changed")
        assert admin_status(stub_token) == 401
        assert admin_status(token) == 200
        with pytest.raises(AuthenticationError):
            external.authenticate_token(token)

        # Simulate an external credential update which does not revoke any sessions.
        with external._work.transaction() as tx:
            changed = replace(admin, password_hash=external._hasher.hash("admin-demo"))
            external._save(tx, admin, changed, "change_password")
        assert external.authenticate_token(stub_token).account_id == admin.account_id
        with pytest.raises(AuthenticationError, match="Default demo password"):
            accounts.authenticate_token(token)
        assert admin_status(token) == 401
        external.change_password(changed, "admin-demo", "admin-changed")
        external.change_password(admin, "admin-changed", "admin-demo")
        demo_token, _ = external.login("admin", "admin-demo")
        assert admin_status(demo_token) == 401
        with pytest.raises(AuthenticationError):
            accounts.login("admin", "admin-demo")
        remote.assert_not_called()


def test_cli_and_default_research_have_no_erp_fallback():
    settings = configured(
        research_data_mode="http",
        supplier_catalog_path=None,
        searchapi_api_key=None,
        serpapi_api_key=None,
    )
    providers = []

    def build(settings):
        container = build_default_container(settings)
        providers.append(container.product_research_service.supplier_data)
        return container

    with (
        patch(CLI + "get_settings", return_value=settings),
        patch(CLI + "build_default_container", side_effect=build),
        patch.object(HttpResearchDataProvider, "_rows", return_value=[]) as rows,
        patch(TRANSPORT) as remote,
    ):
        build(settings).product_research_service.supplier_data.fetch_suppliers("鼠标")
        assert rows.call_count == 2
        rows.reset_mock()
        result = CliRunner().invoke(cli, ["research", "鼠标供应商", "--use-env-llm"])
        assert result.exit_code == 0, result.output
        assert rows.call_count == 2
        assert len(providers) == 2
        assert all(provider._erp_supplier_fetcher is None for provider in providers)
        remote.assert_not_called()


@pytest.mark.parametrize(
    ("stage", "scenario", "budget_cents"),
    [
        (stage, scenario, None)
        for stage in ("draft", "order")
        for scenario in (
            "removed",
            "sufficient",
            "reduced",
            "increased",
            "budget",
            "expired",
            "future",
            "price",
        )
    ]
    + [("order", scenario, None) for scenario in ("simulation", "other_order", "stopped")]
    + [
        (stage, scenario, budget)
        for stage in ("draft", "order")
        for scenario, budget in (
            ("over_budget", 638399),
            ("over_budget", 638400),
            ("over_budget", 650000),
            ("over_budget", 657439),
            ("within_budget", 657440),
            ("within_budget", 1000000),
            ("cargo_over_budget", 660000),
        )
    ],
)
def test_standalone_resume_rechecks_http_catalog(
    account_database, monkeypatch, stage, scenario, budget_cents
):
    monkeypatch.delenv("JUN_COMMERCE_PROCUREMENT_DB", raising=False)
    monkeypatch.setenv("SEED_DEMO_ACCOUNTS", "false")
    monkeypatch.setenv("ADMIN_INITIAL_PASSWORD", "admin-changed")
    monkeypatch.setenv("MAINTAINER_INITIAL_PASSWORD", "maintainer-changed")
    accounts = runtime_accounts("workbench")
    _, admin = accounts.login("admin", "admin-changed")
    accounts.create_business_account(
        admin,
        "operator1",
        "采购员",
        "operator-test-pass",
        frozenset(
            {
                FeatureCode.SUPPLY_CHAIN_PLAN,
                FeatureCode.SUPPLY_CHAIN_BUY,
                FeatureCode.SUPPLY_CHAIN_VIEW,
                FeatureCode.APPROVAL_DECIDE,
            }
        ),
        frozenset({Role.APPROVER_MANAGER}),
    )
    credentials = {"username": "operator1", "password": "operator-test-pass"}
    runs = "/api/v1/supply-chain/runs"

    def approve_order(key):
        with TestClient(create_app()) as client:
            token = client.post("/api/v1/auth/login", json=credentials).json()["access_token"]
            client.headers.update({"Authorization": "Bearer " + token})
            draft = client.post(runs, json={"sku": "MSE-WL-BK", "idempotency_key": key}).json()
            path = f"{runs}/{draft['run_id']}/resume"
            for step in ("draft", "order"):
                line = draft if step == "draft" else client.post(path, json={}).json()
                decision = client.post(
                    f"/api/v1/approvals/{line['approval_id']}/decide", json={"decision": "approve"}
                )
                assert decision.json()["state"] == "approved"
                assert line["suggested_qty"] == 280
                if stage == "draft":
                    assert line["po_id"] is None
                    return path, line
            assert line["po_id"] and not line["erp_po_no"]
            return path, line

    path, line = approve_order("old")
    today = date.today()
    if scenario != "simulation":
        plans = plan_service(build_default_container())
        try:
            sample = plans.store.stock()
            item = sample.products[0]
            selected = next(
                q for q in item.offers if q.supplier_code == line["selected_supplier_id"]
            )
            remaining = [q for q in item.offers if q != selected]
            assert len(remaining) == 1
            if budget_cents is not None:
                assert item.sku == "MSE-WL-BK" and selected.supplier_code == "ERP-01B"
                assert item.cost_cents * line["suggested_qty"] == 638400
                assert selected.price_cents * line["suggested_qty"] == 657440
                item.budget_cents = budget_cents
                if scenario == "cargo_over_budget":
                    # Only the refreshed cargo value exceeds the budget (672000 cents).
                    item.cost_cents = 2400
            elif scenario == "sufficient":
                item.local_available = 10**8
            elif scenario == "reduced":
                item.local_available += 200
            elif scenario == "increased":
                item.fba_available -= 20
            elif scenario == "other_order":
                # A temporary sales spike leaves another 280 units after the first reservation.
                surge = item.model_copy(update={"daily_sales": item.daily_sales + 18})
                plans.store.import_stock(sample.model_copy(update={"products": [surge]}))
                _, other = approve_order("other")
                assert other["po_id"] != line["po_id"]
            elif scenario == "budget":
                item.budget_cents = 1
            elif scenario == "stopped":
                item.cost_cents = item.budget_cents
            elif scenario == "expired":
                selected.valid_to = today
            elif scenario == "future":
                selected.valid_from = today
            elif scenario == "price":
                selected.price_cents += 1
            if scenario != "removed":
                remaining.append(selected)
            plans.store.import_stock(
                sample.model_copy(
                    update={
                        "source": "ERP 接口",
                        "products": [item.model_copy(update={"offers": remaining})],
                    }
                )
            )
        finally:
            plans.store.close()
    with (
        patch(API + "get_settings", return_value=configured()),
        patch(TRANSPORT) as remote,
        TestClient(create_app(research_from_env=True)) as client,
    ):
        token = client.post("/api/v1/auth/login", json=credentials).json()["access_token"]
        client.headers.update({"Authorization": "Bearer " + token})
        catalog = client.get("/api/v1/procurement/catalog").json()
        assert len(catalog) == {"simulation": 0, "removed": 1}.get(scenario, 2)
        if scenario in ("reduced", "increased", "sufficient", "other_order"):
            plans = plan_service(build_default_container())
            try:
                orders = plans.open_purchases().get(item.sku, [])
                others = [order for order in orders if order.po_id != line["po_id"]]
                expected = {"reduced": 80, "increased": 300, "sufficient": 0, "other_order": 0}
                assert plans._additional_limit(item.sku, others) == expected[scenario]
            finally:
                plans.store.close()
        if scenario in ("expired", "future"):
            clock = Mock()
            clock.today.return_value = today + timedelta(days=1 if scenario == "expired" else -1)
            monkeypatch.setattr("jun_commerce.application.purchase_plans.date", clock)
        erp = client.app.state.container.erp_client
        service = client.app.state.container.supply_chain_service
        ledger = service.control_plane.ledger
        if scenario == "within_budget":
            if stage == "draft":
                response = client.post(path, json={})
                assert response.status_code == 200
                line = response.json()
                assert line["po_id"] and not line["erp_po_no"]
                decision = client.post(
                    f"/api/v1/approvals/{line['approval_id']}/decide", json={"decision": "approve"}
                )
                assert decision.json()["state"] == "approved"
            remote.assert_not_called()
            remote.side_effect = [
                (200, '{"data":{"access_token":"test-token","expires_in":3600}}'),
                (200, '{"items":[{"supplier_id":"ERP-01B"}]}'),
            ]
            for _ in range(2):
                response = client.post(path, json={})
                assert response.status_code == 200
                assert response.json()["po_id"] == line["po_id"]
                assert response.json()["erp_po_no"] == "LOCAL-PO-000001"
                sequence, orders = erp.snapshot_state()
                assert sequence == len(orders) == 1
                assert remote.call_count == 2
            return
        if budget_cents is not None:
            plans = plan_service(build_default_container())
            try:
                before = plans.store.standalone_executions()
                (saved,) = before
                assert saved.approval.state == "approved"
                assert saved.run.po_id == line["po_id"]
                reservations = plans.open_purchases()
            finally:
                plans.store.close()
            ledger_before = list(ledger.query())
        approvals = [row.approval_id for row in ledger.query() if row.approval_id]
        for _ in range(2):
            assert client.post(path, json={}).status_code == 409
            assert erp.snapshot_state() == (0, {})
            remote.assert_not_called()
            if budget_cents is not None:
                assert list(ledger.query()) == ledger_before
                plans = plan_service(build_default_container())
                try:
                    assert plans.store.standalone_executions() == before
                    assert plans.open_purchases() == reservations
                finally:
                    plans.store.close()
            if stage == "draft":
                assert [row.approval_id for row in ledger.query() if row.approval_id] == approvals
                checkpoint = service.get_checkpoint(line["run_id"])
                assert checkpoint is not None
                assert checkpoint.po_id is None
                assert checkpoint.approval_id == line["approval_id"]
                assert (
                    service.control_plane.get_approval(checkpoint.approval_id).state == "approved"
                )
                assert service.po_repo.get_by_idempotency_key(checkpoint.idempotency_key) is None
                plans = plan_service(build_default_container())
                try:
                    (saved,) = plans.store.standalone_executions()
                    assert saved.run.run_id == line["run_id"]
                    assert (
                        saved.draft is not None and saved.order is None and saved.run.po_id is None
                    )
                    assert saved.approval.approval_id == line["approval_id"]
                    assert saved.approval.state == "approved"
                    assert not plans.open_purchases()
                finally:
                    plans.store.close()


def test_return_number_privacy_before_lookup():
    client = Mock()
    client.list_sales_returns.return_value = {"items": [], "total": 0}
    evidence = ERPRefundEvidenceAdapter(client, store_name="Store")
    for number in ("13800138000", "test@example.invalid", "11010519491231002X"):
        assert evidence.lookup(order_no="O1", return_no=number, actor_role=Role.CS_AGENT) is None
    client.list_sales_returns.assert_not_called()
    for number in ("RET-2026-001", "RMA-1001", "RTN_9981"):
        evidence.lookup(order_no="O1", return_no=number, actor_role=Role.CS_AGENT)
        client.list_sales_returns.assert_called_once_with(q=number, offset=0, limit=100)
        client.reset_mock()
