"""Offline checks for account navigation and workbench transports."""

import json
from collections.abc import Callable, Iterator
from datetime import date
from decimal import Decimal
from unittest.mock import MagicMock, patch

import httpx
import pytest

from jun_commerce.interfaces.web import presentation as nav
from jun_commerce.interfaces.web import view_supply
from jun_commerce.interfaces.web.api_client import Row, WorkbenchApiClient
from jun_commerce.interfaces.web.app import build_navigation
from jun_commerce.interfaces.web.charts import (
    build_profit_sensitivity_chart,
    build_returns_four_metrics_chart,
    build_supply_audit_chart,
)


@pytest.fixture
def client() -> Iterator[WorkbenchApiClient]:
    with WorkbenchApiClient() as api:
        yield api


def login(client: WorkbenchApiClient, name: str) -> Row:
    response = client.login(name, name + "-demo")
    assert "access_token" not in response
    account = client.me()
    assert account == response["account"]
    return account


def denied(action: Callable[[], object], code: int = 403) -> None:
    with pytest.raises(httpx.HTTPStatusError) as caught:
        action()
    assert caught.value.response.status_code == code
    assert not caught.value.request.content
    assert "Authorization" not in caught.value.request.headers


def test_auth_lifecycle(client: WorkbenchApiClient) -> None:
    assert client.offline
    denied(client.profit_bridge, 401)
    denied(client.ads_funnel, 401)
    denied(lambda: client.login("ops_demo", "invalid"), 401)
    assert client.bearer_token is None
    assert login(client, "ops_demo")["username"] == "ops_demo"
    previous = client.bearer_token
    assert previous
    client.logout()
    assert client.bearer_token is None
    denied(client.me, 401)
    denied(client.supply_chain_replenish, 401)
    denied(client.profit_bridge, 401)
    client.set_token(previous)
    denied(client.me, 401)
    denied(client.supply_chain_replenish, 401)


def test_admin_grant_revoke_and_disable(client: WorkbenchApiClient) -> None:
    assert build_navigation(login(client, "admin")) == ["账号与功能权限管理"]
    denied(client.maintainer_overview)
    created = client.admin_create_account("test_staff", "Test Staff", "test_staff-demo", [])
    identifier = str(created["account_id"])
    assert not build_navigation(created)
    client.admin_assign_features(identifier, ["profit:reconcile"])
    assert client.admin_list_accounts()["audit_entries"]
    client.logout()
    assert build_navigation(login(client, "test_staff")) == ["利润与对账"]
    summary = client.profit_multi_sku(["P1", "P2"])
    assert summary["total_contribution_profit"] == "584.62"
    assert summary["deduction_scope"]
    assert client.profit_explain(["P1"])["summary"]
    denied(client.ads_funnel)
    denied(client.supply_chain_audit_dashboard)
    denied(lambda: client.service_draft("退货"))
    denied(lambda: client.research_pipeline_stream("desk"))
    denied(client.admin_list_accounts)
    client.logout()
    login(client, "admin")
    client.admin_assign_features(identifier, [])
    client.admin_set_account_status(identifier, False)
    denied(lambda: login(client, "test_staff"), 401)
    login(client, "admin")
    client.admin_set_account_status(identifier, True)
    client.logout()
    assert not build_navigation(login(client, "test_staff"))
    denied(lambda: client.profit_multi_sku(["P1"]))


def test_maintainer(client: WorkbenchApiClient) -> None:
    assert build_navigation(login(client, "maintainer")) == ["系统维护与策略治理"]
    assert client.maintainer_overview()["policy_versions"]
    assert client.health()["status"] == "ok"
    assert client.list_tools("ads_operations")["tools"]
    assert client.supply_chain_autonomy("assisted")["autonomy_level"] == "assisted"
    denied(client.admin_list_accounts)
    denied(client.profit_bridge)


def test_acc_014_017_approval(client: WorkbenchApiClient) -> None:
    assert build_navigation(login(client, "buyer_demo")) == ["供应链计划与审批审计"]
    run = client.supply_chain_run(idempotency_key="web-approval")
    assert run["status"] == "pending_approval"
    approval = str(run["approval_id"])
    run_id = str(run["run_id"])
    denied(lambda: client.approve_or_reject(approval, "approve"))
    denied(lambda: client.supply_chain_resume(run_id))
    client.logout()
    login(client, "ops_demo")
    assert client.approve_or_reject(approval, "approve")["approvals_received"] == ["采购经理"]
    assert client.supply_chain_resume(run_id)["run_id"] == run_id
    assert client.supply_chain_audit_dashboard()["total_count"]
    assert client.supply_chain_explain(run_id)
    denied(lambda: client.supply_chain_autonomy("assisted"))


@pytest.mark.parametrize(
    ("keyword", "window", "count"),
    [("ergonomic wireless mouse", "16m", 9), ("fidget spinner", "4m", 2)],
)
def test_acc_002_research(
    client: WorkbenchApiClient, keyword: str, window: str, count: int
) -> None:
    login(client, "ops_demo")
    seen: list[Row] = []
    events = client.research_pipeline_stream(keyword, timeframe=window, on_event=seen.append)
    assert events == seen
    assert [row["event"] for row in events] == ["stage"] * count + ["complete"]
    data = events[-1]["data"]
    assert isinstance(data, dict) and data["early_stop"] is (count == 2)


def test_finance_and_ads(client: WorkbenchApiClient) -> None:
    login(client, "ops_demo")
    scenarios = client.profit_sensitivity("P1")
    assert len(scenarios) == 3
    assert all(row["adjusted_profit"] == "250.00" and row["deduction_scope"] for row in scenarios)
    result = client.profit_dispute(
        transaction_id="T1",
        fee_type="仓储",
        region="US",
        transaction_date="2026-01-05",
        product_spec="20cm 1kg",
        expected_amount="10.00",
        actual_amount="12.00",
        currency="USD",
    )
    assert result["platform_overcharge_concluded"] is False
    drill = client.ads_drilldown(
        "campaign-A",
        "keywords",
        sku="SKU-A",
        currency="USD",
        attribution_window_days=7,
        store_id="store-A",
        observation_cutoff="2026-01-20",
    )
    assert drill["breakdown_rows"]
    assert client.ads_brand_split(["desk"])["same_acos_target_valid"] is False
    assert any(
        group["acos"] is None for group in client.ads_funnel("acc_042_zero_denominators")["groups"]
    )


def test_service_separation_and_missing_denominator(client: WorkbenchApiClient) -> None:
    login(client, "cs_demo")
    assert client.service_draft("充电器冒烟")["status"] == "handoff_required"
    denied(lambda: client.service_metrics([]))
    records: list[Row] = [
        dict(
            record_id="R1",
            sku="S1",
            style="basic",
            size="M",
            batch="B1",
            region="US",
            returned_qty=1,
            reason_tag="偏小",
        )
    ]
    report = client.service_returns_root_cause(records, "batch", {"B1": None}, "2026-01")
    rows = report["slices"]
    assert isinstance(rows, list) and rows[0]["return_rate"]["return_rate"] is None
    client.logout()
    login(client, "ops_demo")
    assert client.service_metrics([])["total_interactions"] == 0


def test_charts() -> None:
    assert not build_profit_sensitivity_chart(None).data
    assert not build_returns_four_metrics_chart(None).data
    assert not build_supply_audit_chart(None).data
    assert not build_profit_sensitivity_chart([]).data
    assert not build_returns_four_metrics_chart({}).data
    assert not build_supply_audit_chart({}).data
    profit = build_profit_sensitivity_chart(
        [
            {"factor": "cost", "baseline_profit": "300.00", "adjusted_profit": "250.00"},
            {"factor": "missing", "baseline_profit": None},
        ]
    )
    assert list(profit.data[1].y) == [Decimal("250"), None]
    rates = build_returns_four_metrics_chart(
        {
            "return_rate": {"return_rate": "0.05"},
            "refund_rate": None,
            "restock_rate": 0,
            "quality_rate": "NaN",
        }
    )
    assert list(rates.data[0].y) == [Decimal("0.05"), None, 0, None]
    assert [item.text for item in rates.layout.annotations].count("N/A") == 2
    audit = build_supply_audit_chart({"by_outcome": {"approval": 2, "deny": None}})
    assert list(audit.data[0].y) == [2, None]


def test_remote_headers_and_failed_logout(monkeypatch: pytest.MonkeyPatch) -> None:
    requests: list[httpx.Request] = []

    def respond(transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(403, json={"detail": "private-marker"})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    with WorkbenchApiClient("https://workbench.test") as remote:
        denied(remote.supply_chain_replenish)
        remote.set_token("synthetic")
        denied(remote.me)
        denied(lambda: remote.service_inquiry("查询", "unused"))
        denied(remote.logout)
        assert remote.bearer_token is None
    assert len(requests) == 4
    assert "Authorization" not in requests[0].headers
    assert all("X-API-Key" not in r.headers for r in requests)
    assert all(r.headers["Authorization"] == "Bearer synthetic" for r in requests[1:])


def test_safety_only_grants(client: WorkbenchApiClient) -> None:
    login(client, "admin")
    client.admin_create_account("quality", "Quality", "quality-demo", ["service:safety_compliance"])
    client.logout()
    assert build_navigation(login(client, "quality")) == ["管理分析"]
    assert client.service_metrics([])["fact_accuracy_rate"] is None
    denied(lambda: client.service_inquiry("退货"))
    denied(lambda: client.knowledge_search("退货"))
    denied(lambda: client.service_draft("退货"))


@pytest.mark.parametrize(
    "base",
    [
        "https://workbench.test",
        "https://workbench.test:1",
        "https://workbench.test:65535",
        "https://workbench.test:8443",
        "https://workbench.test:443",
        "http://localhost",
        "http://127.0.0.1:1",
        "http://127.0.0.1:80",
        "http://[::1]:65535",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://[::1]:8000",
        "http://LOCALHOST.:8000",
    ],
)
def test_credential_transport(base: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid")
    calls: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if request.url.path.endswith("/login"):
            return httpx.Response(200, json={"access_token": "session-marker", "account": {}})
        if request.url.path.endswith("/stream"):
            return httpx.Response(200, text='event: stage\ndata: {"index":1}\n\n')
        if request.url.path.endswith("/search"):
            return httpx.Response(
                200, json={"hits": [], "filtered_out_rule_ids": [], "rule_conflicts": []}
            )
        return httpx.Response(200, json={})

    with WorkbenchApiClient(base, transport=httpx.MockTransport(respond)) as api:
        assert api._client.trust_env == base.startswith("https://")
        assert not api._client.follow_redirects
        api.knowledge_search("query", api_key="synthetic-key")
        api.login("user", "login-marker")
        api.me()
        api.admin_create_account("new-user", "User", "create-marker", [])
        assert api.research_pipeline_stream("keyboard") == [
            {"event": "stage", "data": {"index": 1}}
        ]
        api.logout()
        assert api.bearer_token is None
    assert len(calls) == 6
    assert all(request.url.host == httpx.URL(base).host for request in calls)
    assert all(request.url.port == httpx.URL(base).port for request in calls)
    assert calls[0].headers["X-API-Key"] == "synthetic-key"
    assert b"login-marker" in calls[1].content and b"create-marker" in calls[3].content
    assert calls[2].method == "GET"
    for request in calls[2:]:
        assert request.headers["Authorization"] == "Bearer session-marker"
        assert "X-API-Key" not in request.headers


@pytest.mark.parametrize(
    "base",
    [
        "http://10.0.0.5:8000",
        "http://workbench.test",
        "http://localhost.evil.test",
        "http://127.0.0.1.evil.test",
        "http://my-localhost:8000",
        "ftp://workbench.test",
        "https://user:pass@workbench.test",
        "https://workbench.test?x=1",
        "https://workbench.test#frag",
        "https://",
    ],
)
def test_invalid_backend_never_constructs_transport(base: str) -> None:
    _assert_backend_rejected(base)


@pytest.mark.parametrize(
    "base",
    [
        "",
        "https://@workbench.test",
        "https://workbench.test:80:80",
        "https://workbench.test:80\t00",
        "https://workbench.test/\x00",
        "http://[::1",
        "http://[::1]8000",
    ],
)
def test_invalid_authority_or_control_character(base: str) -> None:
    assert _assert_backend_rejected(base) == "无效服务地址"


@pytest.mark.parametrize(
    "origin", ["https://workbench.test", "http://localhost", "http://127.0.0.1", "http://[::1]"]
)
@pytest.mark.parametrize(
    "port",
    ["8_080", "+8443", "08080", "", " 8080", "８０８０", "0", "-1", "65536", "70000", "abc", "bad"],
)
def test_invalid_backend_port(origin: str, port: str) -> None:
    assert _assert_backend_rejected(f"{origin}:{port}") == "无效服务地址"


def _assert_backend_rejected(base: str) -> str:
    from unittest.mock import Mock, patch

    calls = Mock()
    api = WorkbenchApiClient.__new__(WorkbenchApiClient)
    with patch.object(httpx, "Client") as constructor, pytest.raises(ValueError) as error:
        api.__init__(base, "token-marker", transport=httpx.MockTransport(calls))
    assert getattr(api, "bearer_token", None) is None
    constructor.assert_not_called()
    calls.assert_not_called()
    assert not base or base not in str(error.value)
    assert "token-marker" not in str(error.value)
    return str(error.value)


@pytest.mark.parametrize("status", [302, 307])
@pytest.mark.parametrize("stream", [False, True])
def test_redirect_never_receives_credentials(status: int, stream: bool) -> None:
    calls: list[httpx.Request] = []

    def redirect(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(status, headers={"Location": "http://other.test/target"})

    with WorkbenchApiClient(
        "https://workbench.test", "token-marker", transport=httpx.MockTransport(redirect)
    ) as api:
        with pytest.raises(httpx.HTTPStatusError) as error:
            if stream:
                api.research_pipeline_stream("keyboard")
            else:
                api.admin_create_account("user", "User", "create-marker", [])
        assert error.value.response.status_code == status
    assert [request.url.host for request in calls] == ["workbench.test"]


@pytest.mark.parametrize("expired", [False, True])
def test_login_switch_replaces_previous_form_and_clears_credentials(
    expired: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from streamlit.testing.v1 import AppTest

    from jun_commerce.interfaces.web import app

    monkeypatch.delenv("JUN_COMMERCE_WEB_API_URL", raising=False)
    monkeypatch.setenv("JUN_COMMERCE_WEB_MODE", "offline")
    page = AppTest.from_file(app.__file__)
    page.session_state["expired"] = expired
    page.run()
    assert len(page.warning) == int(expired)

    # Without a new-session event, the browser keeps slots that are not overwritten.
    main: dict[int, str] = {}

    def check_page() -> None:
        assert not page.exception
        main.update((i, node.type) for i, node in page.main.children.items())
        assert list(main.values()).count("form") == 1
        assert "caption" not in main.values() and "text_input" not in main.values()
        assert not page.radio and not page.sidebar.text_input
        assert len(page.text_input) == 2
        assert [(w.label, w.value) for w in page.form[0].text_input] == [
            ("用户名", ""),
            ("密码", ""),
        ]
        assert [b.label for b in page.form_submit_button] == ["登录"]
        page.form[0].text_input[0].input("user-marker")
        page.form[0].text_input[1].input("password-marker")

    check_page()
    monkeypatch.delenv("JUN_COMMERCE_WEB_MODE")
    page.run()
    check_page()
    monkeypatch.setenv("JUN_COMMERCE_WEB_API_URL", "https://workbench.test")
    page.run()
    check_page()
    monkeypatch.setenv("JUN_COMMERCE_WEB_API_URL", "http://127.0.0.1:0")
    page.run()
    check_page()
    page.form_submit_button[0].click().run()
    assert len(page.error) == 1 and "登录服务配置异常" in page.error[0].value
    form = {i: node.type for i, node in page.form[0].children.items()}
    monkeypatch.delenv("JUN_COMMERCE_WEB_API_URL")
    page.run()
    check_page()
    form.update((i, node.type) for i, node in page.form[0].children.items())
    assert "error" not in form.values()


@pytest.mark.parametrize(
    "endpoint",
    ["http://user:pass@workbench.test", "http://workbench.test", "https://workbench.test"],
)
def test_login_failure_discards_backend_and_credentials(
    endpoint: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import MagicMock, patch

    from jun_commerce.interfaces.web import app

    ui = MagicMock()
    ui.session_state = {}
    monkeypatch.delenv("JUN_COMMERCE_WEB_MODE", raising=False)
    monkeypatch.setenv("JUN_COMMERCE_WEB_API_URL", endpoint)
    ui.text_input.side_effect = ["user-marker", "password-marker"]
    ui.form_submit_button.return_value = True
    with patch.object(app, "st", ui), patch.object(app, "_session_client") as factory:
        client = factory.return_value
        client.login.side_effect = ValueError("user-marker password-marker token-marker")
        app._login(app._deployment_endpoint())
        if endpoint.startswith("https"):
            factory.assert_called_once_with(endpoint)
            client.clear_token.assert_called_once_with()
        else:
            factory.assert_not_called()
    assert ui.session_state == {}
    ui.rerun.assert_not_called()
    ui.error.assert_called_once()
    message = ui.error.call_args.args[0]
    assert message and endpoint not in message and "marker" not in message and "pass" not in message


def test_procurement_v2_transport():
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(200, json={"executed_orders": 0})

    transport = httpx.MockTransport(respond)
    with (
        pytest.raises(ValueError),
        WorkbenchApiClient("http://remote.test", "marker", transport=transport) as api,
    ):
        api.procurement_v2_plan("采购")
    assert not calls
    with WorkbenchApiClient("https://remote.test", "marker", transport=transport) as api:
        result = api.procurement_v2_plan(
            "采购",
            scenario_id="budget_insufficient",
            as_of=date(2026, 1, 1),
            sku_keys=["HIGH"],
            budget_currency="CNY",
            profit_metric="unit_contribution_margin",
            api_key="unused",
        )
    assert result == {"executed_orders": 0} and len(calls) == 1
    request = calls[0]
    assert (
        request.method == "POST"
        and str(request.url) == "https://remote.test/api/v1/procurement/v2/plan"
    )
    assert (
        request.headers["Authorization"] == "Bearer marker" and "X-API-Key" not in request.headers
    )
    assert json.loads(request.content) == {
        "query": "采购",
        "scenario_id": "budget_insufficient",
        "as_of": "2026-01-01",
        "sku_keys": ["HIGH"],
        "budget_currency": "CNY",
        "profit_metric": "unit_contribution_margin",
    }


@pytest.mark.parametrize("grant", ["supply_chain:plan", "supply_chain:buy", "supply_chain:view"])
def test_procurement_v2_page(grant):
    from jun_commerce.interfaces.web.presentation import SUPPLY, sections

    grants = {grant}
    visible = grant == "supply_chain:plan"
    assert "智能采购规划" not in sections(SUPPLY, grants)
    assert ("补货计划" in sections(SUPPLY, grants)) == (visible or grant == "supply_chain:view")
    with (
        patch.object(view_supply, "active_section", return_value="补货计划"),
        patch.object(view_supply, "_procurement_v2") as planning,
        patch.object(view_supply, "_plan") as stock,
    ):
        view_supply.supply(MagicMock(), grants)
        assert planning.called == visible
        assert stock.called == (grant == "supply_chain:view")


def test_consolidated_navigation_and_search():
    assert nav.sections(nav.ADMIN, set()) == ["账号管理", "权限变更审计"]
    assert nav.sections(nav.MAINTAINER, set()) == ["运行与工具", "动作账本", "策略与版本复算"]
    for module, query, destination in [
        (nav.ADMIN, "审批角色", "账号管理"),
        (nav.ADMIN, "新建业务账号", "账号管理"),
        (nav.MAINTAINER, "工具清单", "运行与工具"),
        (nav.MAINTAINER, "回滚", "策略与版本复算"),
    ]:
        assert list(nav.search_results([module], set(), query)) == [(module, destination)]
    grants = {"service:support", "service:safety_compliance"}
    assert nav.sections(nav.SERVICE, grants) == ["智能客服", "客诉处理", "退货处理", "退货根因分析"]
    assert not nav.sections(nav.SERVICE, {"service:safety_compliance"})
    assert not list(nav.search_results([nav.SERVICE], grants, "合规预审"))


def test_search_routes_children_without_exposing_write_tabs():
    research = {"research:use"}
    assert nav.sections(nav.RESEARCH, research) == [
        "选品问答",
        "单项调研",
        "完整调研",
        "调研记录与报告",
    ]
    with patch.object(nav, "st") as ui:
        ui.session_state = {}
        for name in (
            "市场概览",
            "趋势分析",
            "类目穿透",
            "竞品分析",
            "评论分析",
            "关键词研究",
            "单品利润测算",
            "供应商寻源",
            "综合评分",
        ):
            nav.go(*next(nav.search_results([nav.RESEARCH], research, name)))
            assert ui.session_state["jc_target"] == "单项调研"
            assert ui.session_state["rs_tool"] == name
        read = {"supply_chain:view"}
        assert nav.sections(nav.SUPPLY, read) == ["补货计划", "采购作业", "采购分析"]
        assert nav.sections(nav.SUPPLY, {"approval:decide"}) == ["采购审批"]
        for name, tab in [
            ("采购计划", "计划编制"),
            ("采购执行", "待执行与撤回"),
            ("采购状态", "在途与到货"),
            ("补货草稿", "补货草稿"),
        ]:
            if name in ("采购执行", "补货草稿"):
                assert not list(nav.search_results([nav.SUPPLY], read, name))
            nav.go(*next(nav.search_results([nav.SUPPLY], {"supply_chain:buy"}, name)))
            assert ui.session_state["jc_target"] == "采购作业"
            assert ui.session_state["supply_ops_tab"] == tab
        assert nav.task_destination("智能采购规划") == "补货计划"


def test_retry_after_preserved_without_sending_secrets_to_errors():
    def transport(request):
        return httpx.Response(
            429,
            headers={"Retry-After": "42", "X-Private": "private-marker"},
            json={"detail": "private-marker"},
        )

    with WorkbenchApiClient(
        "https://demo.invalid", transport=httpx.MockTransport(transport)
    ) as api:
        with pytest.raises(httpx.HTTPStatusError) as exc:
            api.login("demo", "private-marker")
        assert exc.value.response.headers["Retry-After"] == "42"
        assert not exc.value.request.content and not exc.value.response.content
        assert "X-Private" not in exc.value.response.headers and api.bearer_token is None
