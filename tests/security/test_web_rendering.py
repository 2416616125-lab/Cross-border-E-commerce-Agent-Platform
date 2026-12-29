"""Login surfaces, isolated workbench sessions and safe error projections."""

from unittest.mock import MagicMock, patch

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from jun_commerce.interfaces.api import schemas as s
from jun_commerce.interfaces.web import app, operations, presentation, results, view_research
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient


@pytest.mark.parametrize("configured", [None, "https://service.test", "http://bad.test"])
def test_login_endpoint_is_deployment_only(monkeypatch, configured) -> None:
    # AppTest reuses its synthetic session identifier across runs.
    app.st.cache_resource.clear()
    monkeypatch.delenv("JUN_COMMERCE_WEB_MODE", raising=False)
    if configured is None:
        monkeypatch.delenv("JUN_COMMERCE_WEB_API_URL", raising=False)
    else:
        monkeypatch.setenv("JUN_COMMERCE_WEB_API_URL", configured)
    page = AppTest.from_file(app.__file__, default_timeout=10)
    page.query_params["backend"] = "https://unexpected.test"
    page.query_params["JUN_COMMERCE_WEB_MODE"] = "offline"
    with patch.object(
        WorkbenchApiClient, "__init__", side_effect=RuntimeError("private-marker")
    ) as init:
        page.run()
        assert len(page.form) == 1 and not page.radio and not page.selectbox
        assert [x.label for x in page.text_input] == ["用户名", "密码"]
        assert page.text_input[1].proto.type == 1
        assert [x.label for x in page.button] == ["登录"]
        assert not page.sidebar.children
        init.assert_not_called()
        page.text_input[0].input("staff-marker")
        page.text_input[1].input("pass-marker")
        page.form_submit_button[0].click().run()
        if configured == "http://bad.test":
            init.assert_not_called()
        else:
            init.assert_called_once_with(configured or "http://127.0.0.1:8000")
    assert len(page.error) == 1 and not page.exception
    assert "backend" not in page.session_state
    public = " ".join(
        str(node.value)
        for node in [*page.markdown, *page.caption, *page.error, *page.info, *page.title]
    ) + " ".join(el.proto.body for el in page.get("html"))
    for hidden in (
        "FastAPI",
        "离线",
        "演示",
        "选择连接",
        "admin",
        "maintainer",
        "ops_demo",
        "buyer_demo",
        "cs_demo",
        "finance_demo",
        ".test",
        "-marker",
        "127.0.0.1",
    ):
        assert hidden not in public


def test_profile_escapes_untrusted_markup_and_result_filters_private_keys() -> None:
    with patch.object(presentation, "st") as ui:
        ui.sidebar.radio.return_value = "选品调研"
        presentation.navigation(["选品调研"], username="<img src=x>&", role="业务账号")
        profile = ui.sidebar.html.call_args.args[0]
        assert "<img" not in profile and "&lt;img src=x&gt;&amp;" in profile
    with patch.object(results, "st") as ui:
        results.show_result(
            "结果",
            {
                "status": "approved",
                "access_token": "secret-marker",
                "settings": {"password": "secret-marker"},
                "claims": [{"source": "规则", "token": "secret-marker"}],
            },
        )
        assert "secret-marker" not in str(ui.mock_calls)
        assert "已批准" in str(ui.dataframe.call_args_list)
        ui.json.assert_not_called()


def test_invalid_input_is_not_echoed_or_dispatched() -> None:
    send = MagicMock()
    with patch.object(operations, "st") as ui:
        ui.text_input.return_value = "private-marker"
        ui.form_submit_button.return_value = True
        operations.operation("分析", s.SensitivityRequest, send)
        send.assert_not_called()
        ui.error.assert_called_once()
        assert "private-marker" not in str(ui.error.call_args)


def test_acc_023_examples_fill_only_never_auto_dispatch(monkeypatch) -> None:
    monkeypatch.delenv("JUN_COMMERCE_WEB_API_URL", raising=False)
    monkeypatch.setenv("JUN_COMMERCE_WEB_MODE", "offline")
    page = AppTest.from_file(app.__file__, default_timeout=10).run()
    page.text_input[0].input("ops_demo")
    page.text_input[1].input("ops_demo-demo")
    with patch.object(view_research._ResearchSession, "start") as start:
        page.form_submit_button[0].click().run()
        page.sidebar.radio[0].set_value("选品调研").run()
        page.sidebar.radio[1].set_value("选品问答").run()
        labels = (
            "选品问答",
            "市场概览",
            "趋势分析",
            "类目穿透",
            "竞品分析",
            "评论分析",
            "关键词研究",
            "单品利润测算",
            "供应商寻源",
            "综合评分",
            "完整调研示例",
        )
        prompts = set()
        for label in labels:
            next(b for b in page.button if b.label == label).click().run()
            assert page.chat_input[0].value and not page.exception and not page.error
            prompts.add(page.chat_input[0].value)
            assert not page.get("chat_message")
        assert len(prompts) == len(labels)
        page.chat_input[0].set_value("buyer@example.invalid").run()
        assert "问题未发送" in page.warning[0].value
        assert not page.chat_message and not page.session_state["research_session"].history
        start.assert_not_called()


def test_acc_017_expiry_returns_to_one_clean_form(monkeypatch) -> None:
    app.st.cache_resource.clear()
    monkeypatch.delenv("JUN_COMMERCE_WEB_MODE", raising=False)
    monkeypatch.setenv("JUN_COMMERCE_WEB_API_URL", "https://workspace.test")
    requests: list[httpx.Request] = []
    account = {"username": "staff", "account_type": "business", "granted_features": []}

    def serve(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/login"):
            return httpx.Response(200, json={"access_token": "session-marker", "account": account})
        if len(requests) == 2:
            return httpx.Response(200, json=account)
        return httpx.Response(401, json={"detail": "private-marker"})

    original = WorkbenchApiClient.__init__

    def connect(client, endpoint):
        original(client, endpoint, transport=httpx.MockTransport(serve))

    monkeypatch.setattr(WorkbenchApiClient, "__init__", connect)
    page = AppTest.from_file(app.__file__, default_timeout=10)
    page.query_params["backend"] = "https://unexpected.test"
    page.run()
    page.text_input[0].input("staff")
    page.text_input[1].input("pass-marker")
    page.form_submit_button[0].click().run()
    assert len(requests) == 2 and not page.error
    assert not page.sidebar.radio and "尚未分配功能" in page.info[0].value
    page.run()
    assert [r.url.path for r in requests] == [
        "/api/v1/auth/login",
        "/api/v1/auth/me",
        "/api/v1/auth/me",
    ]
    assert all(r.url.host == "workspace.test" for r in requests)
    assert "authorization" not in requests[0].headers
    assert b"pass-marker" in requests[0].content
    for r in requests[1:]:
        assert r.headers["authorization"] == "Bearer session-marker"
        assert b"pass-marker" not in r.content
    assert not page.error and not page.exception and not page.sidebar.button
    assert "会话已过期" in page.warning[0].value and "marker" not in page.warning[0].value
    assert len(page.form) == 1 and [el.value for el in page.text_input] == ["", ""]
    assert "backend" not in page.session_state


@pytest.mark.parametrize("mode", ["offline", "typo", ""])
def test_conflicting_or_unknown_web_mode_does_not_create_client(monkeypatch, mode) -> None:
    monkeypatch.setenv("JUN_COMMERCE_WEB_API_URL", "https://workspace.test")
    monkeypatch.setenv("JUN_COMMERCE_WEB_MODE", mode)
    with patch.object(WorkbenchApiClient, "__init__") as init:
        page = AppTest.from_file(app.__file__).run()
        assert not page.exception and not page.form
        assert "配置异常" in page.error[0].value
        init.assert_not_called()


def test_deployment_switch_discards_sample_session_before_online_login(monkeypatch) -> None:
    app.st.cache_resource.clear()
    monkeypatch.delenv("JUN_COMMERCE_WEB_API_URL", raising=False)
    monkeypatch.setenv("JUN_COMMERCE_WEB_MODE", "offline")
    page = AppTest.from_file(app.__file__, default_timeout=10).run()
    page.text_input[0].input("ops_demo")
    page.text_input[1].input("ops_demo-demo")
    page.form_submit_button[0].click().run()
    page.sidebar.radio[0].set_value("选品调研").run()
    page.sidebar.radio[1].set_value("选品问答").run()
    assert "离线样本" in page.info[0].value
    assert "research_session" in page.session_state
    monkeypatch.delenv("JUN_COMMERCE_WEB_MODE")
    with (
        patch.object(WorkbenchApiClient, "login") as login,
        patch.object(WorkbenchApiClient, "_request") as request,
    ):
        page.run()
        login.assert_not_called()
        request.assert_not_called()
    assert not page.exception and not page.error
    assert "backend" not in page.session_state and "research_session" not in page.session_state
    assert len(page.form) == 1 and [w.value for w in page.text_input] == ["", ""]
    assert not page.sidebar.radio and not page.chat_input


def test_unreachable_online_login_never_falls_back_to_samples(monkeypatch) -> None:
    app.st.cache_resource.clear()
    monkeypatch.delenv("JUN_COMMERCE_WEB_API_URL", raising=False)
    monkeypatch.delenv("JUN_COMMERCE_WEB_MODE", raising=False)
    page = AppTest.from_file(app.__file__).run()
    page.text_input[0].input("ops_demo")
    page.text_input[1].input("ops_demo-demo")
    with patch.object(
        httpx.Client, "post", side_effect=httpx.ConnectError("private-marker")
    ) as post:
        page.form_submit_button[0].click().run()
        post.assert_called_once()
    assert not page.exception and "backend" not in page.session_state
    assert "暂时无法连接" in page.error[0].value and "marker" not in page.error[0].value
    assert len(page.form) == 1 and not page.sidebar.radio
