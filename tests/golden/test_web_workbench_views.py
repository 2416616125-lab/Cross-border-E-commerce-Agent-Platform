"""Browser-independent workbench flows against the local golden service."""

from xml.etree import ElementTree

import pytest
from streamlit.testing.v1 import AppTest

from jun_commerce.interfaces.web import app


def _open(monkeypatch: pytest.MonkeyPatch, user: str) -> AppTest:
    monkeypatch.delenv("JUN_COMMERCE_WEB_API_URL", raising=False)
    monkeypatch.setenv("JUN_COMMERCE_WEB_MODE", "offline")
    page = AppTest.from_file(app.__file__, default_timeout=12).run()
    page.text_input[0].input(user)
    page.text_input[1].input(user + "-demo")
    page.form_submit_button[0].click().run()
    assert not page.exception and not page.error and not page.json
    return page


def _select(page: AppTest, name: str) -> None:
    page.sidebar.radio[0].set_value(name).run()
    assert not page.exception and not page.error and not page.json


def _numbers(page: AppTest, label: str) -> dict[str, str]:
    strip = next(
        h.proto.body
        for h in page.get("html")
        if 'class="jc-numbers"' in h.proto.body and f"<span>{label}</span>" in h.proto.body
    )
    return {
        cell.findtext("span"): cell.findtext("strong") for cell in ElementTree.fromstring(strip)
    }


def test_acc_011_027_028_034_035_039_042_business_views(monkeypatch) -> None:
    page = _open(monkeypatch, "ops_demo")
    assert len(page.sidebar.radio[0].options) == 5
    _select(page, "供应链计划与审批审计")
    assert page.sidebar.radio[1].value == "补货计划"
    page.form_submit_button[0].click().run()
    assert _numbers(page, "建议补货量") == {
        "净缺口": "230",
        "建议补货量": "240",
        "需要审批": "是",
    }
    _select(page, "利润与对账")
    page.selectbox(key="profit_store").select("US").run()
    page.text_input(key="profit_orders").input("P1").run()
    assert _numbers(page, "成本与扣费") == {
        "净销售": "850.00",
        "成本与扣费": "550.00",
        "贡献利润": "300.00",
        "贡献率": "35.29%",
    }
    assert len(page.get("plotly_chart")) == 1
    scope = page.dataframe[0].value
    assert "广告费用" in scope["费用项目"].tolist()
    assert scope["状态"].tolist() == ["已计入"] * 6
    page.text_input(key="profit_orders").input("P1,P2").run()
    assert not page.error and not page.exception
    assert any(list(frame.value.columns) == list(scope.columns) for frame in page.dataframe)
    _select(page, "广告与经营")
    page.selectbox(key="ad_store").select("acc_035_grouping_and_blocking").run()
    assert any("no-window、no-currency" in t.value and "币种缺失" in t.value for t in page.text)
    page.selectbox(key="ad_store").select("acc_034_weighted_vs_row_avg").run()
    assert any("14.71%" in t.proto.body for t in page.get("html"))
    page.selectbox(key="ad_store").select("acc_042_zero_denominators").run()
    assert any(
        '广告费率 ACOS</span><strong class="jc-blue">—' in t.proto.body for t in page.get("html")
    )
    _select(page, "客服、退货与合规")
    page.chat_input[0].set_value("充电器冒烟").run()
    assert not page.exception and not page.json
    assert "立即升级至产品安全负责人" in page.error[0].value
    assert "safety_escalation" not in str([w.value for w in page.warning])
    page.sidebar.button[0].click().run()
    assert not page.exception and len(page.form) == 1
    assert [w.value for w in page.text_input] == ["", ""]
    assert not page.sidebar.radio and not page.dataframe


@pytest.mark.parametrize(
    ("user", "present", "absent"),
    [
        ("buyer_demo", "前往采购计划", "恢复运行"),
        ("cs_demo", "智能客服", "合规预审"),
        ("admin", "新建业务账号", "供应链策略治理"),
        ("maintainer", "运行与工具", "新建业务账号"),
    ],
)
def test_acc_017_navigation_and_actions(monkeypatch, user, present, absent) -> None:
    page = _open(monkeypatch, user)
    if user == "buyer_demo":
        page.sidebar.radio[1].set_value("采购作业").run()
        page.segmented_control(key="supply_ops_selection").set_value("待执行与撤回").run()
    controls = {el.label for el in page.button} | {page.sidebar.radio[1].value}
    assert present in controls and absent not in controls
    assert len(page.sidebar.radio[0].options) == 1
    if user == "buyer_demo":
        assert not controls.intersection({"批准", "驳回", "启动运行"})
    if user == "maintainer":
        assert list(page.dataframe[0].value.columns) == ["功能", "适用场景", "使用限制"]
    if user == "admin":
        assert page.sidebar.radio[1].value == "账号管理"
        next(b for b in page.button if b.label == "账号启停").click().run()
        assert not page.exception and not page.error
        assert next(b for b in page.button if b.label in ("启用业务账号", "停用业务账号")).disabled


@pytest.mark.parametrize("section", ["选品问答", "单项调研", "完整调研"])
def test_acc_010_023_default_workbench_uses_online_api(monkeypatch, section) -> None:
    import json

    import httpx

    from jun_commerce.interfaces.web.api_client import WorkbenchApiClient

    app.st.cache_resource.clear()
    monkeypatch.delenv("JUN_COMMERCE_WEB_API_URL", raising=False)
    monkeypatch.delenv("JUN_COMMERCE_WEB_MODE", raising=False)
    requests: list[httpx.Request] = []
    account = {
        "account_type": "business",
        "username": "staff",
        "account_id": "test-staff",
        "granted_features": ["research:use"],
    }
    settings = {
        "research_data_mode": "http",
        "research_max_paid_requests": 2,
        "research_controls": True,
        "paid_search_available": True,
        "llm_enabled": True,
        "llm_provider": "deepseek",
    }

    def serve(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        path = request.url.path
        if path == "/api/v1/auth/login":
            return httpx.Response(200, json={"access_token": "staff-session", "account": account})
        if path == "/api/v1/auth/me":
            return httpx.Response(200, json=account)
        if path == "/health":
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "settings": settings,
                    "tools_count": 1,
                    "modules": ["product_research"],
                    "golden_ready": True,
                },
            )
        if path == "/api/v1/product-research/chat":
            return httpx.Response(
                200,
                json={
                    "mode": "qna",
                    "intent": "qna",
                    "answer": "在线问答结果",
                    "early_stop_reason": None,
                    "pipeline_stages": [],
                    "report_markdown": "",
                },
            )
        if path == "/api/v1/product-research/pipeline/stream":
            return httpx.Response(
                200, text='event: complete\ndata: {"report_markdown":"在线调研报告"}\n\n'
            )
        raise AssertionError(path)

    original = WorkbenchApiClient.__init__

    def connect(client, endpoint):
        assert endpoint == "http://127.0.0.1:8000"
        original(client, endpoint, transport=httpx.MockTransport(serve))

    monkeypatch.setattr(WorkbenchApiClient, "__init__", connect)
    page = AppTest.from_file(app.__file__, default_timeout=10).run()
    page.text_input[0].input("staff")
    page.text_input[1].input("staff-password")
    page.form_submit_button[0].click().run()
    assert [r.url.path for r in requests] == ["/api/v1/auth/login", "/api/v1/auth/me", "/health"]
    assert not page.error and not page.info and not page.exception
    assert page.sidebar.radio[1].value == "选品问答"
    assert not page.toggle and not page.selectbox
    question_header = next(h.proto.body for h in page.get("html") if "咨询选品问题" in h.proto.body)
    assert "付费" not in question_header and "DeepSeek" not in question_header
    next(b for b in page.button if b.label == "市场概览").click().run()
    assert not any("product-research" in r.url.path for r in requests)
    stream = section == "完整调研"
    page.sidebar.radio[1].set_value(section).run()
    assert not page.toggle and not any("付费" in box.label for box in page.selectbox)
    if section != "选品问答":
        assert any("最多 2 次" in h.proto.body for h in page.get("html"))
    if stream:
        assert not any(
            "近期调研" in h.proto.body or "调研范围" in h.proto.body for h in page.get("html")
        )
        page.text_input(key="rs_keyword").input("登山包")
        page.form_submit_button[0].click().run()
    elif section == "单项调研":
        page.text_input(key="single_kw_market_overview").input("登山包")
        page.form_submit_button[0].click().run()
    else:
        page.chat_input[0].set_value("登山包").run()
    assert page.session_state["research_session"].task.done.wait(3)
    page.run()
    calls = [r for r in requests if "product-research" in r.url.path]
    assert len(calls) == 1
    assert calls[0].url.path == "/api/v1/product-research/" + (
        "pipeline/stream" if stream else "chat"
    )
    body = json.loads(calls[0].content)
    assert body["keyword" if stream else "query"] == "登山包"
    assert body["paid_request_limit"] == 2
    assert body["use_llm"] is (section != "单项调研")
    if section == "单项调研":
        assert body["tool"]["stage"] == "market_overview"
    assert calls[0].headers["authorization"] == "Bearer staff-session"
    assert all(str(r.url).startswith("http://127.0.0.1:8000/") for r in requests)
    assert all(b"staff-password" not in r.content for r in requests[1:])
    assert not page.error and not page.exception
    if section != "选品问答":
        assert page.sidebar.radio[1].value == "调研记录与报告"
    assert page.markdown[0].value == ("在线调研报告" if stream else "在线问答结果")
    if section == "选品问答":
        page.chat_input[0].set_value("防水袋").run()
        assert page.session_state["research_session"].task.done.wait(3)
        page.run()
        bodies = [json.loads(r.content) for r in requests if r.url.path.endswith("/chat")]
        assert bodies == [body, {**body, "query": "防水袋"}]
        assert not page.session_state["research_session"].history
        assert not page.error and not page.exception
    app.st.cache_resource.clear()


# Visible controls are part of each task's contract. Inactive Streamlit tabs used
# to instantiate other forms and run read requests behind the selected heading.
_TASK_CONTROLS = {
    "选品调研": {
        "选品问答": "市场概览",
        "单项调研": "开始市场概览",
        "完整调研": "开始调研",
        "调研记录与报告": "去完整调研",
    },
    "供应链计划与审批审计": {
        "补货计划": "计算补货计划",
        "采购作业": "提交采购计划",
        "采购审批": "搜索待办",
        "采购分析": "决策解释",
    },
    "利润与对账": {"利润核算": "核算状态", "结算对账": "结算账期"},
    "广告与经营": {"投放分析": "广告活动", "优化跟进": "任务范围"},
    "客服、退货与合规": {
        "智能客服": "新对话",
        "客诉处理": "新增客诉",
        "退货处理": "新增退货",
        "退货根因分析": "查看退货处理记录",
    },
    "账号与功能权限管理": {
        "账号管理": ("账号搜索", "新建业务账号", "调整功能权限", "账号启停"),
        "权限变更审计": "按服务端记录",
    },
    "系统维护与策略治理": {
        "运行与工具": ("模块筛选", "查找工具"),
        "动作账本": "刷新账本",
        "策略与版本复算": ("设置自主级别", "执行复算"),
    },
}

_TOOL_GROUPS = {
    "市场与趋势": ["市场概览", "趋势分析", "类目穿透"],
    "竞品与评论": ["竞品分析", "评论分析", "关键词研究"],
    "利润与寻源": ["单品利润测算", "供应商寻源", "综合评分"],
}
_OPERATIONS = {
    "采购计划": "计划编制",
    "采购执行": "待执行与撤回",
    "采购状态": "在途与到货",
    "补货草稿": "补货草稿",
}
_CHILD_CONTROLS = {
    "单项调研": {
        "市场概览": "开始市场概览",
        "趋势分析": "开始趋势分析",
        "类目穿透": "开始类目穿透",
        "竞品分析": "开始竞品分析",
        "评论分析": "开始评论分析",
        "关键词研究": "开始关键词研究",
        "单品利润测算": "仅测算利润",
        "供应商寻源": "开始供应商寻源",
        "综合评分": "开始综合评分",
    },
    "采购作业": {
        "采购计划": "提交采购计划",
        "补货草稿": "提交补货草稿",
        "采购执行": "计划状态",
        "采购状态": "计划或批次状态",
    },
}


def _select_tool(page, tool):
    group = next(name for name, tools in _TOOL_GROUPS.items() if tool in tools)
    direction = next(c for c in page.segmented_control if c.label == "调研方向")
    assert direction.options == list(_TOOL_GROUPS)
    if direction.value != group:
        direction.set_value(group).run()
        assert not page.exception and not page.error
    selector = next(c for c in page.segmented_control if c.label == "调研工具")
    assert selector.options == _TOOL_GROUPS[group]
    if selector.value != tool:
        selector.set_value(tool).run()
    assert next(c for c in page.segmented_control if c.label == "调研方向").value == group
    assert next(c for c in page.segmented_control if c.label == "调研工具").value == tool


@pytest.mark.parametrize("user", ["ops_demo", "admin", "maintainer"])
def test_every_task_matches_menu_breadcrumb_search_and_active_controls(monkeypatch, user):
    from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
    from jun_commerce.interfaces.web.presentation import (
        module_label,
        scenarios,
        search_results,
        sections,
    )

    page = _open(monkeypatch, user)
    pages = list(app.PAGES) if user == "ops_demo" else [page.sidebar.radio[0].value]
    grants = set(page.session_state["jc_identity"][2])
    calls = []
    original = WorkbenchApiClient._request

    def trace(client, path, *args, **kwargs):
        calls.append(path)
        return original(client, path, *args, **kwargs)

    monkeypatch.setattr(WorkbenchApiClient, "_request", trace)
    reads = {
        "调研记录与报告": ["/api/v1/product-research/history/search"],
        "补货计划": ["/api/v1/supply-chain/overview"],
        "采购计划": ["/api/v1/procurement/plans", "/api/v1/procurement/catalog"],
        "采购执行": ["/api/v1/procurement/plans"],
        "采购状态": ["/api/v1/procurement/plans"],
        "采购分析": [
            "/api/v1/supply-chain/overview",
            "/api/v1/procurement/plans",
            "/api/v1/supply-chain/audit-dashboard",
        ],
        **{key: ["/api/v1/service/cases/search"] for key in ("智能客服", "客诉处理", "退货处理")},
        "退货根因分析": ["/api/v1/service/cases"],
        "采购审批": ["/api/v1/approvals/pending-purchases"],
        "动作账本": ["/api/v1/audit/ledger"],
        **{
            job: ["/api/v1/operations/catalog", "/api/v1/operations/" + source]
            for job, source in [
                ("利润核算", "profit"),
                ("结算对账", "statements"),
                ("投放分析", "ads"),
                ("优化跟进", "tasks"),
            ]
        },
        "运行与工具": ["/api/v1/maintainer/overview", "/api/v1/tools"],
        "策略与版本复算": ["/api/v1/maintainer/overview"],
    }
    for module in pages:
        if len(pages) > 1:
            _select(page, module)
        expected = _TASK_CONTROLS[module]
        assert sections(module, grants) == list(expected)
        groups = scenarios(module, grants)
        assert page.sidebar.radio[1].value == next(iter(groups))
        assert [label.split()[-1] for label in page.sidebar.radio[1].options] == list(expected)
        primary_labels = {
            label
            for value in expected.values()
            for label in (value if isinstance(value, tuple) else (value,))
        }
        for task in expected:
            primary_labels.update(_CHILD_CONTROLS.get(task, {}).values())
        for task, primary in expected.items():
            assert groups[task] == [task]
            assert next(search_results(pages, grants, task)) == (module, task)
            variants = _CHILD_CONTROLS.get(task, {task: primary})
            for index, (child, active) in enumerate(variants.items()):
                calls.clear()
                if index == 0:
                    page.sidebar.radio[1].set_value(task).run()
                if task == "单项调研":
                    if index:
                        _select_tool(page, child)
                    else:
                        assert page.session_state["rs_tool"] == child
                elif task == "采购作业":
                    selector = page.segmented_control(key="supply_ops_selection")
                    assert selector.options == list(_OPERATIONS.values())
                    if index:
                        selector.set_value(_OPERATIONS[child]).run()
                    assert (
                        page.segmented_control(key="supply_ops_selection").value
                        == _OPERATIONS[child]
                    )
                assert not page.error and not page.exception and not page.tabs, child
                assert page.sidebar.radio[1].value == task
                assert next(search_results(pages, grants, child)) == (module, child)
                html = "".join(x.proto.body for x in page.get("html"))
                assert f"首页　/　{module_label(module)}　/　<span>{task}</span>" in html
                assert f"<h1>{task}</h1>" in html
                controls = {
                    item.label
                    for item in [
                        *page.main.button,
                        *page.main.text_input,
                        *page.main.selectbox,
                        *page.main.checkbox,
                    ]
                }
                if task == "权限变更审计":
                    assert active in html
                    assert not primary_labels.intersection(controls)
                else:
                    wanted = set(active) if isinstance(active, tuple) else {active}
                    assert primary_labels & controls == wanted, child
                assert bool(page.chat_input) == (task in ("选品问答", "智能客服"))
                allowed = reads.get(child, [])
                if user == "admin":
                    allowed = ["/api/v1/admin/accounts"]
                assert calls == ["/api/v1/auth/me", *allowed], child
        if user == "admin":
            page.sidebar.radio[1].set_value("账号管理").run()
            calls.clear()
            next(b for b in page.button if b.label == "新建业务账号").click().run()
            assert not page.exception and not page.error
            assert [b.label for b in page.form_submit_button] == ["创建业务账号"]
            assert calls == ["/api/v1/auth/me", "/api/v1/admin/accounts"]
    assert "jc_events" not in page.session_state
    app.st.cache_resource.clear()


def test_grant_scoped_tasks_and_search_do_not_offer_unavailable_actions():
    from jun_commerce.interfaces.web.presentation import SERVICE, SUPPLY, search_results, sections

    for grants, allowed in [
        ({"supply_chain:view"}, ["补货计划", "采购作业", "采购分析"]),
        ({"supply_chain:plan"}, ["补货计划", "采购作业"]),
        ({"supply_chain:buy"}, ["采购作业"]),
        ({"approval:decide"}, ["采购审批"]),
    ]:
        assert sections(SUPPLY, grants) == allowed
        for child, alias in _OPERATIONS.items():
            permitted = "采购作业" in allowed and (
                "supply_chain:view" not in grants or child in ("采购计划", "采购状态")
            )
            assert list(search_results([SUPPLY], grants, alias)) == (
                [(SUPPLY, child)] if permitted else []
            )
        assert list(search_results([SUPPLY], grants, "")) == [(SUPPLY, x) for x in allowed]
    assert list(search_results([SUPPLY], {"supply_chain:buy"}, "到货跟踪")) == [
        (SUPPLY, "采购状态")
    ]
    assert not list(search_results([SUPPLY], {"supply_chain:view"}, "补货草稿"))
    assert not list(search_results([SUPPLY], {"supply_chain:buy"}, "库存预警"))
    assert not list(search_results([SERVICE], {"service:support"}, "合规"))
    assert sections(SERVICE, {"service:safety_compliance"}) == []
    roleless = {"account_type": "business", "granted_features": ["approval:decide"]}
    assert not app.build_navigation(roleless)
    assert app.build_navigation({**roleless, "approver_roles": ["approver_manager"]}) == [SUPPLY]


def test_scenarios_keep_search_aliases_and_restricted_actions_in_scope():
    from jun_commerce.interfaces.web.presentation import (
        ADS,
        PROFIT,
        RESEARCH,
        SERVICE,
        SUPPLY,
        scenarios,
        search_results,
    )

    grants = set().union(*app.PAGES.values())
    for module, labels in [
        (RESEARCH, ["选品问答", "单项调研", "完整调研", "调研记录与报告"]),
        (SUPPLY, ["补货计划", "采购作业", "采购审批", "采购分析"]),
        (PROFIT, ["利润核算", "结算对账"]),
        (ADS, ["投放分析", "优化跟进"]),
        (SERVICE, ["智能客服", "客诉处理", "退货处理", "退货根因分析"]),
    ]:
        groups = scenarios(module, grants)
        assert list(groups) == labels
        for group, tasks in groups.items():
            found = list(search_results([module], grants, group))
            assert all((module, task) in found for task in tasks)
    for alias in ("九步调研进度", "选品报告", "调研历史"):
        assert list(search_results([RESEARCH], grants, alias)) == [(RESEARCH, "调研记录与报告")]
        assert not list(search_results([RESEARCH], set(), alias))
    assert list(scenarios(SERVICE, {"service:support"})) == [
        "智能客服",
        "客诉处理",
        "退货处理",
        "退货根因分析",
    ]
    assert list(scenarios(SERVICE, {"service:safety_compliance"})) == []
    assert not list(search_results([SERVICE], {"service:safety_compliance"}, "合规预审"))
    assert list(scenarios(SUPPLY, {"approval:decide"})) == ["采购审批"]


def test_research_shows_only_current_question_and_clears_it_on_navigation(monkeypatch):
    from unittest.mock import patch

    from jun_commerce.interfaces.web.research_history import ApiResearchHistory

    page = _open(monkeypatch, "ops_demo")
    assert not page.chat_input and not page.form
    page.button(key="shortcut-选品问答").click().run()
    with patch.object(ApiResearchHistory, "save") as save:
        for prompt in ("什么是 FBA？", "ergonomic wireless mouse 市场概览"):
            page.chat_input[0].set_value(prompt).run()
            assert page.session_state["research_session"].task.done.wait(3)
            page.run()
            assert not page.error and not page.exception
            assert len(page.chat_message) == 2 and page.chat_message[0].text[0].value == prompt
            assert not page.session_state["research_session"].history
            assert not page.selectbox
        assert not any("亚马逊物流" in part.value for part in page.markdown)
        next(b for b in page.button if b.label == "清空问答").click().run()
        assert not page.chat_message and page.session_state["research_session"].task is None
        assert not page.chat_input[0].value
        page.chat_input[0].set_value("什么是 FBA？").run()
        assert page.session_state["research_session"].task.done.wait(3)
        page.sidebar.button(key="jc_home").click().run()
        assert page.session_state["research_session"].task is None
        page.button(key="shortcut-选品问答").click().run()
        assert not page.chat_message and not page.chat_input[0].value
        page.chat_input[0].set_value("什么是 FBA？").run()
        assert page.session_state["research_session"].task.done.wait(3)
        page.sidebar.radio[1].set_value("调研记录与报告").run()
        assert page.session_state["research_session"].task is None
        assert not page.chat_message and not page.get("download_button")
        assert not any(b.label == "查看详情" for b in page.button)
        assert "还没有调研记录" in page.info[0].value
        page.sidebar.radio[1].set_value("选品问答").run()
        assert not page.chat_message and not page.selectbox and not page.exception
        save.assert_not_called()
    app.st.cache_resource.clear()


def test_standalone_estimate_transfers_costs_only_on_request(monkeypatch):
    from unittest.mock import patch

    from jun_commerce.interfaces.web.api_client import WorkbenchApiClient

    page = _open(monkeypatch, "ops_demo")
    _select(page, "选品调研")
    with (
        patch.object(WorkbenchApiClient, "research_pipeline_stream") as stream,
        patch.object(WorkbenchApiClient, "research_chat") as chat,
    ):
        page.sidebar.radio[1].set_value("单项调研").run()
        _select_tool(page, "单品利润测算")
        for label in ("带入无线鼠标示例", "仅测算利润", "将测算参数带入完整调研"):
            next(b for b in page.button if b.label == label).click().run()
            assert not page.error and not page.exception
        assert page.sidebar.radio[1].value == "完整调研"
        assert page.text_input(key="rs_selling_price").value == "30"
        assert not page.text_input(key="rs_keyword").value
        assert page.session_state["research_session"].task is None
        stream.assert_not_called()
        chat.assert_not_called()
    app.st.cache_resource.clear()
