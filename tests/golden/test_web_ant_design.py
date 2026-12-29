"""Regression coverage for the Ant Design Pro workbench and its read-only projections."""

from collections.abc import Iterator
from decimal import Decimal

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from jun_commerce.interfaces.web import app
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.presentation import ADS, PROFIT, SERVICE, SUPPLY
from jun_commerce.interfaces.web.view_research import _decision_note, _report_text


@pytest.fixture
def offline() -> Iterator[WorkbenchApiClient]:
    with WorkbenchApiClient(None) as client:
        yield client


@pytest.fixture
def page(monkeypatch: pytest.MonkeyPatch) -> Iterator[AppTest]:
    app.st.cache_resource.clear()
    monkeypatch.setenv("JUN_COMMERCE_WEB_MODE", "offline")
    monkeypatch.delenv("JUN_COMMERCE_WEB_API_URL", raising=False)
    try:
        yield AppTest.from_file(app.__file__, default_timeout=12).run()
    finally:
        app.st.cache_resource.clear()


def _click(page: AppTest, label: str) -> None:
    next(b for b in page.button if b.label == label).click().run()
    assert not page.exception and not page.error and not page.json


def _login(page: AppTest, user: str = "ops_demo") -> None:
    page.text_input[0].input(user)
    page.text_input[1].input(user + "-demo")
    _click(page, "登录")


def _html(page: AppTest) -> str:
    return " ".join(el.proto.body for el in page.get("html"))


def test_stock_projection_is_read_only_and_respects_view_grant(offline: WorkbenchApiClient) -> None:
    offline.login("ops_demo", "ops_demo-demo")
    assert offline.supply_chain_audit_dashboard()["records"] == []
    items = offline.stock_overview()
    assert len({i.sku for i in items}) == len(items) == 38
    assert [(i.net_gap, i.suggested_qty) for i in items[:2]] == [
        (Decimal(230), 240),
        (Decimal(51), 72),
    ]
    assert offline.stock_overview() == items
    assert offline.supply_chain_audit_dashboard()["records"] == []
    result = offline.supply_chain_replenish(items[0].sku)
    assert items[0].suggested_qty == result["suggested_qty"]
    assert offline.supply_chain_audit_dashboard()["records"]
    offline.logout()
    for user, expected in [("finance_demo", 403), ("admin", 403)]:
        offline.login(user, user + "-demo")
        with pytest.raises(httpx.HTTPStatusError) as exc:
            offline.stock_overview()
        assert exc.value.response.status_code == expected
        offline.logout()
    with pytest.raises(httpx.HTTPStatusError) as exc:
        offline.stock_overview()
    assert exc.value.response.status_code == 401


def test_pipeline_details_are_opt_in_and_use_the_submitted_target(
    offline: WorkbenchApiClient,
) -> None:
    offline.login("ops_demo", "ops_demo-demo")
    query = "ergonomic wireless mouse"
    plain = offline.research_pipeline_stream(query, timeframe="16m")
    assert plain[0]["data"] == {"index": 1, "stage": "market_overview"}
    costs = {
        "selling_price": "30",
        "cost_price": "8",
        "shipping_fee": "2",
        "duty_rate": "0.05",
        "weight_grams": "301",
        "size_tier": "small_standard",
        "category": "electronics",
    }
    events = offline.research_pipeline_stream(
        query,
        timeframe="16m",
        additional_params=costs,
        target_profit_margin="0.90",
        include_details=True,
    )
    assert [e["event"] for e in events] == ["stage"] * 7 + ["complete"]
    first = events[0]["data"]
    assert isinstance(first, dict) and first["data"]["keyword"] == query
    assert {"source", "confidence", "evidence", "updated_at", "status"} <= first.keys()
    assert events[-2]["data"]["stage"] == "profit"
    assert events[-1]["data"]["early_stop_reason"] == "profit_below_target"


def test_shortcuts_sync_navigation_survive_reruns_and_expire_at_logout(page: AppTest) -> None:
    _login(page)
    assert "重点商品" in _html(page)
    assert page.sidebar.radio[0].value is None
    chosen = ["结算对账", "补货计划"]
    page.multiselect(key="shortcut_choices").set_value(chosen).run()
    _click(page, "结算对账")
    assert [r.value for r in page.sidebar.radio] == [PROFIT, "结算对账"]
    assert page.segmented_control(key="bill_view").value == "账单与回款"
    assert not page.form_submit_button
    page.segmented_control(key="bill_view").set_value("月末复核锁定").run()
    assert [b.label for b in page.form_submit_button] == ["预览整月调整"]
    page.segmented_control(key="bill_view").set_value("差异跟进与预审").run()
    assert {b.label for b in page.form_submit_button} == {"保存跟进", "争议预审"}
    assert not page.main.radio and "P-82" in _html(page)
    _click(page, "工作台")
    assert page.multiselect(key="shortcut_choices").value == chosen
    _click(page, "补货计划")
    assert page.sidebar.radio[0].value == SUPPLY
    assert not page.metric and not page.dataframe
    page.segmented_control(key="stock_mode").set_value("预算方案规划（V2）").run()
    assert page.sidebar.radio[1].value == "补货计划"
    _click(page, "生成采购方案")
    assert page.session_state["purchase_preview"]["executed_orders"] == 0
    _click(page, "操作日志")
    assert "已完成采购规划" in _html(page)
    _click(page, "退出登录")
    for key in ("jc_pinned", "jc_events", "purchase_preview", "jc_identity", "jc_module"):
        assert key not in page.session_state
    _login(page, "cs_demo")
    assert page.sidebar.radio[0].value == SERVICE
    _click(page, "工作台")
    assert set(page.multiselect(key="shortcut_choices").options) == {
        "智能客服",
        "客诉处理",
        "退货处理",
        "退货根因分析",
    }


def test_home_highlights_only_current_replenishment_and_approval_tasks(
    page: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    def summary(section: str) -> str:
        return page.button(key="activity-" + section).label.splitlines()[1].strip()

    _login(page)
    assert summary("补货计划") == "**27 款商品需要补货**"
    assert summary("采购审批") == "核对采购待办与审批依据"

    stock_overview = WorkbenchApiClient.stock_overview

    def covered(client: WorkbenchApiClient):
        first, second = stock_overview(client)[:2]
        return [
            first.model_copy(update={"suggested_qty": 0}),
            second.model_copy(update={"stop_reason": "暂停补货"}),
        ]

    monkeypatch.setattr(WorkbenchApiClient, "stock_overview", covered)
    monkeypatch.setattr(WorkbenchApiClient, "pending_purchases", lambda self: [object()])
    page.run()
    assert summary("补货计划") == "0 款商品需要补货"
    assert summary("采购审批") == "**1 项采购等待你审批**"

    def unavailable(client: WorkbenchApiClient) -> None:
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(WorkbenchApiClient, "stock_overview", unavailable)
    monkeypatch.setattr(WorkbenchApiClient, "pending_purchases", unavailable)
    page.run()
    assert not page.exception
    assert summary("补货计划") == "按商品核对库存缺口"
    assert summary("采购审批") == "核对采购待办与审批依据"


def test_home_activity_and_shortcuts_open_existing_views_without_submitting(page: AppTest) -> None:
    from unittest.mock import patch

    _login(page)
    choices = ["调研记录与报告", "结算对账"]
    page.multiselect(key="shortcut_choices").set_value(choices).run()
    with (
        patch.object(WorkbenchApiClient, "research_chat") as chat,
        patch.object(WorkbenchApiClient, "research_pipeline_stream") as stream,
        patch.object(WorkbenchApiClient, "profit_hypotheses") as hypotheses,
    ):
        for key in ("activity-选品问答", "shortcut-调研记录与报告"):
            page.button(key=key).click().run()
            assert page.sidebar.radio[1].value == "调研记录与报告"
            assert not page.exception and not page.error and not page.chat_input
            _click(page, "工作台")
        _click(page, "结算对账")
        assert page.sidebar.radio[1].value == "结算对账"
        page.segmented_control(key="bill_view").set_value("差异跟进与预审").run()
        assert not page.main.radio and "结算差异" in _html(page)
        assert "jc_events" not in page.session_state
        chat.assert_not_called()
        stream.assert_not_called()
        hypotheses.assert_not_called()


def _fill_evidence(page: AppTest) -> None:
    for label, value in [("地区", "US"), ("规格档", "20cm 1kg"), ("附件编号", "ST-1208 P-82")]:
        next(t for t in page.text_input if t.label == label).input(value)


def test_ad_experiment_and_dispute_are_explicit_review_requests(page: AppTest, monkeypatch) -> None:
    _login(page)
    calls = []
    original = WorkbenchApiClient.operations

    def record(client, endpoint, **fields):
        result = original(client, endpoint, **fields)
        calls.append((endpoint, fields, result))
        return result

    monkeypatch.setattr(WorkbenchApiClient, "operations", record)
    page.sidebar.radio[0].set_value(PROFIT).run()
    page.sidebar.radio[1].set_value("结算对账").run()
    page.segmented_control(key="bill_view").set_value("差异跟进与预审").run()
    assert not any(action == "fee" for action, _, _ in calls)
    _fill_evidence(page)
    next(t for t in page.text_input if t.label == "费率版本").input("old")
    _click(page, "争议预审")
    assert not page.success and calls[-1][2]["status"] != "dispute_ready"
    next(t for t in page.text_input if t.label == "费率版本").input("v1")
    _click(page, "争议预审")
    assert page.success and calls[-1][2]["status"] == "dispute_ready"
    assert not any(action == "resolve" for action, _, _ in calls)
    page.sidebar.radio[0].set_value(ADS).run()
    assert calls[-1][0] == "ads"
    assert calls[-1][1]["currency"] == "USD" and calls[-1][1]["window"] == 7
    assert not any(action == "create-task" for action, _, _ in calls)
    _click(page, "创建优化任务")
    page.text_input(key="action_note").input("降低出价")
    next(t for t in page.text_input if t.label == "停止条件").input("转化率持续下滑")
    next(t for t in page.text_input if t.label == "回退办法").input("恢复原出价")
    _click(page, "预览方案")
    assert calls[-1][2]["status"] == "preview"
    _click(page, "提交审批")
    actions = [result for action, _, result in calls if action == "task-action"]
    assert len(actions) == 2 and actions[-1]["status"] == "pending"
    assert not actions[-1]["external_write"] and actions[-1]["plan"]["id"]
    page.run()
    assert len([action for action, _, _ in calls if action == "task-action"]) == 2


def test_research_summary_uses_percentage_points_and_handles_partial_reports() -> None:
    scores = {"advice": "谨慎", "dimension_scores": {"demand": "80", "competition": "18"}}
    profit = {"profit_margin_pct": "43.00"}
    result = _decision_note(scores, profit, "25")
    assert "高于目标 18.00 个百分点" in result and "竞争空间得分最低" in result
    assert "低于目标 7.00 个百分点" in _decision_note({}, profit, "50")
    assert "与目标持平" in _decision_note({}, profit, "43")
    assert "目标" not in _decision_note(scores, profit, None)
    assert _decision_note({}, {}, None) == ""
    assert "![" not in _report_text("## 说明\n![外部图片](https://example.test/1.png)")


def test_plan_edits_restore_conditions_and_keep_the_selected_plan(page: AppTest) -> None:
    _login(page)
    _click(page, "补货计划")
    page.segmented_control(key="stock_mode").set_value("预算方案规划（V2）").run()
    query = "未来30天 预算8万元 高利润 单位贡献利润"
    next(x for x in page.text_area if x.label == "采购目标").input(query)
    _click(page, "生成采购方案")
    result = page.session_state["purchase_preview"]
    assert result["executed_orders"] == 0
    page.button(key="plan_pick_1").click().run()
    selected = result["plans"][1]["plan_id"]
    assert page.session_state["plan_choice"] == selected
    _click(page, "调整条件")
    assert next(x for x in page.text_area if x.label == "采购目标").value == query
    _click(page, "返回已有方案")
    assert page.session_state["plan_choice"] == selected
    assert len(page.session_state["jc_events"]) == 1


def test_each_purchase_approval_requires_its_own_decision_and_confirmation(page: AppTest) -> None:
    _login(page)
    _click(page, "采购审批")
    assert not any(b.label == "启动运行" for b in page.button)
    page.sidebar.radio[1].set_value("采购作业").run()
    assert page.segmented_control(key="supply_ops_selection").value == "计划编制"
    page.text_input[0].input("多款采购")
    page.multiselect[0].set_value(["store-A_T恤_白_M", "TEE-RD-S"]).run()
    page.number_input[0].set_value(240).run()
    _click(page, "提交采购计划")
    _click(page, "前往采购执行")
    assert not page.checkbox[0].value
    page.checkbox[0].check().run()
    _click(page, "执行采购计划")
    assert page.sidebar.radio[1].value == "采购作业"
    assert page.segmented_control(key="supply_ops_selection").value == "在途与到货"
    _click(page, "前往采购审批")
    tickets = [b.key.removeprefix("approve-") for b in page.button if b.label == "批准"]
    assert len(set(tickets)) == 2 and "CNY 2,400.00" in _html(page)
    for ticket in tickets:
        assert not page.text_area
        page.button(key="approve-" + ticket).click().run()
        assert ticket in _html(page)
        page.text_area[0].input("引用 " + ticket)
        _click(page, "确认批准")
        assert ticket not in _html(page)
    page.sidebar.radio[1].set_value("采购作业").run()
    page.segmented_control(key="supply_ops_selection").set_value("在途与到货").run()
    assert "待下单" in _html(page)
    for _ in tickets:
        batch = next(x for x in page.selectbox if x.label == "处理批次")
        batch.select_index(next(i for i, s in enumerate(batch.options) if "待下单" in s)).run()
        assert not page.checkbox[0].value
        page.checkbox[0].check().run()
        _click(page, "确认下单至模拟 ERP")
    assert "待到货" in _html(page)
    page.sidebar.radio[1].set_value("采购分析").run()
    assert all("引用 " + ticket in _html(page) for ticket in tickets)
    assert len(page.get("plotly_chart")) >= 4


def test_permission_change_discards_previous_workspace(
    page: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    _login(page)
    page.sidebar.radio[0].set_value(PROFIT).run()
    page.sidebar.radio[1].set_value("结算对账").run()
    page.segmented_control(key="bill_view").set_value("差异跟进与预审").run()
    _fill_evidence(page)
    _click(page, "争议预审")
    assert page.success and "jc_events" in page.session_state and "P-82" in _html(page)
    monkeypatch.setattr(
        WorkbenchApiClient,
        "me",
        lambda self: {
            "username": "ops_demo",
            "account_type": "business",
            "granted_features": ["service:support"],
        },
    )
    page.run()
    assert not page.exception and not page.error
    assert page.sidebar.radio[0].value == SERVICE
    assert page.sidebar.radio[1].value == "智能客服"
    assert page.chat_input and not page.main.radio
    assert not any(button.key == "jc_analysis" for button in page.button)
    assert "P-82" not in _html(page)
    for key in ("settle_store", "jc_events", "shortcut_choices", "bill_note"):
        assert key not in page.session_state


def test_service_history_is_redacted_and_return_rates_keep_unknowns(page: AppTest) -> None:
    _login(page, "cs_demo")
    message = "退货流程是什么？联系地址 buyer@example.test"
    page.chat_input[0].set_value(message).run()
    rendered = _html(page) + str([t.value for t in page.text])
    assert "[email]" in rendered
    history = [b.label for b in page.button if (b.key or "").startswith("sc_thread_")]
    assert len(history) == 1 and "退货流程" in history[0]
    assert "buyer@example.test" not in rendered + str(history)
    assert "退货流程" not in str(page.session_state["jc_events"])
    page.sidebar.radio[1].set_value("退货根因分析").run()
    source = next(c for c in page.segmented_control if c.label == "分析数据")
    source.set_value("手工录入明细").run()
    _click(page, "退货归因")
    assert all(label in _html(page) for label in ("1.05%", "20.00%", "履约量未知", "100.0%"))
    _click(page, "退出登录")
    assert "sc_select_chat" not in page.session_state and "return_report" not in page.session_state


def test_policy_replay_keeps_active_version_and_level(page: AppTest) -> None:
    _login(page, "maintainer")
    assert page.sidebar.radio[1].value == "运行与工具" and "golden-v1" in _html(page)
    _click(page, "多版本复算")
    assert page.sidebar.radio[1].value == "策略与版本复算"
    assert "golden-v1" in _html(page) and "半自动" in _html(page)
    assert next(b for b in page.button if b.label == "设置自主级别").disabled
    _click(page, "执行复算")
    _, rows = page.session_state["policy_result"]
    assert rows[0]["policy_version"] == "golden-v1" and rows[0]["outcome"] == "approval"
    page.sidebar.radio[1].set_value("策略与版本复算").run()
    assert "采购经理" in _html(page) and "半自动" in _html(page)


def test_finance_handoffs_keep_the_order_and_settlement_scope_without_submitting(
    page: AppTest, monkeypatch
):
    _login(page)
    original = WorkbenchApiClient.operations
    calls = []

    def record(client, endpoint, **fields):
        calls.append((endpoint, fields))
        return original(client, endpoint, **fields)

    monkeypatch.setattr(WorkbenchApiClient, "operations", record)
    page.sidebar.radio[0].set_value(PROFIT).run()
    page.text_input(key="profit_orders").input("US-1916").run()
    assert calls[-1][1]["orders"] == ["US-1916"]
    _click(page, "核对结算账单")
    assert page.sidebar.radio[1].value == "结算对账"
    assert calls[-1] == ("statements", {"store_id": "US-DEMO", "month": "2026-12"})
    assert next(t for t in page.text_input if t.label == "订单、单据或原因").value == "US-1916"
    assert set(k for k, _ in calls) == {"catalog", "profit", "statements"}
    _click(page, "查看关联订单")
    assert calls[-1][1]["orders"] == ["US-1916"]
    assert calls[-1][1]["start"] == calls[-1][1]["end"] == "2026-12-13"
    _click(page, "返回结算差异")
    page.text_input(key="bill_note").input("核实扣款")
    _click(page, "保存跟进")
    _click(page, "操作日志")
    _click(page, "结算对账")
    assert page.sidebar.radio[1].value == "结算对账"
    assert page.selectbox(key="settle_store").value == "US-DEMO"
    assert sum(k == "resolve" for k, _ in calls) == 1


def test_account_links_use_the_chosen_user_and_never_submit_changes(page: AppTest):
    from unittest.mock import patch

    _login(page, "admin")
    with (
        patch.object(WorkbenchApiClient, "admin_set_account_status") as status,
        patch.object(WorkbenchApiClient, "admin_assign_features") as features,
    ):
        assert page.sidebar.radio[1].value == "账号管理"
        row = [b for b in page.button if (b.key or "").startswith("user_show_")][1]
        account_id = row.key.removeprefix("user_show_")
        user = row.proto.help.removeprefix("查看 ").removesuffix(" 的权限")
        for label in ("调整功能权限", "账号启停", "查看授权记录"):
            page.button(key=row.key).click().run()
            assert page.session_state["account_chosen"] == user
            _click(page, label)
            if label == "查看授权记录":
                assert page.sidebar.radio[1].value == "权限变更审计"
                assert page.selectbox(key="audit_user").value == user
            else:
                assert page.sidebar.radio[1].value == "账号管理"
                assert any(t.value.endswith(" · " + user) for t in page.text)
                if label == "调整功能权限":
                    assert [b.label for b in page.form_submit_button] == ["保存完整授权"]
                    assert any(
                        (m.key or "").startswith(f"edit-{account_id}-") for m in page.multiselect
                    )
                else:
                    assert page.button(key="status-" + account_id).disabled
            page.sidebar.radio[1].set_value("账号管理").run()
        status.assert_not_called()
        features.assert_not_called()
