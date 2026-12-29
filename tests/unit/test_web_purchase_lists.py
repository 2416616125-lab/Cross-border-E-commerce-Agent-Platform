"""End-to-end workbench checks for the annotated procurement screens."""

import json
from dataclasses import replace
from datetime import date, timedelta
from unittest.mock import Mock, patch

import pytest
from streamlit.testing.v1 import AppTest

from jun_commerce.domain.supply_chain import select_supplier
from jun_commerce.interfaces.web import app, view_plans, view_supply
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.presentation import SUPPLY


def markup(page):
    return " ".join(el.proto.body for el in page.get("html"))


def click(page, label):
    next(btn for btn in page.button if btn.label == label and not btn.disabled).click().run()
    assert not page.exception and not page.error


@pytest.fixture
def stock_page(monkeypatch):
    app.st.cache_resource.clear()
    monkeypatch.setenv("JUN_COMMERCE_WEB_MODE", "offline")
    monkeypatch.delenv("JUN_COMMERCE_WEB_API_URL", raising=False)
    try:
        page = AppTest.from_file(app.__file__, default_timeout=20).run()
        page.text_input[0].input("ops_demo")
        page.text_input[1].input("ops_demo-demo")
        click(page, "登录")
        with patch.object(
            WorkbenchApiClient,
            "stock_overview",
            autospec=True,
            side_effect=WorkbenchApiClient.stock_overview,
        ) as read:
            page.sidebar.radio[0].set_value(SUPPLY).run()
            client = read.call_args.args[0]
        assert not page.exception and not page.error
        yield page, client
    finally:
        app.st.cache_resource.clear()


def _sample_plans(client, n=11):
    plans = []
    for i, quote in enumerate(q for q in client.procurement_catalog() if q["recommended"]):
        if i >= n:
            break
        day = date(2027, 1, i + 1)
        qty = -(-quote["minimum_qty"] // quote["carton"]) * quote["carton"]
        plans.append(
            client.create_plan(
                dict(
                    name=f"月度补货 {i + 1:02}",
                    idempotency_key=f"plan-{i}",
                    submit=True,
                    lines=[
                        dict(
                            sku_key=quote["sku_key"],
                            supplier_id=quote["supplier_id"],
                            unit_price=quote["unit_price"],
                            order_date=day.isoformat(),
                            order_qty=qty,
                            expected_arrival_date=(
                                day + timedelta(days=quote["lead_time_days"])
                            ).isoformat(),
                        )
                    ],
                )
            )
        )
    assert len(plans) == n
    return plans


def test_stock_pages_filters_and_charts_operate_without_a_plan(stock_page):
    page, client = stock_page
    assert page.sidebar.radio[1].value == "补货计划"
    assert (
        "智能采购规划" not in markup(page) and "智能采购规划" not in page.sidebar.radio[1].options
    )
    assert not page.main.radio and not client.procurement_plans()
    rows = client.stock_overview()
    assert rows[10].sku not in markup(page)
    click(page, "下一页")
    assert rows[10].sku in markup(page)
    page.text_input(key="stock_query").input(rows[1].sku.lower()).run()
    assert page.session_state["stock_page"] == 1
    assert rows[1].sku in markup(page)
    click(page, "重置")
    assert page.text_input(key="stock_query").value == ""
    page.sidebar.radio[1].set_value("采购分析").run()
    charts = page.get("plotly_chart")
    assert len(charts) == 2 and "建议补货" in markup(page)
    assert sum(json.loads(charts[0].proto.spec)["data"][0]["values"]) == len(rows)
    page.text_input(key="rank_query").input("TEE-RD-S").run()
    chart = json.loads(page.get("plotly_chart")[1].proto.spec)
    assert chart["data"][0]["x"] == [72]
    page.selectbox(key="rank_metric").select("可售天数").run()
    days_chart = json.loads(page.get("plotly_chart")[1].proto.spec)
    assert days_chart["layout"]["xaxis"]["title"]["text"] == "可售天数（天）"
    assert not client.procurement_plans() and not client.pending_purchases()


def test_no_eligible_supplier_keeps_reason_without_enabling_an_order(stock_page):
    page, client = stock_page
    catalog = client.supplier_screening()
    item = client.stock_overview()[0]
    result = select_supplier([], exclusions=item.suppliers.exclusions)
    catalog.reviews = {item.sku: result, "NO-QUOTE": select_supplier([])}
    catalog.quotes = [q for q in catalog.quotes if q.stock_source == "预算示例"]
    with patch.object(WorkbenchApiClient, "supplier_screening", return_value=catalog):
        page.sidebar.radio[1].set_value("采购作业").run()
        assert not page.exception and not page.error
        assert "未提供报价" in markup(page) and "资质待审核" in markup(page)
        assert not any(b.label == "提交采购计划" for b in page.button)
        assert not client.procurement_plans()


def test_manual_draft_needs_explicit_reselection_if_supplier_is_removed(stock_page):
    page, client = stock_page
    click(page, "计算补货计划")
    click(page, "带入采购表单")
    click(page, "保存为草稿")
    catalog = client.supplier_screening()
    sku = client.procurement_plans()[0]["lines"][0]["sku_key"]
    result = catalog.reviews[sku]
    other = result.rankings[1]
    catalog.reviews[sku] = replace(result, selected=other, rankings=(other,), rationale="改选甲厂")
    catalog.quotes = [
        q for q in catalog.quotes if q.sku_key != sku or q.supplier_id == other.supplier_id
    ]
    with patch.object(WorkbenchApiClient, "supplier_screening", return_value=catalog):
        page.run()
        assert not page.exception and not page.error
        assert any("重新选择供应商" in w.value for w in page.warning)
        assert next(b for b in page.button if b.label == "保存修改").disabled
        supplier = next(s for s in page.selectbox if s.label.endswith("批供应商"))
        assert supplier.value is None
        supplier.select(other.supplier_id).run()
        click(page, "保存修改")
    assert client.procurement_plans()[0]["lines"][0]["supplier_id"] == "SUP-A"


def test_editor_budget_withdraw_resubmit_and_status_preserve_plan_and_reason(stock_page):
    page, client = stock_page
    click(page, "计算补货计划")
    click(page, "带入采购表单")
    assert page.segmented_control(key="supply_ops_selection").options == [
        "计划编制",
        "待执行与撤回",
        "在途与到货",
        "补货草稿",
    ]
    assert any("供应商比较与推荐理由" in item.label for item in page.expander)
    assert any("推荐 SUP-B" in item.value for item in page.text)
    assert "综合得分" in markup(page) and "SUP-A" in markup(page)
    assert all(weight in markup(page) for weight in ("40%", "30%", "20%", "10%"))
    assert "上批有划痕" in markup(page) and "60 分" in markup(page)
    assert "SUP-C" in markup(page) and "资质待审核" in markup(page)
    suppliers = next(s for s in page.selectbox if s.label.endswith("批供应商"))
    assert len(suppliers.options) == 2 and suppliers.value == "SUP-B"
    assert not any("丙厂" in v for v in suppliers.options)
    next(t for t in page.text_input if t.label == "采购用途").input("元旦促销")
    budget = next(t for t in page.text_input if t.label == "计划预算（元）")
    budget.input("2399.99").run()
    assert any("超出计划预算" in w.value for w in page.warning)
    assert next(b for b in page.button if b.label == "提交采购计划").disabled
    page.text_input(key=budget.key).input("2400").run()
    with patch.object(app.st, "toast") as toast:
        click(page, "提交采购计划")
        toast.assert_called_once()
    assert len(page.get("download_button")) >= 2
    (plan,) = client.procurement_plans()
    assert plan["purpose"] == "元旦促销" and plan["budget"]["cents"] == 240000
    click(page, "前往采购执行")
    assert "按计划逐批生成采购单" not in markup(page)
    assert not page.main.radio
    assert all("运行恢复" not in x.label for x in page.expander)
    page.checkbox[0].check().run()
    click(page, "撤回")
    page.text_area[0].input("调整到货日")
    click(page, "确认撤回")
    assert "已撤回" in markup(page) and "调整到货日" in markup(page)
    assert not client.pending_purchases()
    click(page, "修改计划")
    next(t for t in page.text_input if t.label == "计划名称").input("促销调整")
    click(page, "保存修改")
    assert client.procurement_plans()[0]["status"] == "withdrawn"
    page.segmented_control(key="supply_ops_selection").set_value("待执行与撤回").run()
    click(page, "重新发起")
    assert next(b for b in page.button if b.label == "执行采购计划").disabled
    (result,) = client.procurement_plans()
    assert result["plan_id"] == plan["plan_id"] and result["name"] == "促销调整"
    assert result["status"] == "submitted" and result["version"] == 4
    assert [e["action"] for e in result["history"]][-3:] == ["撤回", "编辑", "重新发起"]
    assert not client.pending_purchases()


@pytest.mark.parametrize(
    ("scope", "section"), [("execute", "待执行与撤回"), ("status", "在途与到货")]
)
def test_plan_list_search_date_range_reset_and_pages(stock_page, scope, section):
    page, client = stock_page
    plans = _sample_plans(client)
    page.sidebar.radio[1].set_value("采购作业").run()
    page.segmented_control(key="supply_ops_selection").set_value(section).run()
    assert not page.exception
    assert "以各批次的审批和 ERP 回执为准" not in markup(page)
    assert "刷新采购状态" not in {b.label for b in page.button}
    assert len(page.selectbox(key="selected_" + scope).options) == 10
    click(page, "下一页")
    assert page.selectbox(key="selected_" + scope).value == plans[0]["plan_id"]
    assert next(b for b in page.button if b.label == "下一页").disabled
    page.text_input(key=scope + "_keyword").input("月度补货 05").run()
    assert page.session_state[scope + "_page"] == 1
    assert page.selectbox(key="selected_" + scope).value == plans[4]["plan_id"]
    page.selectbox(key=scope + "_state").select("withdrawn").run()
    assert not any(b.label == "执行采购计划" for b in page.button)
    click(page, "重置")
    assert page.text_input(key=scope + "_keyword").value == ""
    assert page.selectbox(key=scope + "_state").value == ""
    page.date_input(key=scope + "_dates").set_value((date(2027, 1, 2), date(2027, 1, 4))).run()
    assert len(page.selectbox(key="selected_" + scope).options) == 3
    click(page, "重置")
    page.selectbox(key=scope + "_size").select(5).run()
    assert len(page.selectbox(key="selected_" + scope).options) == 5
    click(page, "下一页")
    click(page, "上一页")
    assert page.session_state[scope + "_page"] == 1


def test_ticket_query_date_pages_rejection_and_automatic_clamping(stock_page):
    page, client = stock_page
    for plan in _sample_plans(client):
        client.change_plan(plan["plan_id"], "execute", {"version": 1})
    page.sidebar.radio[1].set_value("采购审批").run()
    assert not page.exception
    assert "刷新待审批采购" not in {b.label for b in page.button}
    assert "审批编号" not in {i.label for i in page.text_input}
    assert not page.text_area and not page.form_submit_button
    assert len([b for b in page.button if b.label == "批准"]) == 10
    click(page, "下一页")
    assert len([b for b in page.button if b.label == "驳回"]) == 1
    click(page, "驳回")
    click(page, "确认驳回")
    assert len(client.pending_purchases()) == 11 and page.warning
    page.text_area[0].input("请核实交付日期")
    click(page, "确认驳回")
    assert page.session_state["approvals_page"] == 1 and len(client.pending_purchases()) == 10
    assert any(
        p["history"][-1]["detail"].endswith("请核实交付日期") for p in client.procurement_plans()
    )
    item = client.pending_purchases()[0]
    page.text_input(key="approvals_keyword").input(item.run.po_id).run()
    assert len([b for b in page.button if b.label == "批准"]) == 1
    page.selectbox(key="approvals_type").select("补货草稿").run()
    assert not any(b.label == "批准" for b in page.button)
    click(page, "重置")
    day = item.run.as_of
    page.date_input(key="approvals_dates").set_value((day, day)).run()
    assert len([b for b in page.button if b.label == "驳回"]) == 1
    page.button(key=f"approve-{item.run.approval_id}").click().run()
    assert item.run.po_id in markup(page)
    page.text_area[0].input("交付日期已核对")
    click(page, "确认批准")
    assert len(client.pending_purchases()) == 9
    assert not any(b.label == "批准" for b in page.button)
    page.sidebar.radio[1].set_value("采购分析").run()
    assert len(page.get("plotly_chart")) == 4


@pytest.mark.parametrize(
    ("grant", "write"),
    [
        ("supply_chain:view", False),
        ("supply_chain:plan", True),
        ("supply_chain:buy", True),
        ("approval:decide", None),
    ],
)
def test_operations_grants_and_legacy_routes(grant, write):
    client = Mock()
    with (
        patch.object(view_supply, "active_section") as active,
        patch.object(view_supply, "st") as ui,
        patch.object(view_plans, "plans_view") as plans,
        patch.object(view_plans, "execute_view") as execute,
        patch.object(view_plans, "status_view") as status,
        patch.object(view_supply, "_draft") as draft,
    ):
        ui.session_state = {}
        ui.segmented_control.return_value = None
        active.return_value = "采购作业"
        view_supply.supply(client, {grant})
        if write is None:
            ui.segmented_control.assert_not_called()
            plans.assert_not_called()
        else:
            expected = ["计划编制", "在途与到货"]
            if write:
                expected = ["计划编制", "待执行与撤回", "在途与到货", "补货草稿"]
            assert ui.segmented_control.call_args.args[1] == expected
            plans.assert_called_once_with(client, write)
        plans.reset_mock()
        for section in ("采购计划", "采购执行", "采购状态", "补货草稿"):
            active.return_value = section
            view_supply.supply(client, {grant})
        assert plans.called == status.called == (write is not None)
        assert execute.called == draft.called == bool(write)


def test_operations_target_consumes_focus_only_in_execution(stock_page):
    page, client = stock_page
    target = _sample_plans(client)[0]["plan_id"]
    page.session_state["plan_focus"] = target
    page.session_state["plan_notice"] = "已定位采购计划"
    page.session_state["supply_ops_tab"] = "待执行与撤回"
    with (
        patch.object(view_supply, "active_section", return_value="采购作业"),
        patch.object(app.st, "toast") as toast,
        patch.object(view_plans, "plans_view") as plans,
        patch.object(view_plans, "status_view") as status,
        patch.object(view_supply, "_draft") as draft,
    ):
        page.run()
        assert not page.exception
        assert page.selectbox(key="selected_execute").value == target
        assert page.session_state["execute_page"] == 2
        toast.assert_called_once_with("已定位采购计划", icon=":material/check_circle:")
        assert "plan_focus" not in page.session_state
        assert "plan_notice" not in page.session_state
        plans.assert_not_called()
        status.assert_not_called()
        draft.assert_not_called()


def test_batch_summaries_and_analysis_reset(stock_page):
    page, client = stock_page
    click(page, "计算补货计划")
    click(page, "带入采购表单")
    click(page, "增加批次")
    headers = [item.label for item in page.expander if "小计" in item.label]
    assert len(headers) == 2 and all("SUP-B" in title and "件" in title for title in headers)
    assert any("未保存" in item.value for item in page.caption)
    assert not client.procurement_plans()
    _sample_plans(client, 1)
    page.sidebar.radio[1].set_value("采购分析").run()
    page.text_input(key="analysis_keyword").input("无匹配记录").run()
    click(page, "重置筛选")
    assert page.text_input(key="analysis_keyword").value == ""
    assert page.selectbox(key="selected_analysis").value


@pytest.mark.parametrize("state", ["approved", "scheduled"])
@pytest.mark.parametrize("grant", ["supply_chain:view", "supply_chain:buy", "supply_chain:plan"])
def test_status_actions_require_plan_and_confirmation(state, grant):
    client = Mock()
    line = {
        "run_id": "run-1",
        "line_no": 1,
        "sku_key": "SKU",
        "status": state,
        "order_date": "2027-01-01",
    }
    plan = {"lines": [line], "version": 1}
    with (
        patch.object(view_plans, "panel"),
        patch.object(view_plans, "_plan_list", return_value=plan),
        patch.object(view_plans, "_history"),
        patch.object(view_plans, "st") as ui,
    ):
        ui.selectbox.return_value = "run-1"
        ui.checkbox.return_value = False
        view_plans.status_view(client, {grant})
        if grant == "supply_chain:plan":
            label = "更新到货跟踪" if state == "scheduled" else "确认下单至模拟 ERP"
            assert ui.button.call_args.args == (label,)
            assert ui.button.call_args.kwargs["disabled"]
        else:
            ui.button.assert_not_called()
            ui.checkbox.assert_not_called()
        client.supply_chain_resume.assert_not_called()


def test_segment_switch_keeps_operations_open_without_creating_a_draft(stock_page):
    page, client = stock_page
    page.sidebar.radio[1].set_value("采购作业").run()
    with patch.object(WorkbenchApiClient, "supply_chain_replenish") as draft:
        page.segmented_control(key="supply_ops_selection").set_value("补货草稿").run()
        assert (
            not page.exception
            and page.segmented_control(key="supply_ops_selection").value == "补货草稿"
        )
        assert page.sidebar.radio[1].value == "采购作业"
        assert page.text_input(key="replenish_sku").value == ""
        draft.assert_not_called()
    assert not client.procurement_plans()
