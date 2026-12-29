"""Offline checks for replenishment previews and procurement scenario selection."""

from collections.abc import Iterator
from dataclasses import replace
from unittest.mock import Mock, patch

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from jun_commerce.domain.shared.control_plane import Role
from jun_commerce.domain.shared.money import Money
from jun_commerce.infrastructure.repositories.supply_chain_golden import load_stop_cases
from jun_commerce.interfaces.api.deps import build_default_container
from jun_commerce.interfaces.web import app, view_supply
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.labels import option
from jun_commerce.interfaces.web.presentation import SUPPLY


def _click(page: AppTest, label: str) -> None:
    next(b for b in page.button if b.label == label).click().run()
    assert not page.error and not page.exception


@pytest.fixture
def page(monkeypatch: pytest.MonkeyPatch) -> Iterator[AppTest]:
    app.st.cache_resource.clear()
    monkeypatch.setenv("JUN_COMMERCE_WEB_MODE", "offline")
    monkeypatch.delenv("JUN_COMMERCE_WEB_API_URL", raising=False)
    try:
        view = AppTest.from_file(app.__file__, default_timeout=12).run()
        view.text_input[0].input("ops_demo")
        view.text_input[1].input("ops_demo-demo")
        _click(view, "登录")
        view.sidebar.radio[0].set_value(SUPPLY).run()
        assert view.sidebar.radio[1].value == "补货计划"
        yield view
    finally:
        app.st.cache_resource.clear()


def test_acc_011_013_preview_has_policy_and_supplier_scores_without_a_draft(page: AppTest) -> None:
    with (
        patch.object(WorkbenchApiClient, "supply_chain_replenish") as draft,
        patch.object(WorkbenchApiClient, "supply_chain_run") as start,
    ):
        _click(page, "计算补货计划")
        result = page.session_state["stock_plan"]
        assert not page.metric
        assert any(
            "建议补货量" in el.proto.body and "240" in el.proto.body for el in page.get("html")
        )
        assert (result.net_gap, result.suggested_qty) == (230, 240)
        assert result.deducted_shipment_ids == ("S1",)
        assert result.draft_policy.required_approvers == ("采购经理",)
        assert [row.supplier_id for row in result.suppliers.rankings] == ["SUP-B", "SUP-A"]
        assert "缩短 15 天" in result.suppliers.trade_off_note
        assert page.sidebar.radio[1].value == "补货计划"
        assert not page.main.radio
        assert any("综合得分" in el.proto.body for el in page.get("html"))
        _click(page, "带入采购表单")
        assert page.sidebar.radio[1].value == "采购作业"
        assert page.segmented_control(key="supply_ops_selection").value == "计划编制"
        assert page.multiselect[0].value == [result.sku]
        assert page.number_input[0].value == result.suggested_qty
        assert page.selectbox[-1].value == "SUP-B"
        draft.assert_not_called()
        start.assert_not_called()


def test_sku_switch_keeps_stale_result_until_refresh(page: AppTest) -> None:
    _click(page, "计算补货计划")
    previous = page.session_state["stock_plan"].sku
    page.text_input(key="stock_query").input("TEE").run()
    assert not page.metric
    assert any("已过期" in w.value for w in page.warning)
    assert all(b.label != "带入采购表单" for b in page.button)
    assert page.session_state["stock_plan"].sku == previous
    _click(page, "计算补货计划")
    assert any("72 件低于 SUP-B 起订量 100 件" in item.value for item in page.warning)
    assert any(b.label == "带入采购表单" for b in page.button)
    page.text_input(key="stock_query").input("unknown-sku").run()
    assert next(b for b in page.button if b.label == "计算补货计划").disabled
    page.text_input(key="stock_query").input("").run()
    assert page.selectbox(key="stock_sku").value
    assert not page.metric


def test_moq_notice_preserves_quantity_amount_and_pending_ticket(page: AppTest) -> None:
    page.text_input(key="stock_query").input("TEE").run()
    _click(page, "计算补货计划")
    _click(page, "带入采购表单")
    assert page.multiselect[0].value == ["TEE-RD-S"]
    assert page.number_input[0].value == 72
    _click(page, "提交采购计划")
    _click(page, "前往采购执行")
    assert "purchase_run" not in page.session_state
    assert any("整箱补足需 120 件" in item.value for item in page.warning)
    page.checkbox[0].check().run()
    _click(page, "执行采购计划")
    _click(page, "前往采购审批")
    assert not any(i.label == "审批编号" for i in page.text_input)
    _click(page, "批准")
    assert any("48 件和 CNY 480.00" in item.value for item in page.warning)
    assert any("CNY 720.00" in item.proto.body for item in page.get("html"))
    _click(page, "取消")
    assert any(btn.label == "批准" for btn in page.button)


def test_legacy_run_preserves_original_moq_and_separate_draft_value() -> None:
    with WorkbenchApiClient(None) as client:
        client.login("ops_demo", "ops_demo-demo")
        run = client.supply_chain_run("TEE-RD-S", idempotency_key="moq-below")
        assert run["status"] == "pending_approval" and run["erp_po_no"] is None
        assert run["suggested_qty"] == 72 and run["draft_amount"]["cents"] == 280800
        review = run["purchase_review"]
        assert review["quantity"] == 72 and review["supplier_moq"] == 100
        assert review["total"]["cents"] == 72000
        assert review["reference_quantity"] == 120 and review["reference_total"]["cents"] == 120000
        assert review["extra_cost"]["cents"] == 48000
        assert review["projected_policy"]["required_approvers"] == ["采购经理"]
        assert run["approval_policy"]["required_approvers"] == ["采购经理"]


def test_approver_inbox_is_limited_to_authorized_pending_orders() -> None:
    with WorkbenchApiClient(None) as client:
        client.login("buyer_demo", "buyer_demo-demo")
        run = client.supply_chain_run("TEE-RD-S", idempotency_key="moq-inbox")
        with pytest.raises(httpx.HTTPStatusError) as exc:
            client.pending_purchases()
        assert exc.value.response.status_code == 403
        client.logout()
        client.login("ops_demo", "ops_demo-demo")
        (pending,) = client.pending_purchases()
        assert pending.run.run_id == run["run_id"]
        assert pending.required_approvers == ("采购经理",)
        assert pending.run.purchase_review.total == Money(72000, "CNY")
        assert len(client.supply_chain_audit_dashboard()["records"]) == 1


def _client(page: AppTest) -> WorkbenchApiClient:
    # Prepare existing API jobs without bringing the old launch form back into the workbench.
    with patch.object(
        WorkbenchApiClient,
        "stock_overview",
        autospec=True,
        side_effect=WorkbenchApiClient.stock_overview,
    ) as read:
        page.run()
        return read.call_args.args[0]


def test_inbox_approval_retains_reference_and_requires_explicit_resume(page: AppTest) -> None:
    client = _client(page)
    first = client.supply_chain_run(idempotency_key="inbox-one")
    second = client.supply_chain_run(idempotency_key="inbox-two")
    _click(page, "工作台")
    next(b for b in page.button if "2 项采购等待你审批" in b.label).click().run()
    ticket = first["approval_id"]
    with patch.object(WorkbenchApiClient, "supply_chain_resume") as resume:
        page.button(key=f"approve-{ticket}").click().run()
        assert any("CNY 4,800.00" in row.proto.body for row in page.get("html"))
        with patch.object(app.st, "toast") as toast:
            _click(page, "确认批准")
            toast.assert_called_once()
        resume.assert_not_called()
        assert [p.run.approval_id for p in client.pending_purchases()] == [second["approval_id"]]
    order = client.supply_chain_resume(first["run_id"])
    assert order["po_id"] and order["approval_id"] != ticket


@pytest.mark.parametrize(
    ("cents", "risk"),
    [(999_999, "low"), (1_000_000, "medium"), (50_000_000, "medium"), (50_000_001, "high")],
)
def test_po_risk_uses_original_total_not_the_higher_moq_quote(cents: int, risk: str) -> None:
    from jun_commerce.domain.supply_chain import select_supplier

    service = build_default_container().supply_chain_service
    winner = select_supplier(service.supplier_catalog.list_candidates("TEE-RD-S")).selected
    winner = replace(winner, unit_price=Money(cents, "CNY"))
    review = service.preview_purchase("TEE-RD-S", winner, 1, 1, Role.BUYER)
    assert review.total.cents == cents and review.reference_total.cents == 100 * cents
    assert review.projected_policy.risk_level.value == risk
    expected = ("采购经理", "财务", "负责人") if risk == "high" else ("采购经理",)
    assert review.projected_policy.required_approvers == expected
    assert not service.control_plane.ledger.query()


def test_acc_012_stops_are_read_only_and_never_offer_an_order(page: AppTest) -> None:
    with WorkbenchApiClient(None) as client:
        client.login("ops_demo", "ops_demo-demo")
        for case in load_stop_cases():
            page.selectbox(key="stock_case").select(case.id).run()
            assert not page.error and not page.exception
            assert any(option(case.stop_reason.value) in w.value for w in page.warning)
            assert all(b.label != "带入采购表单" for b in page.button)
            assert not page.metric
            (item,) = client.stock_overview(case.id)
            assert item.stop_reason == case.stop_reason.value
            assert item.draft_policy is None and item.suppliers is None
        assert client.stock_overview()[0].suppliers.selected.supplier_id == "SUP-B"
        assert not client.supply_chain_audit_dashboard()["records"]


def test_v2_clarification_and_assumption_evidence(page: AppTest) -> None:
    page.segmented_control(key="stock_mode").set_value("预算方案规划（V2）").run()
    page.text_area(key="purchase_goal").input("未来30天 预算10万 高利润")
    _click(page, "生成采购方案")
    assert "请确认预算币种" in page.info[0].value and "请确认利润指标" in page.info[0].value
    page.selectbox(key="purchase_currency").select("CNY")
    page.selectbox(key="purchase_metric").select("unit_contribution_margin")
    _click(page, "生成采购方案")
    assert page.session_state["purchase_preview"]["status"] == "planned"
    for scenario, expected, marker in (
        ("sales_spike_promo", "post_promo_reversion", "已核实 · 促销即将结束"),
        ("sales_spike_unverified", "recent_continuation", "原因尚未核实"),
    ):
        _click(page, "调整条件")
        page.selectbox(key="purchase_scenario").select(scenario).run()
        _click(page, "填入场景示例")
        assert "20万元" in page.text_area(key="purchase_goal").value
        _click(page, "生成采购方案")
        result = page.session_state["purchase_preview"]
        assert result["executed_orders"] == 0
        assert result["recommended_plan_id"].endswith(expected)
        assert any(marker in row.value for row in page.text)


def test_v2_conflicts_and_missing_data_do_not_generate_false_success(page: AppTest) -> None:
    page.segmented_control(key="stock_mode").set_value("预算方案规划（V2）").run()
    for scenario, status, warning in (
        ("constraint_conflict_infeasible", "infeasible", "没有可行采购方案"),
        ("missing_data_all", "incomplete_data", "请补充交期"),
        ("constraint_conflict_replan", "planned", "采购缺口"),
    ):
        page.selectbox(key="purchase_scenario").select(scenario).run()
        _click(page, "填入场景示例")
        _click(page, "生成采购方案")
        result = page.session_state["purchase_preview"]
        assert result["status"] == status and result["executed_orders"] == 0
        assert any(warning in w.value for w in page.warning)
        if status != "planned":
            assert page.session_state["jc_events"][0][1] != "已完成采购规划"
            assert not any(b.label == "导出方案" for b in page.get("download_button"))
        else:
            assert result["plans"][0]["total_cost"]["cents"] == 5_950_000
            assert any("重新规划 1 次并通过校验" in c.value for c in page.caption)


def test_stock_failure_never_substitutes_a_draft_for_a_read_only_calculation(page: AppTest):
    with (
        patch.object(WorkbenchApiClient, "stock_overview", return_value=[]),
        patch.object(WorkbenchApiClient, "supply_chain_run") as run,
        patch.object(WorkbenchApiClient, "supply_chain_replenish") as draft,
    ):
        page.run()
        assert page.sidebar.radio[1].value == "补货计划"
        assert not page.main.radio
        assert "提交补货草稿" not in {b.label for b in page.button}
        assert any("暂无可用的库存快照" in i.value for i in page.info)
        page.sidebar.radio[1].set_value("采购作业").run()
        page.segmented_control(key="supply_ops_selection").set_value("补货草稿").run()
        assert [b.label for b in page.form_submit_button] == ["提交补货草稿"]
        _click(page, "提交补货草稿")
        assert any("请填写商品编号" in w.value for w in page.warning)
        draft.assert_not_called()
        draft.return_value = {
            "sku": "TEE-RD-S",
            "as_of": "2026-01-15",
            "stop_reason": None,
            "net_gap": "51",
            "suggested_qty": 72,
            "requires_approval": True,
        }
        page.text_input(key="replenish_sku").input("TEE-RD-S")
        _click(page, "提交补货草稿")
        assert any(
            "72" in html.proto.body and "建议补货量" in html.proto.body for html in page.get("html")
        )
        page.sidebar.radio[1].set_value("补货计划").run()
        draft.assert_called_once_with("TEE-RD-S")
        run.assert_not_called()


def test_message_center_routes_assigned_work_to_the_inbox_without_deciding(page: AppTest):
    ticket = _client(page).supply_chain_run(idempotency_key="message-center-review")["approval_id"]
    with patch.object(WorkbenchApiClient, "approve_or_reject") as approve:
        page.button(key="jc_bell").click().run()
        assert page.session_state["jc_space"] == "消息中心"
        assert any("1 项采购等待你审批" in part.value for part in page.text)
        _click(page, "查看采购待办")
        assert page.sidebar.radio[1].value == "采购审批"
        assert page.button(key="approve-" + ticket)
        assert page.button(key="reject-" + ticket)
        approve.assert_not_called()


@pytest.mark.parametrize(
    ("grant", "inventory", "budget", "approval"),
    [
        ("supply_chain:view", True, False, False),
        ("supply_chain:plan", False, True, False),
        ("supply_chain:buy", False, False, False),
        ("approval:decide", False, False, True),
    ],
)
def test_supply_single_grant_isolation(grant, inventory, budget, approval):
    client = Mock()
    with (
        patch.object(view_supply, "active_section", side_effect=["补货计划", "采购审批"]),
        patch.object(view_supply, "st") as ui,
        patch.object(view_supply, "_plan") as preview,
        patch.object(view_supply, "_procurement_v2") as compare,
        patch.object(view_supply, "_approvals") as inbox,
    ):
        view_supply.supply(client, {grant})
        view_supply.supply(client, {grant})
        assert preview.called == inventory
        assert compare.called == budget
        assert inbox.called == approval
        if inventory:
            preview.assert_called_once_with(client, False)
        ui.segmented_control.assert_not_called()


def test_stock_mode_deselection_preserves_read_only_preview(page: AppTest) -> None:
    switch = page.segmented_control(key="stock_mode")
    assert switch.options == ["单品库存补货", "预算方案规划（V2）"]
    with patch.object(WorkbenchApiClient, "supply_chain_replenish") as draft:
        switch.set_value(None).run()
        assert not page.exception
        assert page.selectbox(key="stock_sku").value
        draft.assert_not_called()


def test_explanation_shows_run_and_formats_money(page: AppTest) -> None:
    page.sidebar.radio[1].set_value("采购分析").run()
    next(t for t in page.text_input if t.label == "解释运行编号").input("run-1")
    result = {
        "sku": "TEE-RD-S",
        "subject_type": "run_checkpoint",
        "summary": "等待审批",
        "grounded_facts": ["TEE-RD-S", "run-1", "等待审批"],
        "total": {"currency": "CNY", "cents": 123456},
    }
    with patch.object(WorkbenchApiClient, "supply_chain_explain", return_value=result) as explain:
        _click(page, "决策解释")
        explain.assert_called_once_with("run-1")
    assert any(item.value == "run-1" for item in page.code)
    assert any("CNY 1,234.56" in item.proto.body for item in page.get("html"))
