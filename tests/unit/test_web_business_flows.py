"""Exercise the workbench through the same controls as a business user."""

from datetime import date
from unittest.mock import patch
from xml.etree import ElementTree

import pytest
from streamlit.testing.v1 import AppTest

from jun_commerce.interfaces.web import app
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.charts import RESEARCH_STAGE_NAMES
from jun_commerce.interfaces.web.presentation import RESEARCH, SUPPLY


def click(view, label):
    next(b for b in view.button if b.label == label and not b.disabled).click().run()
    assert not view.exception and not view.error


def markup(view):
    return " ".join(element.proto.body for element in view.get("html"))


@pytest.fixture
def view(monkeypatch):
    app.st.cache_resource.clear()
    monkeypatch.setenv("JUN_COMMERCE_WEB_MODE", "offline")
    monkeypatch.delenv("JUN_COMMERCE_WEB_API_URL", raising=False)
    page = AppTest.from_file(app.__file__, default_timeout=15).run()
    page.text_input[0].input("ops_demo")
    page.text_input[1].input("ops_demo-demo")
    click(page, "登录")
    yield page
    app.st.cache_resource.clear()


@pytest.mark.parametrize("stage", list(RESEARCH_STAGE_NAMES))
def test_single_research_tools_are_independent(view, stage):
    view.sidebar.radio[0].set_value(RESEARCH).run()
    view.sidebar.radio[1].set_value("单项调研").run()
    label = RESEARCH_STAGE_NAMES[stage] if stage != "profit" else "单品利润测算"
    assert not any(r.key == "jc_task" for r in view.main.radio)
    group = {
        "market_overview": "市场与趋势",
        "trend": "市场与趋势",
        "category": "市场与趋势",
        "competitor": "竞品与评论",
        "review": "竞品与评论",
        "keyword": "竞品与评论",
    }.get(stage, "利润与寻源")
    view.segmented_control[0].set_value(group).run()
    view.segmented_control[1].set_value(label).run()
    assert view.session_state["rs_tool"] == label
    with patch.object(WorkbenchApiClient, "research_pipeline_stream") as pipeline:
        if stage == "profit":
            click(view, "带入无线鼠标示例")
            click(view, "仅测算利润")
            assert view.session_state["rs_estimate"][2]["error"] is None
        else:
            if stage == "score":
                for field in view.number_input:
                    field.set_value(80)
            click(view, "开始" + label)
            task = view.session_state["research_session"].task
            assert task and task.done.wait(5) and not task.error and not task.storage_error
            assert task.chat.mode == "single_tool" and task.chat.intent == stage
            assert not task.chat.pipeline_stages and not task.has_report
            assert task.chat.tool_result and not task.chat.tool_result.get("error")
            view.run()
            assert not view.exception and not view.error
            assert view.sidebar.radio[1].value == "调研记录与报告"
            assert label in markup(view)
            click(view, "返回调研")
            assert view.segmented_control[1].value == label
            if stage == "score":
                assert [number.value for number in view.number_input] == [80] * 5
        pipeline.assert_not_called()


def test_smart_choice_to_manual_release_approvals_and_arrivals(view):
    view.sidebar.radio[0].set_value(SUPPLY).run()
    view.segmented_control(key="stock_mode").set_value("预算方案规划（V2）").run()
    next(x for x in view.text_area if x.label == "采购目标").input(
        "未来30天 预算10万元 高利润 单位贡献利润"
    )
    click(view, "生成采购方案")
    result = view.session_state["purchase_preview"]
    view.button(key="plan_pick_1").click().run()
    chosen = result["plans"][1]
    assert view.session_state["plan_choice"] == chosen["plan_id"]
    with patch.object(WorkbenchApiClient, "procurement_v2_plan") as replan:
        click(view, "提交采购计划")
        assert view.sidebar.radio[1].value == "采购作业"
        assert view.segmented_control(key="supply_ops_selection").value == "计划编制"
        assert "已提交" in markup(view)
        assert all(row["sku_key"] in markup(view) for row in chosen["lines"])
        plan_id = view.selectbox(key="selected_plans").value
        click(view, "前往采购执行")
        assert view.selectbox(key="selected_execute").value == plan_id
        assert next(b for b in view.button if b.label == "执行采购计划").disabled
        view.checkbox(key=f"check_{plan_id}_1").check().run()
        click(view, "执行采购计划")
        replan.assert_not_called()
    assert view.sidebar.radio[1].value == "采购作业"
    assert view.segmented_control(key="supply_ops_selection").value == "在途与到货"
    assert "待审批" in markup(view)
    click(view, "前往采购审批")
    for _ in range(2):
        click(view, "批准")
        assert "审批金额" in markup(view) and "预计到货" in markup(view)
        view.text_area[0].input("已核对单价")
        click(view, "确认批准")
    view.sidebar.radio[1].set_value("采购作业").run()
    view.segmented_control(key="supply_ops_selection").set_value("在途与到货").run()
    for _ in range(2):
        assert "待下单" in markup(view)
        view.checkbox[0].check().run()
        click(view, "确认下单至模拟 ERP")
        assert "待到货" in markup(view)
        next(d for d in view.date_input if d.label == "到货观察日").set_value(date(2027, 1, 1))
        view.checkbox[0].check().run()
        click(view, "更新到货跟踪")
    assert markup(view).count("已到货") >= 2
    view.sidebar.radio[1].set_value("采购分析").run()
    assert "采购经理" in markup(view) and "ERP 回执" in markup(view)
    assert "idempotency_key" not in markup(view)
    assert "原计划量" in markup(view)
    batch = next(s for s in view.selectbox if s.label == "查看决策的批次")
    batch.select_index(1).run()
    ref = next(field for field in view.text_input if field.label == "解释运行编号").value
    assert ref == next(s for s in view.selectbox if s.label == "查看决策的批次").value
    with patch.object(
        WorkbenchApiClient,
        "supply_chain_explain",
        autospec=True,
        side_effect=WorkbenchApiClient.supply_chain_explain,
    ) as explain:
        click(view, "决策解释")
        assert explain.call_args.args[1] == ref
    view.multiselect[0].set_value(["arrived"]).run()
    assert plan_id in markup(view)
    next(field for field in view.text_input if field.label.startswith("搜索计划")).input(
        "无此订单"
    ).run()
    assert plan_id not in markup(view)


def test_manual_plan_edit_supplier_and_sku_budget_guard(view):
    view.sidebar.radio[0].set_value(SUPPLY).run()
    view.sidebar.radio[1].set_value("采购作业").run()
    view.segmented_control(key="supply_ops_selection").set_value("计划编制").run()
    view.text_input[0].input("春季备货")
    view.multiselect[0].set_value(["store-A_T恤_白_M", "TEE-RD-S"]).run()
    view.number_input[0].set_value(999999).run()
    assert view.warning
    assert next(b for b in view.button if b.label == "提交采购计划").disabled
    view.number_input[0].set_value(240).run()
    click(view, "保存为草稿")
    assert "草稿" in markup(view)
    view.selectbox[1].select("SUP-A").run()
    click(view, "保存修改")
    assert "SUP-A" in markup(view)
    click(view, "提交采购计划")
    assert "已提交" in markup(view) and "SUP-A" in markup(view) and "TEE-RD-S" in markup(view)
    assert "执行采购计划" not in [b.label for b in view.button]


def test_smart_draft_preserves_quotes_and_closes_original_preview(view):
    view.sidebar.radio[0].set_value(SUPPLY).run()
    view.segmented_control(key="stock_mode").set_value("预算方案规划（V2）").run()
    click(view, "生成采购方案")
    click(view, "保存为草稿")
    assert view.sidebar.radio[1].value == "采购作业"
    assert view.segmented_control(key="supply_ops_selection").value == "计划编制"
    assert view.selectbox[1].disabled
    click(view, "提交采购计划")
    view.sidebar.radio[1].set_value("补货计划").run()
    view.segmented_control(key="stock_mode").set_value("预算方案规划（V2）").run()
    click(view, "查看已生成的采购计划")
    assert "已提交" in markup(view)


def test_manual_batches_and_low_supplier_minimum(view):
    view.sidebar.radio[0].set_value(SUPPLY).run()
    view.sidebar.radio[1].set_value("采购作业").run()
    view.segmented_control(key="supply_ops_selection").set_value("计划编制").run()
    view.text_input[0].input("分批补货")
    view.multiselect[0].set_value(["TEE-RD-S"]).run()
    view.number_input[0].set_value(72).run()
    click(view, "增加批次")
    assert any("合并数量" in w.value for w in view.warning)
    view.date_input[1].set_value(date(2027, 2, 2)).run()
    click(view, "保存为草稿")
    assert any("480.00" in w.value for w in view.warning)
    assert len(view.date_input) == 2
    click(view, "提交采购计划")
    click(view, "前往采购执行")
    assert any("原量 72 件" in w.value for w in view.warning)


def test_maintainer_filters_raw_actions_without_business_access(view):
    assert "动作账本" not in view.sidebar.radio[0].options
    click(view, "退出登录")
    view.text_input[0].input("maintainer")
    view.text_input[1].input("maintainer-demo")
    click(view, "登录")
    actions = [
        dict(
            action_type=kind,
            risk_level="low",
            decision="approval",
            record_id=str(i),
            object_ref="sku-" + str(i),
            idempotency_key="test" + str(i),
            created_at="2026-12-01T00:01:00Z",
        )
        for i, kind in enumerate(["draft", "ad_adjustment"])
    ]
    with patch.object(WorkbenchApiClient, "audit_ledger", return_value=actions):
        view.sidebar.radio[1].set_value("动作账本").run()
        assert not view.error and not view.exception
        assert len(view.dataframe[0].value) == 2
        view.multiselect[0].set_value(["ad_adjustment"]).run()
        assert view.dataframe[0].value["idempotency_key"].tolist() == ["test1"]
        view.date_input[0].set_value(date(2026, 12, 2)).run()
        assert not view.dataframe


def test_pending_po_displays_separate_coverage_and_rejection_allows_a_new_plan(view):
    view.sidebar.radio[0].set_value(SUPPLY).run()

    def calculate():
        view.sidebar.radio[1].set_value("补货计划").run()
        click(view, "计算补货计划")
        strip = next(
            h.proto.body
            for h in view.get("html")
            if 'class="jc-numbers"' in h.proto.body and "<span>建议补货量</span>" in h.proto.body
        )
        return {
            cell.findtext("span"): cell.findtext("strong") for cell in ElementTree.fromstring(strip)
        }

    assert calculate()["建议补货量"] == "240"
    click(view, "带入采购表单")
    click(view, "提交采购计划")
    old_id = view.selectbox(key="selected_plans").value
    click(view, "前往采购执行")
    view.checkbox(key=f"check_{old_id}_1").check().run()
    click(view, "执行采购计划")
    metrics = calculate()
    assert metrics["净缺口"] == "230" and metrics["建议补货量"] == "0"
    assert metrics["采购中"] == "240"
    assert "待审批 240 件" in " ".join(c.value for c in view.caption)
    assert "采购中" in markup(view)
    assert "带入采购表单" not in [b.label for b in view.button]
    view.sidebar.radio[1].set_value("采购作业").run()
    view.segmented_control(key="supply_ops_selection").set_value("待执行与撤回").run()
    assert not any(b.label in ("启动运行", "执行采购计划") for b in view.button)
    assert not any("运行恢复" in e.label for e in view.expander)
    view.sidebar.radio[1].set_value("采购作业").run()
    view.segmented_control(key="supply_ops_selection").set_value("计划编制").run()
    view.multiselect[0].set_value(["store-A_T恤_白_M"]).run()
    assert next(b for b in view.button if b.label == "提交采购计划").disabled
    assert not next(b for b in view.button if b.label == "保存为草稿").disabled
    assert any("采购中" in w.value for w in view.warning)
    view.sidebar.radio[1].set_value("采购审批").run()
    click(view, "驳回")
    view.text_area[0].input("重新议价")
    click(view, "确认驳回")
    assert calculate()["建议补货量"] == "240"
    click(view, "带入采购表单")
    assert view.number_input[0].value == 240
    click(view, "提交采购计划")
    selected = view.selectbox(key="selected_plans")
    assert len(selected.options) == 2 and selected.value != old_id
    assert any("已驳回" in label for label in selected.options)
