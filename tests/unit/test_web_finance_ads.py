"""Read-only financial evidence and advertising workflows in the offline workbench."""

import json
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from jun_commerce.interfaces.web import app
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.presentation import ADS, PROFIT


@pytest.fixture
def page(monkeypatch: pytest.MonkeyPatch) -> Iterator[AppTest]:
    app.st.cache_resource.clear()
    monkeypatch.setenv("JUN_COMMERCE_WEB_MODE", "offline")
    monkeypatch.delenv("JUN_COMMERCE_WEB_API_URL", raising=False)
    try:
        workbench = AppTest.from_file(app.__file__, default_timeout=10).run()
        workbench.text_input[0].input("ops_demo")
        workbench.text_input[1].input("ops_demo-demo")
        submit(workbench, "登录")
        yield workbench
    finally:
        app.st.cache_resource.clear()


def submit(page: AppTest, label: str) -> None:
    next(b for b in page.form_submit_button if b.label == label).click().run()
    assert not page.exception and not page.error


def rendered(page: AppTest) -> str:
    return " ".join(
        [el.proto.body for el in page.get("html")]
        + [el.value for el in (*page.text, *page.warning, *page.caption)]
    )


def _bridge_values(page: AppTest, label: str) -> list[str]:
    marker = f"<span>{label}</span><strong"
    return [
        cell.split(">", 1)[1].split("</strong>", 1)[0]
        for el in page.get("html")
        if "<span>净销售</span>" in el.proto.body and "<span>成本与扣费</span>" in el.proto.body
        for cell in el.proto.body.split(marker)[1:]
    ]


def test_acc_027_to_030_and_040_041_order_and_multi_sku(page: AppTest) -> None:
    page.sidebar.radio[0].set_value(PROFIT).run()
    page.selectbox(key="profit_store").select("US").run()
    page.text_input(key="profit_orders").input("P1").run()
    assert "1400.00 CNY ÷ 7 = 200.00 USD" in rendered(page)
    assert "580.00" in rendered(page)
    assert any(code.value == "P1" for code in page.code)
    for order, hint in [("P2", "215.38 USD"), ("P3", "缺少历史汇率"), ("P4", "广告费用")]:
        page.text_input(key="profit_orders").input(order).run()
        assert hint in rendered(page)
        if order in ("P3", "P4"):
            assert _bridge_values(page, "贡献利润") == ["N/A"]
            assert _bridge_values(page, "贡献率") == ["N/A"]
    page.text_input(key="profit_orders").input("unknown").run()
    assert not _bridge_values(page, "贡献率") and "未匹配" in rendered(page)
    page.text_input(key="profit_orders").input("").run()
    page.multiselect(key="profit_skus").set_value(["SKU-A", "SKU-B"]).run()
    assert "82.73%" in rendered(page)
    page.multiselect(key="profit_skus").set_value([]).run()
    page.text_input(key="profit_orders").input("P1，P4").run()
    assert "待补订单 P4" in rendered(page) and "82.73%" not in rendered(page)


def test_acc_031_041_tracing_and_unknown_signs(page: AppTest) -> None:
    page.sidebar.radio[0].set_value(PROFIT).run()
    page.sidebar.radio[1].set_value("结算对账").run()
    assert page.segmented_control(key="bill_view").value == "账单与回款"
    assert not page.main.radio
    page.selectbox(key="settle_store").select("S1").run()
    assert "a1、a2" in rendered(page)
    page.segmented_control(key="bill_view").set_value("差异跟进与预审").run()
    assert "orders/e4" in rendered(page)
    for store, hint in [
        ("S2", "适用费率版本缺失"),
        ("S3", "多扣 10,000"),
        ("S4", "方向待确认"),
    ]:
        page.selectbox(key="settle_store").select(store).run()
        assert hint in rendered(page)
    assert "收扣方向待确认" in rendered(page) and "平台流水 a2" not in rendered(page)
    assert "争议预审" not in [b.label for b in page.form_submit_button]
    next(w for w in page.text_input if w.label == "订单、单据或原因").input("no-such-order").run()
    assert page.info and "保存跟进" not in [b.label for b in page.form_submit_button]
    next(b for b in page.button if b.label == "重置筛选").click().run()
    assert next(w for w in page.text_input if w.label == "订单、单据或原因").value == ""
    assert any(w.label == "核对差异" for w in page.selectbox)


def test_refund_evidence_and_month_end_example(page: AppTest) -> None:
    page.sidebar.radio[0].set_value(PROFIT).run()
    page.selectbox(key="profit_store").select("US").run()
    page.text_input(key="profit_orders").input("P1").run()
    submit(page, "核验成本回转依据")
    assert "仅退款" in rendered(page)
    next(s for s in page.selectbox if s.label == "退款处置").select("damaged")
    submit(page, "核验成本回转依据")
    assert "待补充检验记录编号" in rendered(page)
    submit(page, "试算")
    assert "250.00" in rendered(page) and _bridge_values(page, "贡献利润")[0] == "300.00"
    page.sidebar.radio[1].set_value("结算对账").run()
    assert page.segmented_control(key="bill_view").value == "账单与回款"
    assert not page.main.radio
    page.segmented_control(key="bill_view").set_value("月末复核锁定").run()
    next(t for t in page.text_input if t.label == "调整凭证编号").input("REF-12")
    next(t for t in page.text_input if t.label == "调整依据").input("补扣履约费")
    next(t for t in page.number_input if "对利润" in t.label).set_value(-3.5)
    submit(page, "预览整月调整")
    assert "REF-12" in rendered(page)
    _continue(page, "确认保存此版本")
    assert "REF-12" in rendered(page) and "补扣履约费" in rendered(page)


def test_reconciliation_and_refund_permission_and_read_only() -> None:
    with WorkbenchApiClient(None) as client:
        for user in ["buyer_demo", "ops_demo"]:
            client.login(user, user + "-demo")
            for call, body in [
                (
                    client.profit_reconcile,
                    {"period": "2026-01", "store_id": "S1", "as_of": "2026-01-31"},
                ),
                (client.profit_refund_evidence, {"order_no": "P1", "refund_type": "refund_only"}),
            ]:
                if user == "buyer_demo":
                    with pytest.raises(httpx.HTTPStatusError) as exc:
                        call(**body)
                    assert exc.value.response.status_code == 403
                else:
                    assert call(**body)
                    assert client.supply_chain_audit_dashboard()["total_count"] == 0
            client.logout()


def test_fr_061_funnel_preserves_scope_through_drilldown_and_diagnosis(page: AppTest) -> None:
    page.sidebar.radio[0].set_value(ADS).run()
    page.selectbox(key="ad_store").select("drilldown_anomaly_case").run()
    assert "10000" in rendered(page)
    next(s for s in page.selectbox if s.label == "广告活动").select("campaign-A")
    next(s for s in page.selectbox if s.label == "商品").select("SKU-A")
    day = date(2026, 1, 2)
    next(d for d in page.date_input if d.label == "业务期间").set_value((day, day)).run()
    assert "4000" in rendered(page) and "campaign-A" in rendered(page)
    assert next(s for s in page.selectbox if s.label == "币种与归因").value == ("USD", 7)
    assert "导出广告位" in [el.label for el in page.get("download_button")]
    next(s for s in page.selectbox if s.label == "商品").select("SKU-B").run()
    assert "4000" not in rendered(page) and "SKU-B" in rendered(page)
    next(s for s in page.selectbox if s.label == "广告活动").select("campaign-B").run()
    assert "导出广告位" not in [el.label for el in page.get("download_button")]
    assert "创建优化任务" not in [b.label for b in page.form_submit_button]
    assert not page.error and not page.exception


def test_ads_weighting_warning_budget_and_stock_risk(page: AppTest) -> None:
    page.sidebar.radio[0].set_value(ADS).run()
    assert "1,292" in rendered(page) and "断货风险" in rendered(page)
    assert "品牌词" in rendered(page) and "广告位" in rendered(page)
    page.selectbox(key="ad_store").select("acc_034_weighted_vs_row_avg").run()
    assert "14.71%" in rendered(page) and "31.25%" in rendered(page)
    page.selectbox(key="ad_store").select("fr_071_low_sample_zero_orders").run()
    assert "样本不足" in rendered(page)
    submit(page, "创建优化任务")
    assert any("仅支持排查" in item.value for item in page.info)
    assert "提交审批" not in [b.label for b in page.form_submit_button]


def test_search_term_review_can_be_handed_off_with_its_evidence(page, tmp_path, monkeypatch):
    shop = json.loads(Path("data/golden/operations.json").read_text())["stores"][0]
    shop["access"] = ["ops_demo"]
    shop["search_policy"] = dict(
        source="示例政策",
        policy_version="ad-v5",
        competitor_trademarks=["jun"],
        prohibited_phrases=["white tee"],
        incompatible_attributes_by_sku={"TEE-WH-M": ["tee"]},
    )
    path = tmp_path / "shop.json"
    path.write_text(json.dumps({"stores": [shop]}))
    monkeypatch.setenv("JUN_COMMERCE_OPERATIONS_FILE", str(path))
    page.sidebar.radio[0].set_value(ADS).run()
    screen = rendered(page)
    assert "搜索词合规审核" in screen and "1 个需人工复核" in screen
    assert "导出搜索词审核意见" in [el.label for el in page.get("download_button")]
    assert "继续监测" in screen
    assert "竞品商标「jun」" in screen and "禁限用表述「white tee」" in screen
    assert "商品适配疑点「tee」" in screen and "示例政策" in screen
    next(w for w in page.selectbox if w.label == "跟进对象").select("jun white tee").run()
    assert "人工复核" in next(w for w in page.text_input if w.label == "跟进目标").value
    submit(page, "创建优化任务")
    assert page.sidebar.radio[1].value == "优化跟进"
    assert "分派时的搜索词审核依据" in rendered(page) and "ad-v5" in rendered(page)
    assert "竞品商标「jun」" in rendered(page)
    shop.pop("search_policy")
    path.write_text(json.dumps({"stores": [shop]}))
    page.sidebar.radio[1].set_value("投放分析").run()
    assert "转人工审核" in rendered(page) and "无适用规则" in rendered(page)
    assert "2 个需人工复核" in rendered(page)


def _continue(page: AppTest, label: str) -> None:
    next(button for button in page.button if button.label == label).click().run()
    assert not page.error and not page.exception


def test_sku_lookup_manual_line_and_explanation(page: AppTest) -> None:
    page.sidebar.radio[0].set_value(PROFIT).run()
    page.selectbox(key="profit_store").select("US").run()
    page.multiselect(key="profit_skus").set_value(["SKU-1"]).run()
    assert "P1" in rendered(page) and "P3" in rendered(page)
    assert "暂不合计利润" in rendered(page)
    page.text_input(key="profit_orders").input("P1").run()
    assert "可复算事实" in rendered(page) and "待验证假设" in rendered(page)
    submit(page, "按明细试算")
    assert _bridge_values(page, "贡献率")[-1] == "35.29%"
    page.text_input(key="按明细试算-fx_source").input("")
    submit(page, "按明细试算")
    assert "缺少历史汇率" in rendered(page) and _bridge_values(page, "贡献率")[-1] == "N/A"
    assert _bridge_values(page, "贡献率")[0] == "35.29%"
    assert page.text_input(key="profit_orders").value == "P1"


def test_fee_handoff_uses_selected_transaction_without_sample_data(page: AppTest) -> None:
    page.sidebar.radio[0].set_value(PROFIT).run()
    page.sidebar.radio[1].set_value("结算对账").run()
    assert page.segmented_control(key="bill_view").value == "账单与回款"
    assert not page.main.radio
    page.segmented_control(key="bill_view").set_value("差异跟进与预审").run()
    page.selectbox(key="settle_store").select("S2").run()
    assert "平台流水 a2　·　预期 3.00　·　实际 6.00 USD" in rendered(page)
    assert next(t for t in page.text_input if t.label == "费率版本").value == "old"
    assert not next(t for t in page.text_input if t.label == "规格档").value
    assert "jc_events" not in page.session_state


def test_campaign_to_experiment_preserves_boundaries_and_previews(page: AppTest) -> None:
    page.sidebar.radio[0].set_value(ADS).run()
    next(s for s in page.selectbox if s.label == "广告活动").select("campaign-A").run()
    submit(page, "创建优化任务")
    assert "TEE-WH-M" in rendered(page) and "7 天归因" in rendered(page)
    assert "2026-12-08 至 2026-12-14" in rendered(page)
    assert next(c for c in page.number_input if "总预算" in c.label).value == 1292
    page.text_input(key="action_note").input("调低竞价")
    next(t for t in page.text_input if t.label == "停止条件").input("获客成本升高")
    next(t for t in page.text_input if t.label == "回退办法").input("恢复原值")
    submit(page, "预览方案")
    assert "尚未送审" in rendered(page)
    _continue(page, "查看投放证据")
    assert next(s for s in page.selectbox if s.label == "广告活动").value == "campaign-A"
    assert next(s for s in page.selectbox if s.label == "商品").value == "TEE-WH-M"
    page.sidebar.radio[1].set_value("优化跟进").run()
    assert "待处理" in rendered(page) and "待执行" not in rendered(page)


def test_one_profit_screen_handles_multiple_skus_and_order_lines(page):
    page.sidebar.radio[0].set_value(PROFIT).run()
    assert not page.exception
    assert page.sidebar.radio[1].options == ["利润核算", "结算对账"]
    assert not page.main.radio
    assert all(s in rendered(page) for s in ["演示数据", "1,900", "17.27%", "-600"])
    page.checkbox(key="inc_TEE-RD-S").uncheck().run()
    assert "-200" in rendered(page) and "-800" in rendered(page)
    page.text_input(key="profit_orders").input("US-1842").run()
    assert "-104" in rendered(page)
    assert "RMA-1842" in rendered(page)
    page.text_input(key="profit_orders").input("US-1916").run()
    assert "退款处置" not in [w.label for w in page.selectbox]
    assert "RMA-1842" not in rendered(page)
    page.text_input(key="profit_orders").input("none").run()
    assert not page.exception and not _bridge_values(page, "贡献率") and page.info


def test_operator_sees_pending_settlement_evidence_and_can_assign_in_place(page):
    page.sidebar.radio[0].set_value(PROFIT).run()
    page.sidebar.radio[1].set_value("结算对账").run()
    assert page.segmented_control(key="bill_view").value == "账单与回款"
    assert not page.main.radio
    page.segmented_control(key="bill_view").set_value("差异跟进与预审").run()
    assert not page.exception and not page.error
    assert all(v in rendered(page) for v in ["9,260", "9,140", "120", "P-82", "A-82"])
    page.text_input(key="bill_note").input("核对仓储费")
    submit(page, "保存跟进")
    assert "核对仓储费" in rendered(page)
    assert "跟进中" in rendered(page)
    page.selectbox(key="settle_store").select("S4").run()
    assert "待确认" in rendered(page) and "P-82" not in rendered(page)


def test_ad_anomaly_and_task_keep_the_same_campaign(page):
    page.sidebar.radio[0].set_value(ADS).run()
    assert page.sidebar.radio[1].options == ["投放分析", "优化跟进"]
    assert not page.main.radio and not page.exception
    assert all(
        s in rendered(page) for s in ("campaign-A", "50.00%", "34.00%", "75.00%", "5.0 天", "15 天")
    )
    submit(page, "创建优化任务")
    assert page.sidebar.radio[1].value == "优化跟进"
    assert "campaign-A" in rendered(page) and "TEE-WH-M" in rendered(page)
    chosen = next(w for w in page.selectbox if w.label == "查看任务").value
    assert {chosen, "campaign-A"} <= {code.value for code in page.code}
    page.text_input(key="action_note").input("降低竞价 10%")
    next(t for t in page.text_input if t.label == "停止条件").input("获客成本超过上限")
    next(t for t in page.text_input if t.label == "回退办法").input("恢复原出价")
    submit(page, "预览方案")
    assert "尚未送审" in rendered(page)
    submit(page, "提交审批")
    assert "待审批" in rendered(page)
    page.text_input(key="op_decision").input("核对通过")
    submit(page, "批准")
    assert "待执行" in rendered(page)


def test_owner_can_read_evidence_without_workflow_controls(page):
    page.button(key="jc_logout").click().run()
    page.text_input[0].input("owner_demo")
    page.text_input[1].input("owner_demo-demo")
    submit(page, "登录")
    assert not page.sidebar.radio
    assert all(
        x in rendered(page)
        for x in [
            "经营概览",
            "17.27%",
            "-4.73",
            "-600",
            "-900",
            "-800",
            "US-1842",
            "75.00%",
            "已收回",
            "9,140",
            "P-82",
        ]
    )
    assert not page.form_submit_button
    assert not [b for b in page.button if b.label in {"创建优化任务", "保存跟进", "查看商品利润"}]
    page.selectbox(key="mg_sku").select("TEE-RD-S").run()
    assert "US-1842" not in rendered(page) and "campaign-B" in rendered(page)
    page.button(key="jc_notifications").click().run()
    page.button(key="jc_analysis").click().run()
    assert "经营概览" in rendered(page) and not page.exception


def test_home_issues_and_analysis_keep_filters_across_navigation(page):
    assert "已授权 5 个业务模块" not in rendered(page)
    page.button(key="op_home_loss_0").click().run()
    assert page.sidebar.radio[1].value == "利润核算"
    assert page.selectbox(key="profit_filter").value == "loss"
    assert "TEE-WH-M" in rendered(page)
    page.button(key="jc_home").click().run()
    page.button(key="op_home_spend_0").click().run()
    assert page.sidebar.radio[1].value == "投放分析"
    assert next(w for w in page.selectbox if w.label == "广告活动").value == "campaign-A"
    page.button(key="jc_analysis").click().run()
    assert page.radio(key="jc_analysis_task").value == "经营概览"
    assert "1,900" in rendered(page)
    next(b for b in page.button if b.label == "查看商品利润").click().run()
    assert page.multiselect(key="profit_skus").value == ["TEE-WH-M"] and not page.exception


def test_bill_and_order_navigation_return_to_same_filters(page):
    page.sidebar.radio[0].set_value(PROFIT).run()
    page.sidebar.radio[1].set_value("结算对账").run()
    assert page.segmented_control(key="bill_view").value == "账单与回款"
    assert not page.main.radio
    page.segmented_control(key="bill_view").set_value("差异跟进与预审").run()
    field = next(t for t in page.text_input if t.label == "订单、单据或原因")
    field.input("US-1916").run()
    issue = next(w for w in page.selectbox if w.label == "核对差异").value
    _continue(page, "查看关联订单")
    assert page.text_input(key="profit_orders").value == "US-1916"
    assert "ST-1211" in rendered(page) and "TEE-RD-S" in rendered(page)
    _continue(page, "返回结算差异")
    assert page.sidebar.radio[1].value == "结算对账"
    assert page.segmented_control(key="bill_view").value == "差异跟进与预审"
    assert next(t for t in page.text_input if t.label == "订单、单据或原因").value == "US-1916"
    assert next(w for w in page.selectbox if w.label == "核对差异").value == issue
    assert not page.success


def test_mixed_order_search_never_hides_missing_orders(page):
    page.sidebar.radio[0].set_value(PROFIT).run()
    page.text_input(key="profit_orders").input("US-1842，nobody").run()
    assert "nobody" in rendered(page) and "未匹配" in rendered(page)
    assert not any(b.label == "试算" for b in page.form_submit_button)
    assert "导出所选商品" not in [b.label for b in page.get("download_button")]


def test_open_order_for_an_unchecked_product_does_not_change_the_selection(page):
    page.sidebar.radio[0].set_value(PROFIT).run()
    page.checkbox(key="inc_TEE-RD-S").uncheck().run()
    page.button(key="view_TEE-RD-S").click().run()
    assert not page.exception
    assert "红色 T 恤 · S · 订单明细" in rendered(page)
    assert "US-1916" in rendered(page)
    _continue(page, "返回商品列表")
    assert not page.checkbox(key="inc_TEE-RD-S").value
    assert page.checkbox(key="inc_TEE-WH-M").value
    assert "已选 1 / 2 款" in rendered(page)


def test_manager_can_distinguish_tasks_on_same_campaign(page):
    page.sidebar.radio[0].set_value(ADS).run()
    for goal in ("核实品牌词投放", "核实搜索词出价"):
        next(t for t in page.text_input if t.label == "跟进目标").input(goal)
        submit(page, "创建优化任务")
        page.sidebar.radio[1].set_value("投放分析").run()
    page.button(key="jc_analysis").click().run()
    assert "核实品牌词投放" in rendered(page) and "核实搜索词出价" in rendered(page)
    assert "跟进目标" in rendered(page)
    select = next(s for s in page.selectbox if s.label == "查看处理记录")
    assert len(select.options) == 2 and len(set(select.options)) == 2


def test_management_does_not_hide_spend_without_orders_or_matched_receipts(
    page, monkeypatch, tmp_path
):
    shop = json.loads(Path("data/golden/operations.json").read_text())["stores"][0]
    shop.update(orders=[], shared_fees=[], access=["ops_demo"])
    for batch in shop["batches"]:
        batch["actual"] = [v | {"record_id": "B-" + v["record_id"]} for v in batch["expected"]]
    path = tmp_path / "qa.json"
    path.write_text(json.dumps({"stores": [shop]}))
    monkeypatch.setenv("JUN_COMMERCE_OPERATIONS_FILE", str(path))
    page.button(key="jc_analysis").click().run()
    assert not page.exception and not page.error
    body = rendered(page)
    assert "campaign-A" in body and "campaign-B" in body
    assert "暂无对应订单" in body and "不能计算商品利润" in body
    assert shop["batches"][0]["bank"][0]["id"] in body
    assert not [b for b in page.button if b.label in {"查看商品利润", "核对这笔差异"}]


def test_ad_list_surfaces_inventory_and_a_revised_export_before_approval(
    page, monkeypatch, tmp_path
):
    shop = json.loads(Path("data/golden/operations.json").read_text())["stores"][0]
    shop["access"] = ["ops_demo"]
    path = tmp_path / "revised.json"
    path.write_text(json.dumps({"stores": [shop]}))
    monkeypatch.setenv("JUN_COMMERCE_OPERATIONS_FILE", str(path))
    page.sidebar.radio[0].set_value(ADS).run()
    assert "超保本线、断货风险" in rendered(page)
    submit(page, "创建优化任务")
    page.text_input(key="action_note").input("测试下调 5%")
    next(t for t in page.text_input if t.label == "停止条件").input("超预算")
    next(t for t in page.text_input if t.label == "回退办法").input("恢复原出价")
    submit(page, "提交审批")
    assert "拟改内容" in rendered(page) and "测试下调 5%" in rendered(page)
    assert not next(b for b in page.form_submit_button if b.label == "批准").disabled
    shop["plans"]["TEE-WH-M"].update(inventory=0, incoming=0, eta=None)
    path.write_text(json.dumps({"stores": [shop]}))
    page.run()
    assert not page.error and not page.exception
    assert any("送审依据" in w.value for w in page.warning)
    assert next(b for b in page.form_submit_button if b.label == "批准").disabled
    page.text_input(key="op_decision").input("到货待确认")
    submit(page, "驳回")
    assert "已驳回" in rendered(page)
    page.sidebar.radio[1].set_value("投放分析").run()
    assert any("无可售库存" in w.value for w in page.warning)
