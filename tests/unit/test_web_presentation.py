"""Request conversion and business-only result projections for the workbench."""

from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from jun_commerce.interfaces.api import schemas as s
from jun_commerce.interfaces.web import charts, operations, presentation, results, view_operations
from jun_commerce.interfaces.web.view_research import _tool_details


def test_nested_editor_preserves_cents_zero_and_enum() -> None:
    columns = {
        "amount.cents": {"type": "integer"},
        "amount.currency": {"type": "string"},
        "status": {"enum": ["included", "excluded"]},
        "verified": {"type": "boolean"},
    }
    rows = operations._rows(
        [
            {
                "amount.cents": "9007199254740993",
                "amount.currency": "USD",
                "verified": "否",
                "status": "已计入",
            },
            {"amount.cents": "0", "amount.currency": "CNY"},
            {"amount.cents": ""},
        ],
        columns,
    )
    assert rows == [
        {
            "amount": {"cents": 9007199254740993, "currency": "USD"},
            "verified": False,
            "status": "included",
        },
        {"amount": {"cents": 0, "currency": "CNY"}},
    ]
    with pytest.raises(ValueError):
        operations._rows([{"amount.cents": "12.34"}], columns)


def test_unknown_fulfillment_is_distinct_from_zero_and_duplicates() -> None:
    fields = s.ApparelSizingRequest.model_json_schema()
    values = operations._read({"fulfilled_qty": lambda: None, "returned_qty": lambda: 0}, fields)
    assert values == {"fulfilled_qty": None, "returned_qty": 0}
    absent = {"group_name": "S"}
    assert operations._pairs([absent], nullable=True) == {"S": None}
    with pytest.raises(ValueError):
        operations._pairs([absent], nullable=False)
    with pytest.raises(ValueError):
        operations._pairs([absent, {"group_name": "S", "group_value": 0}], nullable=True)


def test_operation_validates_before_single_dispatch() -> None:
    send = MagicMock(return_value={"sku_keys": ["A", "B"]})
    with patch.object(operations, "st") as ui, patch.object(operations, "show_result") as render:
        ui.text_area.return_value = "A\n B\n"
        ui.form_submit_button.return_value = False
        operations.operation("汇总", s.MultiSkuProfitRequest, send)
        send.assert_not_called()
        ui.form_submit_button.return_value = True
        ui.text_area.return_value = " \n "
        operations.operation("汇总", s.MultiSkuProfitRequest, send)
        send.assert_not_called()
        ui.error.assert_called_once()
        render.assert_not_called()
        ui.text_area.return_value = "A\n B\n"
        operations.operation("汇总", s.MultiSkuProfitRequest, send)
        send.assert_called_once_with(order_nos=["A", "B"])
        render.assert_called_once_with("汇总", send.return_value)


def test_acc_027_profit_uses_currency_and_missing_values() -> None:
    ui = MagicMock()
    _tool_details(
        ui,
        {
            "selling_price": {"cents": 1234, "currency": "USD"},
            "net_profit": {"cents": 0, "currency": "USD"},
            "storage_fee": None,
        },
    )
    ui.subheader.assert_called_once_with("扣费范围表", anchor=False)
    amounts = {r["项目"]: r["金额"] for r in ui.dataframe.call_args.args[0]}
    assert amounts["售价"] == "USD 12.34" and amounts["净利润"] == "USD 0.00"
    assert amounts["仓储费"] == "—"
    assert results.display("status", "pending_approval") == "等待审批"
    assert results.display("note", "pending_approval") == "pending_approval"


def test_single_tool_category_and_review_have_readable_evidence() -> None:
    ui = MagicMock()
    node = {"name": "商品", "level": 1, "bsr_baseline": 12, "estimated_size": 200}
    _tool_details(ui, {"nodes": [{**node, "children": [{**node, "name": "子类", "level": 2}]}]})
    assert [row["类目"] for row in ui.dataframe.call_args.args[0]] == ["商品", "子类"]
    _tool_details(ui, {"analysis": {"pain_points": ["尺寸不符"]}})
    assert ui.dataframe.call_args.args[0] == [{"指标": "主要问题", "结果": "尺寸不符"}]
    ui.json.assert_not_called()


@pytest.mark.parametrize(
    ("cents", "expected"),
    [
        (123456, "USD 1,234.56"),
        (0, "USD 0.00"),
        (Decimal("-125"), "USD -1.25"),
        ("9007199254740993", "USD 90,071,992,547,409.93"),
        (None, "未提供"),
        (True, "未提供"),
        ("invalid", "未提供"),
    ],
)
def test_money_display(cents: object, expected: str) -> None:
    assert results.display("amount", {"cents": cents, "currency": "USD"}) == expected


def test_workbench_markup_and_motion() -> None:
    tag = presentation.status_tag("<充足>", "ok")
    assert tag == '<span class="jc-tag ok">&lt;充足&gt;</span>'
    assert 'class="jc-tag &quot;"' in presentation.status_tag("标签", '"')
    assert presentation.skeleton().count('class="jc-skeleton-line"') == 3
    assert "jc-skeleton-line" not in presentation.skeleton(0)
    css = Path(presentation.__file__).with_name("workbench.css").read_text(encoding="utf-8")
    assert ".jc-tag.ok" in css and "--jc-ease" in css
    assert "prefers-reduced-motion: reduce" in css
    assert "prefers-reduced-motion: no-preference" in css


def test_pager_clamps_after_filter_and_handles_empty_rows() -> None:
    with patch.object(presentation, "st") as ui:
        ui.session_state = {"stock_page": -1}
        ui.selectbox.return_value = 2
        assert presentation.paginate(range(5), key="stock", sizes=(2, 4)) == ([0, 1], 1, 3)
        next_button = ui.button.call_args.kwargs
        next_button["on_click"](*next_button["args"])
        assert presentation.paginate(range(5), key="stock", sizes=(2, 4)) == ([2, 3], 2, 3)
        ui.session_state["stock_page"] = 99
        assert presentation.paginate(range(5), key="stock", sizes=(2, 4)) == ([4], 3, 3)
        assert ui.button.call_args.kwargs["disabled"]
        assert presentation.paginate([], key="stock", sizes=(2, 4)) == ([], 1, 1)
        assert ui.session_state["stock_page"] == 1


def test_inventory_comparison_requires_complete_unblocked_quantities() -> None:
    row = dict(sku="A", on_hand=0, fba=10, reserved=2, unavailable=3, in_transit=4)
    invalid = [
        {**row, "fba": None},
        {**row, "stop_reason": "budget_conflict"},
        {**row, "status": "stopped"},
        {"sku": "B"},
    ]
    assert not charts.build_inventory_comparison_chart([]).data
    assert not charts.build_inventory_comparison_chart(invalid).data
    preview = s.StockPreview.model_construct(**{**row, "sku": "C"})
    fig = charts.build_inventory_comparison_chart([row, *invalid, preview])
    assert [trace.name for trace in fig.data] == ["A", "C"]
    for trace in fig.data:
        assert trace.type == "scatterpolar"
        assert list(trace.r) == [0, 10, 2, 3, 4]
        assert list(trace.theta) == ["本地可售", "平台可售", "预留库存", "不可用库存", "确认在途"]
        assert "%{theta}: %{r:,} 件" in trace.hovertemplate


def test_save_confirmation_toasts_once_without_placeholder() -> None:
    with patch.object(view_operations, "st") as ui, patch.object(presentation, "st", ui):
        ui.session_state = {"plan_notice": "已保存"}
        view_operations.notice("plan")
        view_operations.notice("plan")
        ui.toast.assert_called_once_with("已保存", icon=":material/check_circle:")
        ui.empty.assert_not_called()
