"""Request conversion and business-only result projections for the workbench."""

from unittest.mock import MagicMock, patch

import pytest

from jun_commerce.interfaces.api import schemas as s
from jun_commerce.interfaces.web import operations, results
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
