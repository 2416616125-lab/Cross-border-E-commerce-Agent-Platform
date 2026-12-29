from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from jun_commerce.domain.shared.evidence import Confidence
from jun_commerce.domain.shared.money import Money, format_percentage, safe_ratio

from .models import (
    AfterSalesFourNumbers,
    AfterSalesMetric,
    ReturnRateResult,
    RMARecord,
    RMAStage,
    _integer,
)


def validate_rma_transition(current: RMAStage, target: RMAStage) -> None:
    stages = list(RMAStage)
    if (
        not isinstance(current, RMAStage)
        or not isinstance(target, RMAStage)
        or stages.index(target) != stages.index(current) + 1
    ):
        raise ValueError("RMA 只能顺序进入下一阶段")


def next_rma_snapshot(
    record: RMARecord,
    target: RMAStage,
    *,
    received_qty: int = 0,
    inspection_record: str = "",
    restock_qty: int = 0,
    refund_receipt: Money | None = None,
    ticket_closed: bool = False,
) -> RMARecord:
    """Derive the next snapshot without writing to inventory, orders or payments."""
    validate_rma_transition(record.stage, target)
    if target is RMAStage.RECEIVED:
        if not 0 < received_qty <= record.requested_qty:
            raise ValueError("实收件数必须大于零且不超过申请件数。")
        return replace(record, stage=target, received_qty=received_qty)
    if target is RMAStage.INSPECTED:
        if not inspection_record.strip():
            raise ValueError("请填写检验记录。")
        return replace(record, stage=target, inspection_record=inspection_record.strip())
    if target is RMAStage.DISPOSED:
        if not record.inspection_record.strip():
            raise ValueError("缺少检验记录，无法登记处置。")
        if not 0 <= restock_qty <= record.received_qty:
            raise ValueError("回补件数不能超过实收件数。")
        if refund_receipt is not None and refund_receipt.cents <= 0:
            raise ValueError("有退款回执时，请填写大于零的实际退款金额。")
        return replace(
            record,
            stage=target,
            restock_qty=restock_qty,
            refund_amount=refund_receipt,
            refund_executed=refund_receipt is not None,
            ticket_closed=ticket_closed,
        )
    return replace(record, stage=target)


def summarize_after_sales_four_numbers(records: Sequence[RMARecord]) -> AfterSalesFourNumbers:
    """输入为每张申请的当前快照。"""
    refund = None
    for record in records:
        if record.refund_executed and record.refund_amount is not None:
            refund = record.refund_amount if refund is None else refund + record.refund_amount
    missing = sum(r.refund_executed and r.refund_amount is None for r in records)
    basis = "已执行退款回执"
    if missing:
        basis += f"（{missing} 条记录缺失退款金额，总额不完整）"
    received = sum(r.received_qty for r in records)
    closed = sum(1 for r in records if r.ticket_closed)
    metrics = (
        AfterSalesMetric("退货申请数", len(records), "RMA 申请单", "不代表已收到退货"),
        AfterSalesMetric("实收退货件数", received, "仓库实收件数", "不代表检验合格或已回补库存"),
        AfterSalesMetric("退款金额", refund, basis, "不代表退货件数，也不代表库存回补"),
        AfterSalesMetric(
            "关闭工单数", closed, "工单关闭标记", "不代表客户必然满意，也不代表已退款"
        ),
    )
    return AfterSalesFourNumbers(
        len(records),
        received,
        refund,
        closed,
        metrics,
        missing_refund_amount_count=missing,
        refund_total_incomplete=missing > 0,
    )


def compute_return_rate(
    label: str,
    returned_qty: int,
    fulfilled_qty: int | None,
    *,
    window_label: str = "",
    min_fulfilled_sample: int = 30,
    observation_mature: bool = True,
    returned_window: str | None = None,
    fulfilled_window: str | None = None,
) -> ReturnRateResult:
    _integer(returned_qty)
    _integer(min_fulfilled_sample, 1)
    returned = (returned_window or "").strip()
    fulfilled = (fulfilled_window or "").strip()
    if returned and fulfilled and returned != fulfilled:
        raise ValueError("退货与履约口径窗口不一致")
    rate = None
    warning = None
    confidence = Confidence.LOW
    if fulfilled_qty is not None:
        _integer(fulfilled_qty, None)
        if fulfilled_qty > 0:
            rate = safe_ratio(returned_qty, fulfilled_qty)
            if fulfilled_qty < min_fulfilled_sample:
                warning = "履约样本不足，不能据此认定质量问题"
            else:
                confidence = Confidence.HIGH
    if not observation_mature:
        confidence = Confidence.LOW
        notice = "观察期尚未成熟，暂不作质量问题定性"
        warning = f"{warning}；{notice}" if warning else notice
    return ReturnRateResult(
        label,
        returned_qty,
        fulfilled_qty,
        rate,
        format_percentage(rate) or "未知",
        confidence,
        low_sample_warning=warning,
        window_label=window_label,
    )
