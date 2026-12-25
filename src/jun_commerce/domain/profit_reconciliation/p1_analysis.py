from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum

from jun_commerce.domain.shared import Money, format_percentage, safe_ratio

from .caliber_and_bridge import ExactMultiSkuSummary, profit_from_cents
from .models import DeductionScopeItem, MultiSkuProfitSummary, ProfitBridgeResult


class FeeDisputeStatus(str, Enum):  # noqa: UP042
    DISPUTE_READY = "dispute_ready"
    PENDING_VERIFICATION = "pending_verification"
    NO_DISCREPANCY = "no_discrepancy"


@dataclass(frozen=True)
class FeeDisputeInput:
    transaction_id: str
    fee_type: str
    region: str
    transaction_date: date
    product_spec: str
    expected_amount: Money
    actual_amount: Money
    fee_schedule_version: str | None = None
    attachments: tuple[str, ...] = ()
    owner: str = ""
    cross_period_possible: bool = False
    spec_changed_possible: bool = False

    def __post_init__(self) -> None:
        for value in (self.transaction_id, self.fee_type, self.region, self.product_spec):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("交易 ID、费用类型、地区与规格不能为空")
        if self.expected_amount.currency != self.actual_amount.currency:
            raise ValueError("预期与实际费用必须同币种")


@dataclass(frozen=True)
class FeeDisputeResult:
    status: FeeDisputeStatus
    transaction_id: str
    fee_type: str
    transaction_date: date
    region: str
    product_spec: str
    fee_schedule_version: str | None
    expected_amount: Money
    actual_amount: Money
    difference: Money
    platform_overcharge_concluded: bool
    attachments: tuple[str, ...]
    owner: str
    checklist_notes: tuple[str, ...]
    reason: str


def evaluate_fee_dispute(
    item: FeeDisputeInput, *, fee_schedule_verified: bool = False
) -> FeeDisputeResult:
    difference = item.actual_amount - item.expected_amount
    notes: list[str] = []
    status = FeeDisputeStatus.PENDING_VERIFICATION
    has_version = bool((item.fee_schedule_version or "").strip())
    if not difference.cents and has_version and fee_schedule_verified is True:
        status = FeeDisputeStatus.NO_DISCREPANCY
        reason = "实际与预期费用一致"
    else:
        if item.spec_changed_possible:
            notes.append("尺寸重量变化可能导致费率档变更")
        if item.cross_period_possible:
            notes.append("可能存在跨期结算，需核对结算期间")
        if not any(a.strip() for a in item.attachments):
            notes.append("待补附件")
        if not item.owner.strip():
            notes.append("待补责任人")
        if not has_version:
            reason = "缺少适用费率版本，仅标记差异待核对"
        elif fee_schedule_verified is not True:
            reason = "费率版本失效或适用性（地区、费用类型、规格档）未经核验，仅标记差异待核对"
        elif difference.cents < 0:
            reason = "实际费用低于预期，差异待核对"
        elif notes:
            reason = "需补齐证据或排除其他差异原因"
        else:
            status = FeeDisputeStatus.DISPUTE_READY
            reason = "实际费用高于适用费率对应金额，争议证据齐全"

    return FeeDisputeResult(
        status=status,
        transaction_id=item.transaction_id,
        fee_type=item.fee_type,
        transaction_date=item.transaction_date,
        region=item.region,
        product_spec=item.product_spec,
        fee_schedule_version=item.fee_schedule_version,
        expected_amount=item.expected_amount,
        actual_amount=item.actual_amount,
        difference=difference,
        platform_overcharge_concluded=status is FeeDisputeStatus.DISPUTE_READY,
        attachments=item.attachments,
        owner=item.owner,
        checklist_notes=tuple(notes),
        reason=reason,
    )


class RefundDisposalType(str, Enum):  # noqa: UP042
    RETURN_TO_SELLABLE = "return_to_sellable"
    DAMAGED = "damaged"
    REFUND_ONLY = "refund_only"


class CostReversalDecision(str, Enum):  # noqa: UP042
    DO_NOT_REVERSE = "do_not_reverse"
    REVERSAL_SUPPORTED = "reversal_supported"
    EVIDENCE_REQUIRED = "evidence_required"


@dataclass(frozen=True)
class RefundCostReversalInput:
    order_no: str
    sku_key: str
    refund_type: RefundDisposalType
    original_net_cost: Money
    inspection_record_id: str | None = None
    inventory_disposal_record_id: str | None = None
    cost_reversal_evidence: str | None = None

    def __post_init__(self) -> None:
        if not self.order_no.strip() or not self.sku_key.strip():
            raise ValueError("订单号与 SKU 不能为空")
        if not isinstance(self.refund_type, RefundDisposalType):
            raise ValueError("未知退款处置类型")


@dataclass(frozen=True)
class RefundCostReversalResult:
    order_no: str
    sku_key: str
    refund_type: RefundDisposalType
    decision: CostReversalDecision
    auto_reversed: bool
    adjusted_net_cost: Money | None
    basis: str
    missing_evidence: tuple[str, ...]


def evaluate_refund_cost_reversal(item: RefundCostReversalInput) -> RefundCostReversalResult:
    decision = CostReversalDecision.DO_NOT_REVERSE
    missing: tuple[str, ...] = ()
    if item.refund_type is RefundDisposalType.REFUND_ONLY:
        basis = "仅退款，货物未退回，保留已核定净成本"
    else:
        evidence = {
            "inspection_record_id": item.inspection_record_id,
            "inventory_disposal_record_id": item.inventory_disposal_record_id,
        }
        if item.refund_type is RefundDisposalType.RETURN_TO_SELLABLE:
            evidence["cost_reversal_evidence"] = item.cost_reversal_evidence
        missing = tuple(key for key, value in evidence.items() if not (value or "").strip())
        if missing:
            decision = CostReversalDecision.EVIDENCE_REQUIRED
            basis = "待补证据，保留已核定净成本"
        elif item.refund_type is RefundDisposalType.DAMAGED:
            basis = "按残次或报废处置，不按可售原值冲回成本"
        else:
            decision = CostReversalDecision.REVERSAL_SUPPORTED
            basis = (
                f"退回可售，检验记录 {item.inspection_record_id}，"
                f"库存处置记录 {item.inventory_disposal_record_id}，"
                f"回转依据 {item.cost_reversal_evidence}，须经人工核定"
            )
    return RefundCostReversalResult(
        order_no=item.order_no,
        sku_key=item.sku_key,
        refund_type=item.refund_type,
        decision=decision,
        auto_reversed=False,
        adjusted_net_cost=item.original_net_cost,
        basis=basis,
        missing_evidence=missing,
    )


class SensitivityFactor(str, Enum):  # noqa: UP042
    REFUND = "refund"
    AD_FEE = "ad_fee"
    COGS = "cogs"


@dataclass(frozen=True)
class SensitivityScenario:
    factor: SensitivityFactor
    delta: Money
    baseline_net_sales: Money
    adjusted_net_sales: Money
    baseline_profit: Money
    adjusted_profit: Money
    profit_delta: Money
    baseline_rate_display: str | None
    adjusted_rate_display: str | None
    cost_auto_reversed: bool
    owner_action: str
    deduction_scope: tuple[DeductionScopeItem, ...]


_ACTIONS = {
    SensitivityFactor.REFUND: "排查品质、尺码与物流等退货根因",
    SensitivityFactor.AD_FEE: "复核投放效率，优化搜索词与转化漏斗",
    SensitivityFactor.COGS: "推进采购议价，复核供应商结构与头程成本",
}


def run_single_factor_sensitivity(
    bridge: ProfitBridgeResult | MultiSkuProfitSummary, factor: SensitivityFactor, delta: Money
) -> SensitivityScenario:
    if isinstance(bridge, MultiSkuProfitSummary):
        sales, profit = bridge.total_net_sales, bridge.total_contribution_profit
        scope = bridge.deduction_scope
        exact = (
            bridge.exact_profit_cents_ratio if isinstance(bridge, ExactMultiSkuSummary) else None
        )
    else:
        sales, profit = bridge.net_sales, bridge.contribution_profit
        scope = bridge.deduction_scope.items
        exact = bridge.exact_profit_cents_ratio
    if sales is None or profit is None:
        raise ValueError("缺少净销售或贡献利润基准")
    if not (delta.currency == sales.currency == profit.currency == bridge.currency):
        raise ValueError("变动量与利润桥必须同币种")
    if not isinstance(factor, SensitivityFactor):
        raise ValueError("未知敏感性因素")

    adjusted_sales = sales - delta if factor is SensitivityFactor.REFUND else sales
    # 沿用历史汇率折算前保留的分数精度，仅展示时舍入。
    numerator, denominator = exact or (profit.cents, 1)
    adjusted_cents = numerator - delta.cents * denominator
    adjusted_profit = profit_from_cents(adjusted_cents, denominator, profit.currency)
    rate = (
        safe_ratio(adjusted_cents, denominator * adjusted_sales.cents)
        if adjusted_sales.cents > 0
        else None
    )
    return SensitivityScenario(
        factor=factor,
        delta=delta,
        baseline_net_sales=sales,
        adjusted_net_sales=adjusted_sales,
        baseline_profit=profit,
        adjusted_profit=adjusted_profit,
        profit_delta=adjusted_profit - profit,
        baseline_rate_display=bridge.contribution_rate_display,
        adjusted_rate_display=format_percentage(rate),
        cost_auto_reversed=False,
        owner_action=_ACTIONS[factor],
        deduction_scope=scope,
    )


def compare_single_factor_sensitivities(
    bridge: ProfitBridgeResult | MultiSkuProfitSummary, delta: Money
) -> tuple[SensitivityScenario, ...]:
    return tuple(
        run_single_factor_sensitivity(bridge, factor, delta) for factor in SensitivityFactor
    )
