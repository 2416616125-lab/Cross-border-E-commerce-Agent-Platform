"""供应链决策的只读解释与事实核验。"""

from __future__ import annotations

import re
from dataclasses import dataclass

from jun_commerce.domain.shared import Money

from .models import ReplenishmentDecision, WorkflowCheckpoint, _require_ints, _require_money


@dataclass(frozen=True)
class PurchasePlan:
    """上游提供的采购计划快照，保留已确定的总额与合规结论。"""

    sku_key: str
    quantity: int
    supplier_id: str
    supplier_name: str
    total: Money
    lead_time_days: int
    compliance_note: str
    alternatives: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_ints(self.quantity, self.lead_time_days)
        _require_money(self.total)
        if self.quantity <= 0 or self.lead_time_days <= 0:
            raise ValueError("Quantity and lead time must be positive")
        if not all(
            s.strip()
            for s in (
                self.sku_key,
                self.supplier_id,
                self.supplier_name,
                self.compliance_note,
                *self.alternatives,
            )
        ):
            raise ValueError("Missing purchase plan fact")


@dataclass(frozen=True, kw_only=True)
class RunCheckpoint(WorkflowCheckpoint):
    stage: str

    def __post_init__(self) -> None:
        if not self.stage.strip():
            raise ValueError("Missing stage")


@dataclass(frozen=True)
class DecisionExplanation:
    subject_type: str
    sku: str
    summary: str
    grounded_facts: tuple[str, ...]
    used_llm: bool = False
    used_fallback: bool = False
    fallback_reason: str | None = None


def render_deterministic_explanation(
    target: ReplenishmentDecision | PurchasePlan | WorkflowCheckpoint,
) -> DecisionExplanation:
    parts: list[str] = []
    facts: list[str] = []

    def add(label: str, *values: str) -> None:
        parts.append(label + " " + " ".join(values))
        facts.extend(values)

    def amount(label: str, money: Money) -> None:
        add(label, money.to_display_str(), money.currency)

    if isinstance(target, ReplenishmentDecision):
        subject = "replenishment"
        add("SKU", target.sku_key)
        add("观察日", target.as_of.isoformat())
        add("补货状态", target.status.value)
        if target.calculation is not None:
            calc = target.calculation
            add("净缺口", str(calc.net_gap))
            add("建议补货数量", str(calc.suggested_qty))
            amount("货值", calc.cargo_value)
        if target.stop_reason is not None:
            add("停止原因", target.stop_reason.value)
    elif isinstance(target, PurchasePlan):
        subject = "purchase_plan"
        add("SKU", target.sku_key)
        add("采购数量", str(target.quantity))
        add("选定供应商", target.supplier_id, target.supplier_name)
        amount("采购总额", target.total)
        add("交期（天）", str(target.lead_time_days))
        add("合规说明", target.compliance_note)
        if target.alternatives:
            add("备选供应商", *target.alternatives)
    elif isinstance(target, WorkflowCheckpoint):
        subject = "run_checkpoint"
        add("SKU", target.sku_key)
        add("运行编号", target.run_id)
        if isinstance(target, RunCheckpoint):
            add("阶段", target.stage)
        add("状态", target.status.value)
        if target.stop_reason is not None:
            add("停止原因", target.stop_reason.value)
        if target.suggested_qty is not None:
            add("建议补货数量", str(target.suggested_qty))
        if target.selected_supplier_id is not None:
            add("供应商", target.selected_supplier_id)
        if target.po_id is not None:
            add("采购单号", target.po_id)
        if target.erp_po_no is not None:
            add("ERP 单号", target.erp_po_no)
        if target.arrival_tracking is not None:
            add("到货状态", target.arrival_tracking.status)
            add("预计到货日", target.arrival_tracking.eta_date.isoformat())
    else:
        raise TypeError("Unsupported decision type")

    return DecisionExplanation(subject, target.sku_key, "，".join(parts) + "。", tuple(facts))


# 保留符号、小数精度、顺序与出现次数，避免把编号中的数字当作新增数量。
_NUMBER = re.compile(r"[+−-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?[%％]?")


def verify_explanation_grounding(
    candidate_text: str, deterministic: DecisionExplanation
) -> tuple[bool, str | None]:
    if not candidate_text.strip():
        return False, "empty_explanation"
    for fact in deterministic.grounded_facts:
        literal = re.escape(fact)
        pattern = rf"(?<![A-Za-z0-9_-]){literal}(?![A-Za-z0-9_-])"
        if _NUMBER.fullmatch(fact):
            pattern = rf"(?<![+−])(?<!\d\.){pattern}(?!\.\d)"
        if re.search(pattern, candidate_text) is None:
            return False, "missing_grounded_fact"
    if _NUMBER.findall(candidate_text) != _NUMBER.findall(deterministic.summary):
        return False, "numeric_mismatch"
    return True, None
