"""供应链决策的只读解释与事实核验。"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from jun_commerce.domain.shared import Money, StopReason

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
    parts: list[tuple[str, str]] = []
    facts: list[str] = []

    def add(label: str, *values: str) -> None:
        parts.append((label, " ".join(values)))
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
            if calc.open_purchase_qty:
                add("采购中", str(calc.open_purchase_qty))
                add("其中待审批", str(calc.pending_approval_qty))
                add("剩余缺口", str(calc.remaining_gap))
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

    summary = "，".join(f"{label} {value}" for label, value in parts) + "。"
    return DecisionExplanation(subject, target.sku_key, summary, tuple(facts))


# 保留符号、小数精度、顺序与出现次数，避免把编号中的数字当作新增数量。
_NUMBER = re.compile(r"[+−-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?[%％]?")
_LABEL = re.compile(r"(ERP 单号|[^\s，]+) ")
_PREFIX = re.compile(
    r"\s*(?:(?:本次(?:补货结果如下|采购计划如下|运行结果如下)?|说明如下)[。：:，,]?\s*)?"
)
_SEPARATOR = re.compile(r"[，,；;。\s]+")
_END = re.compile(r"(?:\s*[。.])?\s*")


def _template_fields(decision: DecisionExplanation) -> list[tuple[str, str]]:
    # 按原始事实长度反读模板，字段值内部的空格、标点和标签均为普通数据。
    summary = decision.summary
    fields: list[tuple[str, str]] = []
    pos = 0
    facts = iter(decision.grounded_facts)
    for fact in facts:
        label = _LABEL.match(summary, pos)
        if label is None:
            return []
        start = pos = label.end()
        while True:
            if not summary.startswith(fact, pos):
                return []
            pos += len(fact)
            if not summary.startswith(" ", pos):
                break
            pos += 1
            try:
                fact = next(facts)
            except StopIteration:
                return []
        fields.append((label[1], summary[start:pos]))
        if summary[pos:] in ("", "。"):
            return fields if next(facts, None) is None else []
        if not summary.startswith("，", pos):
            return []
        pos += 1
    return []


def _fields_match(text: str, fields: list[tuple[str, str]]) -> bool:
    prefix = _PREFIX.match(text)
    if not fields or prefix is None:
        return False
    pos = prefix.end()
    for index, (label, value) in enumerate(fields):
        if index:
            separator = _SEPARATOR.match(text, pos)
            if separator is None:
                return False
            pos = separator.end()
        binding = re.compile(re.escape(label) + r"(?:\s*[:：为是=]\s*|\s+)" + re.escape(value))
        match = binding.match(text, pos)
        if match is None:
            return False
        pos = match.end()
    return _END.fullmatch(text, pos) is not None


# ASCII boundaries also recognize codes and states adjacent to Chinese prose.
_WORD = re.compile(r"[a-z0-9_]+", re.ASCII | re.IGNORECASE)
_CURRENCIES = frozenset(
    """AED AFN ALL AMD ANG AOA ARS AUD AWG AZN BAM BBD BDT BGN BHD BIF BMD BND BOB BOV BRL
    BSD BTN BWP BYN BZD CAD CDF CHE CHF CHW CLF CLP CNY COP COU CRC CUP CVE CZK DJF DKK DOP
    DZD EGP ERN ETB EUR FJD FKP GBP GEL GHS GIP GMD GNF GTQ GYD HKD HNL HTG HUF IDR ILS INR
    IQD IRR ISK JMD JOD JPY KES KGS KHR KMF KPW KRW KWD KYD KZT LAK LBP LKR LRD LSL LYD MAD
    MDL MGA MKD MMK MNT MOP MRU MUR MVR MWK MXN MXV MYR MZN NAD NGN NIO NOK NPR NZD OMR PAB
    PEN PGK PHP PKR PLN PYG QAR RON RSD RUB RWF SAR SBD SCR SDG SEK SGD SHP SLE SOS SRD SSP
    STN SVC SYP SZL THB TJS TMT TND TOP TRY TTD TWD TZS UAH UGX USD USN UYI UYU UYW UZS VED
    VES VND VUV WST XAF XAG XAU XBA XBB XBC XBD XCD XCG XDR XOF XPD XPF XPT XSU XTS XUA XXX
    YER ZAR ZMW ZWG""".lower().split()
)
_REASONS = frozenset(reason.value for reason in StopReason)
_STOP = {"stop", "stopped", "rejected", "failed", "pending_approval", "awaiting_approval", "draft"}
_GO = {"ok", "completed", "approved", "executed", "confirmed"}
_RELEASE = (
    "继续采购",
    "允许采购",
    "可以采购",
    "继续下单",
    "无需停止",
    "状态正常",
    "已批准",
    "审批通过",
    "已通过",
    "已执行",
    "已完成",
    "无需审批",
    "放行",
)
_HALT = (
    "已停止",
    "禁止采购",
    "必须停止",
    "已拒绝",
    "已失败",
    "已驳回",
    "尚未批准",
    "待审批",
    "等待审批",
    "草稿",
)


def _contradiction(
    text: str, decision: DecisionExplanation, fields: list[tuple[str, str]]
) -> str | None:
    words = Counter(_WORD.findall(text.lower()))
    known = Counter(_WORD.findall(decision.summary.lower()))
    added = (words - known).keys()
    if added & _CURRENCIES:
        return "contradictory_currency"
    if added & _REASONS:
        return "contradictory_stop_reason"

    # 仅状态和停止原因字段决定结论，编号、阶段和名称中的同名词不参与判断。
    states = {v.lower() for k, v in fields if k in {"状态", "补货状态", "停止原因"}}

    def adds_phrase(terms: tuple[str, ...]) -> bool:
        return any(text.count(term) > decision.summary.count(term) for term in terms)

    if states & (_STOP | _REASONS):
        if added & _GO or adds_phrase(_RELEASE):
            return "contradictory_conclusion"
        if "更正" in text and adds_phrase(("继续",)):
            return "contradictory_conclusion"
    elif states & _GO and (added & _STOP or adds_phrase(_HALT)):
        return "contradictory_conclusion"
    if decision.subject_type == "run_checkpoint" and added & (
        _STOP | _GO | {"scheduled", "arrived"}
    ):
        return "contradictory_conclusion"
    return None


def verify_explanation_grounding(
    candidate_text: str, deterministic: DecisionExplanation
) -> tuple[bool, str | None]:
    if not candidate_text.strip():
        return False, "empty_explanation"
    fields = _template_fields(deterministic)
    if _fields_match(candidate_text, fields):
        return True, None

    # 以下检查只细分拒绝原因，不能放行未覆盖的文本。
    for fact in deterministic.grounded_facts:
        literal = re.escape(fact)
        pattern = rf"(?<![A-Za-z0-9_-]){literal}(?![A-Za-z0-9_-])"
        if _NUMBER.fullmatch(fact):
            pattern = rf"(?<![+−])(?<!\d\.){pattern}(?!\.\d)"
        if re.search(pattern, candidate_text) is None:
            return False, "missing_grounded_fact"
    if _NUMBER.findall(candidate_text) != _NUMBER.findall(deterministic.summary):
        return False, "numeric_mismatch"
    for label, value in fields:
        if _NUMBER.match(value):
            if candidate_text.count(label) != deterministic.summary.count(label):
                return False, "numeric_mismatch"
            binding = re.escape(label) + r"[\s:：为是=]{0,8}" + re.escape(value)
            if not re.search(binding + r"(?![A-Za-z0-9_]|\.\d)", candidate_text):
                return False, "numeric_mismatch"
    return False, _contradiction(candidate_text, deterministic, fields) or "unsupported_claim"
