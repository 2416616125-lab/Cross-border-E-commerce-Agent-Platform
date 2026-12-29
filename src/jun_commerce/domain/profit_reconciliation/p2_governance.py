from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from enum import Enum

from jun_commerce.domain.shared import CurrencyMismatchError, ExchangeRate, Money
from jun_commerce.domain.shared.text import unwrap_json_fence

from .models import (
    DeductionScopeItem,
    DeductionStatus,
    DiscrepancyItem,
    DiscrepancyStatus,
    MultiSkuProfitSummary,
    ProfitBridgeResult,
)
from .reconciliation import rank_discrepancies


class MonthEndAdjustmentType(str, Enum):  # noqa: UP042
    REFUND = "refund"
    FEE_ADJUSTMENT = "fee_adjustment"
    OTHER_ADJUSTMENT = "other_adjustment"


@dataclass(frozen=True)
class MonthEndAdjustment:
    """按贡献利润净变动记账，负值扣减，正值冲回或增加。"""

    adjustment_id: str
    adjustment_type: MonthEndAdjustmentType
    amount_delta: Money
    reason: str
    effective_date: date

    def __post_init__(self) -> None:
        if not self.adjustment_id.strip() or not self.reason.strip():
            raise ValueError("调整编号及原因不能为空")
        if not isinstance(self.amount_delta, Money):
            raise TypeError("expected Money")
        if not isinstance(self.adjustment_type, MonthEndAdjustmentType):
            raise TypeError("invalid adjustment type")


@dataclass(frozen=True)
class ReportVersionSnapshot:
    caliber_version: str
    business_date: date
    as_of: date
    scope_id: str
    contribution_profit: Money | None
    deduction_scope: tuple[DeductionScopeItem, ...]
    note: str = ""

    def __post_init__(self) -> None:
        if not self.caliber_version.strip() or not self.scope_id.strip():
            raise ValueError("口径版本与范围标识不能为空")
        if not isinstance(self.deduction_scope, tuple) or not self.deduction_scope:
            raise ValueError("必须附扣费范围表")
        if self.as_of < self.business_date:
            raise ValueError("观察日早于业务日")
        if self.contribution_profit is not None and not isinstance(self.contribution_profit, Money):
            raise TypeError("expected Money")
        currencies = {i.amount.currency for i in self.deduction_scope if i.amount is not None}
        if self.contribution_profit is not None:
            currencies.add(self.contribution_profit.currency)
        if len(currencies) > 1:
            raise CurrencyMismatchError("扣费范围与报表币种不一致")


@dataclass(frozen=True)
class MonthEndRefreshResult:
    prior_snapshot: ReportVersionSnapshot
    refreshed_snapshot: ReportVersionSnapshot
    adjustments: tuple[MonthEndAdjustment, ...]
    profit_delta: Money | None
    change_summary: str
    prior_snapshot_preserved: bool = True
    silent_overwrite: bool = False
    refund_auto_reversed_net_cost: bool = False

    def __post_init__(self) -> None:
        if (
            self.prior_snapshot_preserved is not True
            or self.silent_overwrite is not False
            or self.refund_auto_reversed_net_cost is not False
        ):
            raise ValueError("必须保留历史快照，禁止静默覆盖或自动冲回净成本")


def _amount(value: Money | None) -> str:
    return "不可算" if value is None else f"{value.to_display_str()} {value.currency}"


def refresh_month_end_profit(
    prior: ReportVersionSnapshot,
    adjustments: Sequence[MonthEndAdjustment],
    *,
    new_caliber_version: str,
    new_as_of: date,
) -> MonthEndRefreshResult:
    version = new_caliber_version.strip()
    if not version or version == prior.caliber_version.strip():
        raise ValueError("必须指定不同的新口径版本")
    if new_as_of < prior.as_of:
        raise ValueError("观察日不可倒流")
    historical_ids: set[str] = set()
    for item in prior.deduction_scope:
        if item.item_name.startswith("adjustment:"):
            key = item.item_name.split(":", 2)[1].strip()
            if key in historical_ids:
                raise ValueError(f"历史快照含重复调整编号: {key}")
            historical_ids.add(key)

    entries = tuple(adjustments)
    batch_ids: set[str] = set()
    for adj in entries:
        key = adj.adjustment_id.strip()
        if ":" in key:
            raise ValueError("调整编号不能包含分隔符冒号")
        if key in historical_ids:
            raise ValueError(f"调整编号已计入历史快照，禁止重复扣减: {adj.adjustment_id}")
        if key in batch_ids:
            raise ValueError("重复调整编号")
        batch_ids.add(key)
    profit = prior.contribution_profit
    currencies = {a.amount_delta.currency for a in entries}
    currencies.update(i.amount.currency for i in prior.deduction_scope if i.amount is not None)
    if profit is not None:
        currencies.add(profit.currency)
    if len(currencies) > 1:
        raise CurrencyMismatchError("调整与报表币种不一致")
    if any(a.effective_date > new_as_of for a in entries):
        raise ValueError("调整尚未生效")
    delta = None
    if profit is not None:
        delta = Money(sum(a.amount_delta.cents for a in entries), profit.currency)
        profit = profit + delta
    summary = (
        f"{prior.scope_id} 业务日 {prior.business_date}，{prior.caliber_version} "
        f"观察日 {prior.as_of} → {version} 观察日 {new_as_of}，"
        f"调整 {len(entries)} 笔，贡献利润变动 {_amount(delta)}，"
        f"{_amount(prior.contribution_profit)} → {_amount(profit)}。"
    )
    if any(a.adjustment_type is MonthEndAdjustmentType.REFUND for a in entries):
        summary += "退款不自动冲回已核定净成本。"
    refreshed = replace(
        prior,
        caliber_version=version,
        as_of=new_as_of,
        contribution_profit=profit,
        note=summary,
        deduction_scope=prior.deduction_scope
        + tuple(
            DeductionScopeItem(
                item_name=f"adjustment:{adj.adjustment_id}:{adj.adjustment_type.value}",
                status=DeductionStatus.INCLUDED,
                amount=adj.amount_delta,
                note=adj.reason,
            )
            for adj in entries
        ),
    )
    return MonthEndRefreshResult(prior, refreshed, entries, delta, summary)


@dataclass(frozen=True)
class GroundedFinancialExplanation:
    subject_id: str
    summary: str
    verified_facts: tuple[str, ...]
    unverified_hypotheses: tuple[str, ...]
    flagged_causal_phrases: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    used_llm: bool = False
    used_fallback: bool = False
    fallback_reason: str | None = None
    fact_labels: tuple[str, ...] = ()
    _fields: tuple[tuple[str, str], ...] = field(default=(), init=False, repr=False, compare=False)


UNVERIFIED_CAUSAL_PHRASES = (
    "由于平台错误",
    "平台多收费",
    "平台乱收费",
    "必然是平台问题",
    "肯定被多扣",
    "证明平台出错",
    "平台系统故障导致",
    "平台错误",
)
_CAUSAL = re.compile("|".join(map(re.escape, UNVERIFIED_CAUSAL_PHRASES)))


def sanitize_unverified_causal_claims(text: str) -> tuple[str, tuple[str, ...]]:
    return _CAUSAL.sub("存在待核对差异（待验证原因）", text), tuple(
        dict.fromkeys(_CAUSAL.findall(text))
    )


def _identifier(item: DiscrepancyItem) -> str:
    return ":".join((item.source_order_no, *item.source_record_ids))


def _question(item: DiscrepancyItem) -> tuple[str, str]:
    if item.expected is None:
        return "expected", "订单预期记录是否缺失"
    if item.actual is None:
        return "actual", "结算明细是否缺失"
    if item.difference is None:
        return "difference", "收扣符号或金额口径是否一致"
    if not item.fee_rate_version:
        return "version", "适用费率版本及有效期是否匹配"
    return "fee", "逐笔计费依据与适用费率是否一致"


def discrepancy_question(item: DiscrepancyItem) -> str:
    return _question(item)[1]


def render_deterministic_financial_explanation(
    *,
    bridge: ProfitBridgeResult | MultiSkuProfitSummary,
    discrepancies: Sequence[DiscrepancyItem] = (),
    evidence_refs: Sequence[str] = (),
    fx_rate: ExchangeRate | None = None,
    fx_rates: Sequence[ExchangeRate] | None = None,
) -> GroundedFinancialExplanation:
    sales: Money | None
    settlement: Money | None = getattr(bridge, "settlement_amount", None)
    cost: Money | None = getattr(bridge, "cogs_converted", None) or getattr(
        bridge, "cogs_usd", None
    )
    if isinstance(bridge, ProfitBridgeResult):
        subject, sales, profit = bridge.order_no, bridge.net_sales, bridge.contribution_profit
        scope = bridge.deduction_scope.items
    else:
        subject, sales, profit = (
            "multi_sku",
            bridge.total_net_sales,
            bridge.total_contribution_profit,
        )
        scope = bridge.deduction_scope
    if not scope:
        raise ValueError("必须附扣费范围表")
    table = "、".join(
        f"{i.item_name}={i.status.value}"
        + (f"({_amount(i.amount)})" if i.amount is not None else "")
        for i in scope
    )
    fields = [
        ("主体", subject),
        ("口径版本", bridge.caliber_version or "不可合并"),
        ("净销售", _amount(sales)),
        ("净结算", _amount(settlement)),
        ("售出成本", _amount(cost)),
        ("贡献利润", _amount(profit)),
        ("贡献率", bridge.contribution_rate_display or "不可算"),
        ("扣费范围", table),
        ("差异条数", str(len(discrepancies))),
    ]
    if isinstance(bridge, ProfitBridgeResult):
        if bridge.stop_reason is not None:
            fields.append(("停止原因", bridge.stop_reason.value))
        if bridge.note:
            fields.append(("原因", bridge.note))
    elif bridge.missing_or_blocked_reason:
        fields.append(("原因", bridge.missing_or_blocked_reason))
    hypotheses: tuple[str, ...] = ()
    if discrepancies:
        top = rank_discrepancies(discrepancies, fx_rate=fx_rate, fx_rates=fx_rates)[0]
        fields.extend(
            [
                ("Top差异编号", _identifier(top)),
                ("差异金额", _amount(top.difference)),
                ("差异状态", top.status.value),
            ]
        )
        if top.status is DiscrepancyStatus.PENDING_VERIFICATION:
            hypotheses = (discrepancy_question(top),)
    facts = tuple(value for _, value in fields)
    fact_labels = tuple(label for label, _ in fields)
    fields.extend(("待核对原因", question) for question in hypotheses)
    summary = "；".join(f"{label}：{value}" for label, value in fields) + "。"
    result = GroundedFinancialExplanation(
        subject, summary, facts, hypotheses, (), tuple(evidence_refs), fact_labels=fact_labels
    )
    object.__setattr__(result, "_fields", tuple(fields))
    return result


_PREFIX = re.compile(r"\s*(?:本次财务分析如下。|本次)?\s*")
_LINK = re.compile(r"\s*(?:[：:=为是]\s*)?")
_SEPARATOR = re.compile(r"[，,；;。\s]+")
_NUMBER = re.compile(r"[+−-]?\d+(?:\.\d+)?[%％]?")
_CURRENCY = re.compile(r"(?<![A-Za-z])[A-Z]{3}(?![A-Za-z])|美元|人民币|欧元|英镑|日元|[$¥€£]")


def _matches_fields(text: str, fields: tuple[tuple[str, str], ...]) -> bool:
    prefix = _PREFIX.match(text)
    if not fields or not prefix:
        return False
    pos = prefix.end()
    for index, (label, value) in enumerate(fields):
        if index:
            separator = _SEPARATOR.match(text, pos)
            if not separator:
                return False
            pos = separator.end()
        if not text.startswith(label, pos):
            return False
        link = _LINK.match(text, pos + len(label))
        if not link or not text.startswith(value, link.end()):
            return False
        pos = link.end() + len(value)
    return re.fullmatch(r"\s*[。.]?\s*", text[pos:]) is not None


def verify_financial_explanation_grounding(
    candidate_text: str, deterministic: GroundedFinancialExplanation
) -> tuple[bool, str | None]:
    if not candidate_text.strip():
        return False, "empty_explanation"
    if _CAUSAL.search(candidate_text):
        return False, "unverified_causal_claim"
    if _matches_fields(candidate_text, deterministic._fields):
        return True, None
    original = deterministic.summary
    if set(_CURRENCY.findall(candidate_text)) - set(_CURRENCY.findall(original)):
        return False, "contradictory_currency"
    if any(fact not in candidate_text for fact in deterministic.verified_facts):
        return False, "missing_grounded_fact"
    if _NUMBER.findall(candidate_text) != _NUMBER.findall(original):
        return False, "numeric_mismatch"
    for label, value in deterministic._fields:
        if _NUMBER.search(value) and not re.search(
            re.escape(label) + _LINK.pattern + re.escape(value), candidate_text
        ):
            return False, "numeric_mismatch"
    return False, "unsupported_claim"


@dataclass(frozen=True)
class TestableHypothesis:
    discrepancy_id: str
    impact_amount: Money | None
    discrepancy_status: DiscrepancyStatus
    hypothesis: str
    evidence_checklist: tuple[str, ...]
    finance_owner: str

    def __post_init__(self) -> None:
        if (
            not self.finance_owner.strip()
            or not self.discrepancy_id.strip()
            or not self.hypothesis.strip()
        ):
            raise ValueError("差异编号、假设与财务负责人不能为空")
        if not self.evidence_checklist or any(not e.strip() for e in self.evidence_checklist):
            raise ValueError("补证据清单不能为空")


@dataclass(frozen=True)
class EvidenceBackedHypothesisPack:
    subject_id: str
    as_of: date
    ranked_discrepancy_ids: tuple[str, ...]
    hypotheses: tuple[TestableHypothesis, ...]
    finance_confirmation_required: bool = True
    dispute_auto_filed: bool = False
    ledger_modified: bool = False
    refund_altered: bool = False

    def __post_init__(self) -> None:
        if (
            self.finance_confirmation_required is not True
            or self.dispute_auto_filed is not False
            or self.ledger_modified is not False
            or self.refund_altered is not False
        ):
            raise ValueError("须交财务确认，禁止自动发起争议、改账或改退款")


def build_evidence_backed_hypotheses(
    *,
    subject_id: str,
    as_of: date,
    discrepancies: Sequence[DiscrepancyItem],
    fx_rate: ExchangeRate | None = None,
    fx_rates: Sequence[ExchangeRate] | None = None,
    finance_owner: str = "财务负责人",
) -> EvidenceBackedHypothesisPack:
    ranked = rank_discrepancies(discrepancies, fx_rate=fx_rate, fx_rates=fx_rates)
    if not subject_id.strip() or not finance_owner.strip():
        raise ValueError("主体与财务负责人不能为空")
    hypotheses = tuple(
        allowed_hypothesis_templates(item)[0].render(item, finance_owner) for item in ranked
    )
    return EvidenceBackedHypothesisPack(
        subject_id, as_of, tuple(h.discrepancy_id for h in hypotheses), hypotheses
    )


@dataclass(frozen=True)
class HypothesisTemplate:
    template_id: str
    hypothesis: str
    checklist: tuple[tuple[str, str], ...]

    def render(self, item: DiscrepancyItem, finance_owner: str) -> TestableHypothesis:
        return TestableHypothesis(
            _identifier(item),
            item.impact_amount,
            item.status,
            self.hypothesis,
            tuple(text for _, text in self.checklist),
            finance_owner,
        )

    def selection(self, discrepancy_id: str) -> dict[str, object]:
        return dict(
            discrepancy_id=discrepancy_id,
            template_id=self.template_id,
            checklist_ids=[key for key, _ in self.checklist],
        )


def allowed_hypothesis_templates(item: DiscrepancyItem) -> tuple[HypothesisTemplate, ...]:
    kind, question = _question(item)
    scope = f"{kind}.{item.status.value}.{item.evidence_completeness.value}"
    required = ((f"{scope}.next", sanitize_unverified_causal_claims(item.next_evidence)[0]),)
    return (
        HypothesisTemplate(f"{scope}.standard", f"待验证：{question}？交财务确认。", required),
        HypothesisTemplate(
            f"{scope}.source",
            f"请财务对照原始凭证确认：{question}？",
            (*required, (f"{scope}.source", "核对原始凭证与差异记录的对应关系")),
        ),
    )


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate selection field")
    return fields


def apply_hypothesis_template_selection(
    pack: EvidenceBackedHypothesisPack, discrepancies: Sequence[DiscrepancyItem], raw_response: str
) -> EvidenceBackedHypothesisPack:
    if not isinstance(raw_response, str):
        return pack
    try:
        rows = json.loads(unwrap_json_fence(raw_response), object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError):
        return pack
    if (
        not isinstance(rows, list)
        or len(rows) != len(pack.hypotheses)
        or len(rows) != len(discrepancies)
    ):
        return pack
    if tuple(map(_identifier, discrepancies)) != pack.ranked_discrepancy_ids:
        return pack
    selected = []
    for row, baseline, item in zip(rows, pack.hypotheses, discrepancies, strict=True):
        templates = allowed_hypothesis_templates(item)
        if templates[0].render(item, baseline.finance_owner) != baseline:
            return pack
        for template in templates:
            if row == template.selection(baseline.discrepancy_id):
                selected.append(template.render(item, baseline.finance_owner))
                break
        else:
            return pack
    return replace(pack, hypotheses=tuple(selected))
