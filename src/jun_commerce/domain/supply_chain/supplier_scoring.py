"""合规供应商筛选、评分与推荐。"""

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Context, Decimal, localcontext

from jun_commerce.domain.shared import Money, StopReason


@dataclass(frozen=True)
class SupplierCandidate:
    supplier_id: str
    name: str
    unit_price: Money
    lead_time_days: int
    moq: int
    compliance: str
    quality_note: str = ""

    def __post_init__(self) -> None:
        for value in (self.supplier_id, self.name):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Supplier ID and name are required")
        if not isinstance(self.unit_price, Money) or self.unit_price.cents <= 0:
            raise ValueError("Expected a positive unit price")
        for quantity in (self.lead_time_days, self.moq):
            if type(quantity) is not int or quantity <= 0:
                raise ValueError("Lead time and MOQ must be positive integers")
        if not isinstance(self.compliance, str) or not isinstance(self.quality_note, str):
            raise TypeError("Compliance and quality note must be strings")


@dataclass(frozen=True)
class SupplierScoreBreakdown:
    supplier_id: str
    name: str
    unit_price: Money
    lead_time_days: int
    moq: int
    price_score: Decimal
    lead_time_score: Decimal
    quality_score: Decimal
    moq_score: Decimal
    total_score: Decimal
    quality_note: str


@dataclass(frozen=True)
class SupplierSelectionResult:
    selected: SupplierScoreBreakdown | None
    rankings: tuple[SupplierScoreBreakdown, ...]
    excluded_supplier_ids: tuple[str, ...]
    stop_reason: StopReason | None
    rationale: str
    trade_off_note: str | None = None


def _score(
    candidate: SupplierCandidate, min_price: int, min_lead: int, min_moq: int
) -> SupplierScoreBreakdown:
    price = Decimal(min_price) / candidate.unit_price.cents * 100
    lead = Decimal(min_lead) / candidate.lead_time_days * 100
    quality = Decimal("60") if candidate.quality_note.strip() else Decimal("100")
    moq = Decimal(min_moq) / candidate.moq * 100
    total = (
        price * Decimal("0.40")
        + lead * Decimal("0.30")
        + quality * Decimal("0.20")
        + moq * Decimal("0.10")
    )
    return SupplierScoreBreakdown(
        candidate.supplier_id,
        candidate.name,
        candidate.unit_price,
        candidate.lead_time_days,
        candidate.moq,
        price,
        lead,
        quality,
        moq,
        total,
        candidate.quality_note,
    )


def select_supplier(candidates: Sequence[SupplierCandidate]) -> SupplierSelectionResult:
    eligible = []
    excluded = []
    for candidate in candidates:
        if candidate.compliance.strip().lower() == "ok":
            eligible.append(candidate)
        else:
            excluded.append(candidate.supplier_id)
    if not eligible:
        return SupplierSelectionResult(
            None,
            (),
            tuple(excluded),
            StopReason.NO_COMPLIANT_SUPPLIER,
            "没有合规供应商，停止推荐。",
        )
    if len({c.unit_price.currency for c in eligible}) != 1:
        raise ValueError("Supplier quotes must use the same currency")

    cheapest = min(eligible, key=lambda c: (c.unit_price.cents, c.lead_time_days, c.supplier_id))
    min_price = cheapest.unit_price.cents
    min_lead = min(c.lead_time_days for c in eligible)
    min_moq = min(c.moq for c in eligible)
    with localcontext(Context(prec=28)):
        scores = [_score(c, min_price, min_lead, min_moq) for c in eligible]
        scores.sort(key=lambda s: (-s.total_score, s.supplier_id))
        winner = scores[0]
        rationale = (
            f"推荐 {winner.supplier_id}（{winner.name}），综合得分 {winner.total_score:.2f}。"
            f"价格 {winner.price_score:.2f} 分，交期 {winner.lead_time_days} 天"
            f"（{winner.lead_time_score:.2f} 分），质量 {winner.quality_score} 分，"
            f"起订量 {winner.moq}（{winner.moq_score:.2f} 分）。"
        )
    note = None
    if winner.unit_price.cents > min_price and winner.lead_time_days < cheapest.lead_time_days:
        days_saved = cheapest.lead_time_days - winner.lead_time_days
        note = (
            f"相比最低价供应商 {cheapest.supplier_id}，单价较高，"
            f"但交期缩短 {days_saved} 天，可降缺货风险。"
        )
        rationale += note
    return SupplierSelectionResult(winner, tuple(scores), tuple(excluded), None, rationale, note)
