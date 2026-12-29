from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from math import gcd
from operator import attrgetter

from jun_commerce.domain.shared import CurrencyMismatchError, ExchangeRate, Money, StopReason

from .models import (
    DiscrepancyItem,
    DiscrepancyStatus,
    EvidenceCompleteness,
    MatchRecord,
    ReconciliationKey,
    ReconciliationLine,
    SignSemantics,
)
from .ports import ReconciliationFeeRatePort


def _group(
    lines: Sequence[ReconciliationLine],
) -> dict[ReconciliationKey, list[ReconciliationLine]]:
    seen: set[str] = set()
    groups: dict[ReconciliationKey, list[ReconciliationLine]] = {}
    for line in lines:
        if line.record_id in seen:
            raise ValueError(f"duplicate record_id: {line.record_id}")
        seen.add(line.record_id)
        groups.setdefault(line.key, []).append(line)
    for group in groups.values():
        group.sort(key=attrgetter("record_id"))
    return groups


def _total(lines: Sequence[ReconciliationLine]) -> Money | None:
    if not lines:
        return None
    return Money(sum(line.amount.cents for line in lines), lines[0].currency)


def _query(key: ReconciliationKey) -> str:
    return f"key:{key.order_no}|{key.transaction_type}|{key.currency}|{key.period}"


def match_reconciliation_lines(
    expected: Sequence[ReconciliationLine], actual: Sequence[ReconciliationLine]
) -> tuple[MatchRecord, ...]:
    orders, settlements = _group(expected), _group(actual)
    matches = []
    key_order = attrgetter("order_no", "transaction_type", "currency", "period")
    for key in sorted(orders.keys() | settlements.keys(), key=key_order):
        left, right = orders.get(key, []), settlements.get(key, [])
        lines = left + right
        signs = {line.sign_semantics for line in lines}
        sign = signs.pop() if len(signs) == 1 else SignSemantics.UNKNOWN
        versions = {
            line.fee_rate_version if (line.fee_rate_version or "").strip() else None
            for line in lines
        }
        exp, act = _total(left), _total(right)
        difference = None
        if sign is not SignSemantics.UNKNOWN:
            if exp is None:
                difference = act
            elif act is None:
                difference = Money(-exp.cents, key.currency)
            else:
                difference = act - exp
        sources = dict.fromkeys(
            source
            for line in lines
            for source in (line.source_system, line.evidence_ref)
            if source.strip()
        )
        sources[_query(key)] = None
        matches.append(
            MatchRecord(
                key=key,
                expected_record_ids=tuple(line.record_id for line in left),
                actual_record_ids=tuple(line.record_id for line in right),
                expected_amount=exp,
                actual_amount=act,
                difference=difference,
                sign_semantics=sign,
                row_expansion_flag=len(left) > 1 or len(right) > 1,
                fee_rate_version=versions.pop() if len(versions) == 1 else None,
                evidence_sources=tuple(sources),
            )
        )
    return tuple(matches)


def _impact(match: MatchRecord) -> Money | None:
    amounts = (
        (match.difference,)
        if match.difference is not None
        else (match.expected_amount, match.actual_amount)
    )
    cents = max((abs(a.cents) for a in amounts if a is not None), default=None)
    return Money(cents, match.key.currency) if cents is not None else None


def build_discrepancy_table(
    matches: Sequence[MatchRecord],
    *,
    as_of: date,
    fee_rate_port: ReconciliationFeeRatePort | None = None,
    resolution_deadlines: Mapping[str, date] | None = None,
) -> tuple[DiscrepancyItem, ...]:
    items = []
    for match in matches:
        key = match.key
        version = match.fee_rate_version
        if match.sign_semantics is SignSemantics.UNKNOWN:
            completeness = EvidenceCompleteness.MISSING
            hypothesis = "收/扣符号语义未统一或存在冲突"
            next_step = "核对原始流水符号及收扣定义"
            basis = "符号证据缺失或冲突，无法比较双方金额"
        elif match.expected_amount is None or match.actual_amount is None:
            completeness = EvidenceCompleteness.PARTIAL
            hypothesis = "缺结算明细" if match.actual_amount is None else "缺订单预期记录"
            next_step = f"补查订单 {key.order_no} 周期 {key.period} 的订单和结算流水"
            basis = "仅匹配到单边记录，证据不完整"
        elif match.difference is None or match.difference.cents == 0:
            continue
        elif not version or (
            fee_rate_port is not None and not fee_rate_port.is_valid(version, as_of)
        ):
            completeness = EvidenceCompleteness.MISSING
            hypothesis = "适用费率版本缺失或未确认，暂无法认定平台收费错误"
            next_step = f"{StopReason.MISSING_FEE_RATE.value} 核对适用费率版本及有效期"
            basis = "双边金额有差异，缺少适用费率依据"
        else:
            completeness = EvidenceCompleteness.COMPLETE
            hypothesis = (
                "存在多笔结算/退款拆分，待核对分摊方式"
                if match.row_expansion_flag
                else "计费基数或舍入规则可能不同"
            )
            next_step = "核对逐笔计费依据及原始流水，提交财务确认"
            basis = "双边记录与费率版本齐全，金额差异可复算，原因待确认"
        items.append(
            DiscrepancyItem(
                source_order_no=key.order_no,
                source_record_ids=match.expected_record_ids + match.actual_record_ids,
                expected=match.expected_amount,
                actual=match.actual_amount,
                difference=match.difference,
                unit=key.currency,
                fee_rate_version=version,
                evidence_sources=match.evidence_sources or (_query(key),),
                confirmed_cause=None,
                hypothesis=hypothesis,
                next_evidence=next_step,
                impact_amount=_impact(match),
                evidence_completeness=completeness,
                resolution_deadline=(resolution_deadlines or {}).get(key.order_no),
                confidence_basis=basis,
                status=DiscrepancyStatus.PENDING_VERIFICATION,
            )
        )
    return tuple(items)


def _rate_ratio(rate: ExchangeRate, currency: str) -> tuple[int, int]:
    num, den = rate.rate.as_integer_ratio()
    return (num, den) if rate.base_currency == currency else (den, num)


def rank_discrepancies(
    items: Sequence[DiscrepancyItem],
    *,
    fx_rate: ExchangeRate | None = None,
    fx_rates: Sequence[ExchangeRate] | None = None,
    target_currency: str = "USD",
) -> tuple[DiscrepancyItem, ...]:
    currencies = {i.impact_amount.currency for i in items if i.impact_amount is not None}
    scales = {currency: (1, 1) for currency in currencies}
    common_den = 1
    if len(currencies) > 1:
        rates = (*(fx_rates or ()), fx_rate)
        for currency in currencies - {target_currency}:
            factors = {
                _rate_ratio(rate, currency)
                for rate in rates
                if isinstance(rate, ExchangeRate)
                and {rate.base_currency, rate.quote_currency} == {currency, target_currency}
            }
            if len(factors) != 1:
                raise CurrencyMismatchError(
                    "cannot rank mixed-currency discrepancies without valid exchange rate"
                )
            scales[currency] = factors.pop()
            den = scales[currency][1]
            common_den *= den // gcd(common_den, den)

    # 按最小公倍数通分，排序时只比较整数分子。
    weights = {currency: num * (common_den // den) for currency, (num, den) in scales.items()}

    def impact(amount: Money | None) -> int:
        return 0 if amount is None else abs(amount.cents) * weights[amount.currency]

    priority = {
        EvidenceCompleteness.COMPLETE: 0,
        EvidenceCompleteness.PARTIAL: 1,
        EvidenceCompleteness.MISSING: 2,
    }
    return tuple(
        sorted(
            items,
            key=lambda item: (
                item.impact_amount is None,
                -impact(item.impact_amount),
                priority[item.evidence_completeness],
                item.resolution_deadline is None,
                item.resolution_deadline or date.max,
                item.source_order_no,
                item.source_record_ids,
            ),
        )
    )
