from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from decimal import Decimal

from jun_commerce.domain.profit_reconciliation import OrderEconomicRecord, ReconciliationLine
from jun_commerce.domain.profit_reconciliation.ports import FeeScheduleScope
from jun_commerce.domain.shared import ExchangeRate


class InMemoryOrderEconomicsRepository:
    def __init__(self, records: Sequence[OrderEconomicRecord] = ()) -> None:
        self._records = tuple(records)

    def by_order_no(self, order_no: str) -> tuple[OrderEconomicRecord, ...]:
        return tuple(r for r in self._records if r.order_no == order_no)

    def by_period(self, period: str, store_id: str) -> tuple[OrderEconomicRecord, ...]:
        return tuple(
            r
            for r in self._records
            if r.store_id == store_id and r.business_date.isoformat()[:7] == period
        )


_LineBatches = Mapping[tuple[str, str], Sequence[ReconciliationLine]]


def _snapshot(
    batches: _LineBatches | None,
) -> dict[tuple[str, str], tuple[ReconciliationLine, ...]]:
    result = {}
    for (period, store_id), lines in (batches or {}).items():
        if any(line.period != period for line in lines):
            raise ValueError("settlement period mismatch")
        result[period, store_id] = tuple(lines)
    return result


class InMemorySettlementRepository:
    """按 (period, store_id) 隔离结算批次，明细本身不含店铺字段。"""

    def __init__(
        self, expected: _LineBatches | None = None, actual: _LineBatches | None = None
    ) -> None:
        self._expected = _snapshot(expected)
        self._actual = _snapshot(actual)

    def expected_lines(self, period: str, store_id: str) -> tuple[ReconciliationLine, ...]:
        return self._expected.get((period, store_id), ())

    def actual_lines(self, period: str, store_id: str) -> tuple[ReconciliationLine, ...]:
        return self._actual.get((period, store_id), ())


class InMemoryExchangeRateRepository:
    def __init__(self, rates: Mapping[date, ExchangeRate] | None = None) -> None:
        self._rates = dict(rates or {})
        if any(day != fx.fx_date for day, fx in self._rates.items()):
            raise ValueError("historical FX date mismatch")

    def by_date(self, fx_date: date) -> ExchangeRate | None:
        return self._rates.get(fx_date)


class InMemoryReconciliationFeeRatePort:
    def __init__(
        self,
        validity: Mapping[str, tuple[date, date | None]] | None = None,
        rates: Mapping[str, Mapping[str, Decimal]] | None = None,
        *,
        scopes: Sequence[FeeScheduleScope] = (),
    ) -> None:
        self._validity = dict(validity or {})
        self._rates = {v: dict(details) for v, details in (rates or {}).items()}

        self._scopes = frozenset(
            scope
            for scope in scopes
            if scope.version in self._validity
            and all(
                isinstance(value, str) and value.strip() and value == value.strip()
                for value in (scope.version, scope.region, scope.fee_type, scope.size_weight_tier)
            )
        )

    def matches_dispute_scope(
        self, version: str, on_date: date, region: str, fee_type: str, size_weight_tier: str
    ) -> bool:
        return (
            self.is_valid(version, on_date)
            and FeeScheduleScope(version, region, fee_type, size_weight_tier) in self._scopes
        )

    def is_valid(self, version: str, business_date: date) -> bool:
        if version not in self._validity:
            return False
        start, end = self._validity[version]
        return start <= business_date and (end is None or business_date <= end)

    def rates(self, version: str) -> Mapping[str, Decimal]:
        return self._rates.get(version, {}).copy()
