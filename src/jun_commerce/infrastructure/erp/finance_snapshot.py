"""Immutable finance views over the four ERP list endpoints."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import date

from jun_commerce.domain.profit_reconciliation import (
    OrderEconomicRecord,
    ReconciliationLine,
    SignSemantics,
)
from jun_commerce.domain.shared import ExchangeRate, Money
from jun_commerce.domain.shared.currencies import CURRENCY_CODES

from .jun_commerce_erp import (
    ERPAdapterError,
    JunCommerceERPAdapter,
    parse_exchange_rate,
    parse_money,
)

_Row = Mapping[str, object]


def _rows(read: Callable[..., dict[str, object]]) -> Iterator[_Row]:
    offset = 0
    while True:
        page = read(offset=offset) if offset else read()
        items = page.get("items")
        if not isinstance(items, list) or page.get("offset", offset) != offset:
            raise ERPAdapterError("Invalid finance page")
        for row in items:
            if not isinstance(row, dict):
                raise ERPAdapterError("Invalid finance row")
            yield row
        offset += len(items)
        total = page.get("total", offset)
        if type(total) is not int or total < offset or (not items and offset < total):
            raise ERPAdapterError("Incomplete finance page")
        if offset == total:
            return


def _text(row: _Row, key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing {key}")
    return value.strip()


def _amount(row: _Row, key: str, currency: str) -> Money | None:
    value = row.get(key)
    if isinstance(value, dict):
        if value.get("currency") != currency:
            return None
        value = value.get("amount")
    if value is None:
        return None
    return parse_money(value, currency)


def _currency(row: _Row) -> str:
    currency = _text(row, "currency")
    if currency not in CURRENCY_CODES:
        raise ValueError("Invalid currency")
    return currency


def _order(row: _Row, as_of: date | None) -> OrderEconomicRecord | None:
    currency = _currency(row)
    gross = _amount(row, "gross_sales", currency)
    discount = _amount(row, "discount", currency)
    refund = _amount(row, "refund", currency)
    if gross is None or discount is None or refund is None:
        return None
    day = date.fromisoformat(_text(row, "business_date"))
    observed = as_of or date.fromisoformat(_text(row, "as_of"))
    if day > observed:
        return None
    return OrderEconomicRecord(
        order_no=_text(row, "order_no"),
        store_id=_text(row, "store_id"),
        sku_key=_text(row, "sku_key"),
        business_date=day,
        as_of=observed,
        gross_sales=gross,
        discount=discount,
        refund=refund,
        source_system="jun_commerce_erp",
        caliber_version=_text(row, "caliber_version") if "caliber_version" in row else "v1",
        cogs_cny=_amount(row, "cogs_cny", "CNY"),
        cogs_usd=_amount(row, "cogs_usd", "USD"),
        cogs_local=_amount(row, "cogs_local", currency),
        platform_fee=_amount(row, "platform_fee", currency),
        fulfillment_fee=_amount(row, "fulfillment_fee", currency),
        ad_fee=_amount(row, "ad_fee", currency),
        cash_received=_amount(row, "cash_received", currency),
        settlement_amount=_amount(row, "settlement_amount", currency),
    )


@dataclass(frozen=True)
class _Entry:
    store_id: str
    line: ReconciliationLine
    expected: bool


def _entries(row: _Row, sign: SignSemantics) -> Iterator[_Entry]:
    currency = _currency(row)
    store = _text(row, "store_id")
    # A bare ledger amount is an actual posting. Never infer its expected counterpart.
    actual = "actual_amount" if "actual_amount" in row else "amount"
    for key in ("expected_amount", actual):
        amount = _amount(row, key, currency)
        if amount is None:
            continue
        line = ReconciliationLine(
            record_id=_text(row, "record_id"),
            order_no=_text(row, "order_no"),
            transaction_type=_text(row, "transaction_type"),
            currency=currency,
            period=_text(row, "period"),
            amount=amount,
            sign_semantics=sign,
            source_system="jun_commerce_erp",
            fee_rate_version=(
                _text(row, "fee_rate_version") if row.get("fee_rate_version") else None
            ),
            evidence_ref=_text(row, "evidence_ref") if row.get("evidence_ref") else "",
        )
        yield _Entry(store, line, key == "expected_amount")


@dataclass(frozen=True)
class ERPFinanceSnapshot:
    orders: tuple[OrderEconomicRecord, ...]
    entries: tuple[_Entry, ...]
    rates: tuple[ExchangeRate, ...]
    skipped_rows: int

    def by_order_no(self, order_no: str) -> tuple[OrderEconomicRecord, ...]:
        return tuple(r for r in self.orders if r.order_no == order_no)

    def by_period(self, period: str, store_id: str) -> tuple[OrderEconomicRecord, ...]:
        return tuple(
            r
            for r in self.orders
            if r.store_id == store_id and r.business_date.isoformat()[:7] == period
        )

    def _lines(self, period: str, store: str, expected: bool) -> tuple[ReconciliationLine, ...]:
        return tuple(
            e.line
            for e in self.entries
            if e.store_id == store and e.line.period == period and e.expected == expected
        )

    def expected_lines(self, period: str, store_id: str) -> tuple[ReconciliationLine, ...]:
        return self._lines(period, store_id, True)

    def actual_lines(self, period: str, store_id: str) -> tuple[ReconciliationLine, ...]:
        return self._lines(period, store_id, False)

    def by_date(self, fx_date: date) -> ExchangeRate | None:
        return self.by_pair(fx_date, "USD", "CNY")

    def by_pair(
        self, fx_date: date, base_currency: str, quote_currency: str
    ) -> ExchangeRate | None:
        matches = {
            r
            for r in self.rates
            if (r.fx_date, r.base_currency, r.quote_currency)
            == (fx_date, base_currency, quote_currency)
        }
        return matches.pop() if len(matches) == 1 else None


@dataclass(frozen=True)
class ERPFinanceSnapshotAdapter:
    client: JunCommerceERPAdapter

    def load(self, *, as_of: date | None = None) -> ERPFinanceSnapshot:
        orders = []
        entries: list[_Entry] = []
        rates = []
        skipped = 0
        for row in _rows(self.client.list_sales_orders):
            try:
                order = _order(row, as_of)
            except ValueError:
                order = None
            if order is None:
                skipped += 1
            else:
                orders.append(order)
        for read, sign in (
            (self.client.list_accounts_receivable, SignSemantics.RECEIVABLE),
            (self.client.list_accounts_payable, SignSemantics.DEDUCTION),
        ):
            for row in _rows(read):
                try:
                    lines = tuple(_entries(row, sign))
                except ValueError:
                    lines = ()
                if not lines:
                    skipped += 1
                entries.extend(lines)
        for row in _rows(self.client.list_exchange_rate_history):
            try:
                rates.append(parse_exchange_rate(row))
            except ValueError:
                skipped += 1
        return ERPFinanceSnapshot(tuple(orders), tuple(entries), tuple(rates), skipped)
