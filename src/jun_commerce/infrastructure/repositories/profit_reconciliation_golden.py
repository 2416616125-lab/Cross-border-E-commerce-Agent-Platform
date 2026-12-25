"""离线利润桥与对账快照，金额只接受十进制字符串。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import NoReturn

from jun_commerce.application import ProfitReconciliationService
from jun_commerce.domain.profit_reconciliation import (
    CaliberType,
    EvidenceCompleteness,
    OrderEconomicRecord,
    ReconciliationLine,
    SignSemantics,
)
from jun_commerce.domain.profit_reconciliation.ports import FeeScheduleScope
from jun_commerce.domain.shared import ExchangeRate, Money, StopReason

from .profit_reconciliation_memory import (
    InMemoryExchangeRateRepository,
    InMemoryOrderEconomicsRepository,
    InMemoryReconciliationFeeRatePort,
    InMemorySettlementRepository,
)

DEFAULT_PROFIT_RECONCILIATION_GOLDEN_DIR = (
    Path(__file__).resolve().parents[4] / "data/golden/profit_reconciliation"
)
Row = dict[str, object]
Validity = dict[str, tuple[date, date | None]]


@dataclass(frozen=True)
class GoldenProfitBridgeCase:
    order: OrderEconomicRecord
    net_sales: Money
    cogs_usd: Money | None
    contribution_profit: Money | None
    contribution_rate_display: str | None
    stop_reason: StopReason | None
    unknown_items: tuple[str, ...]
    calibers: dict[CaliberType, Money] | None


@dataclass(frozen=True)
class GoldenDifference:
    order_no: str
    difference: Money | None
    evidence: EvidenceCompleteness


@dataclass(frozen=True)
class GoldenReconciliationCase:
    period: str
    store_id: str
    as_of: date
    resolution_deadlines: dict[str, date]
    expected_lines: tuple[ReconciliationLine, ...]
    actual_lines: tuple[ReconciliationLine, ...]
    ranked_differences: tuple[GoldenDifference, ...]


def _reject(raw: str) -> NoReturn:
    raise ValueError(f"Unexpected JSON number: {raw}")


def _unique(pairs: list[tuple[str, object]]) -> Row:
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return row


def _row(value: object, fields: str = "") -> Row:
    if not isinstance(value, dict) or (fields and set(value) != set(fields.split())):
        raise ValueError(f"Expected object with fields {fields}")
    return value


def _read(path: Path) -> Row:
    data = json.loads(
        path.read_text(encoding="utf-8"),
        parse_float=_reject,
        parse_int=_reject,
        parse_constant=_reject,
        object_pairs_hook=_unique,
    )
    return _row(data)


def _array(value: object) -> list[object]:
    if not isinstance(value, list):
        raise ValueError("Expected array")
    return value


def _text(value: object) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError("Expected nonblank string")
    return value


def _date(value: object) -> date:
    day = date.fromisoformat(_text(value))
    if day.isoformat() != value:
        raise ValueError("Expected YYYY-MM-DD")
    return day


def _money(value: object, currency: str = "USD") -> Money:
    raw = _text(value)
    if not re.fullmatch(r"-?[0-9]+(?:\.[0-9]{1,2})?", raw):
        raise ValueError("Expected decimal amount in whole cents")
    return Money.from_str(raw, currency)


def _optional_money(value: object) -> Money | None:
    return None if value is None else _money(value)


def _order(value: object) -> OrderEconomicRecord:
    row = _row(
        value,
        "order_no store_id sku_key business_date as_of caliber_version source_system "
        "gross_sales discount refund cogs_cny fx_rate fx_date fx_source platform_fee "
        "fulfillment_fee ad_fee cash_received settlement_amount",
    )
    fx = None
    if any(row[k] is not None for k in ("fx_rate", "fx_date", "fx_source")):
        rate = _text(row["fx_rate"])
        if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", rate):
            raise ValueError("Expected decimal exchange rate")
        fx = ExchangeRate.create(rate, _date(row["fx_date"]), _text(row["fx_source"]))
    return OrderEconomicRecord(
        order_no=_text(row["order_no"]),
        store_id=_text(row["store_id"]),
        sku_key=_text(row["sku_key"]),
        business_date=_date(row["business_date"]),
        as_of=_date(row["as_of"]),
        caliber_version=_text(row["caliber_version"]),
        source_system=_text(row["source_system"]),
        gross_sales=_money(row["gross_sales"]),
        discount=_money(row["discount"]),
        refund=_money(row["refund"]),
        cogs_cny=_money(row["cogs_cny"], "CNY"),
        fx_rate=fx,
        platform_fee=_optional_money(row["platform_fee"]),
        fulfillment_fee=_optional_money(row["fulfillment_fee"]),
        ad_fee=_optional_money(row["ad_fee"]),
        cash_received=_optional_money(row["cash_received"]),
        settlement_amount=_optional_money(row["settlement_amount"]),
    )


def load_profit_bridge_cases(
    directory: Path = DEFAULT_PROFIT_RECONCILIATION_GOLDEN_DIR,
) -> dict[str, GoldenProfitBridgeCase]:
    cases: dict[str, GoldenProfitBridgeCase] = {}
    for name, raw in _read(directory / "profit_bridge_cases.json").items():
        row = _row(raw, "order expected")
        expected = _row(row["expected"]).copy()
        calibers = None
        if "calibers" in expected:
            amounts = _row(expected.pop("calibers"), " ".join(c.value for c in CaliberType))
            calibers = {c: _money(amounts[c.value]) for c in CaliberType}
        _row(
            expected,
            "net_sales cogs_usd contribution_profit contribution_rate_display "
            "stop_reason unknown_items",
        )
        display = expected["contribution_rate_display"]
        if display is not None and not re.fullmatch(r"-?[0-9]+\.[0-9]{2}%", _text(display)):
            raise ValueError("Expected percentage")
        stop = expected["stop_reason"]
        cases[_text(name)] = GoldenProfitBridgeCase(
            _order(row["order"]),
            _money(expected["net_sales"]),
            _optional_money(expected["cogs_usd"]),
            _optional_money(expected["contribution_profit"]),
            None if display is None else _text(display),
            None if stop is None else StopReason(_text(stop)),
            tuple(_text(item) for item in _array(expected["unknown_items"])),
            calibers,
        )
    if not cases or len({c.order.order_no for c in cases.values()}) != len(cases):
        raise ValueError("Expected distinct profit orders")
    return cases


def _lines(value: object, period: str, source: str) -> tuple[ReconciliationLine, ...]:
    lines = []
    for raw in _array(value):
        row = _row(
            raw,
            "record_id order_no transaction_type currency amount sign_semantics fee_rate_version",
        )
        version = row["fee_rate_version"]
        currency = _text(row["currency"])
        record_id = _text(row["record_id"])
        lines.append(
            ReconciliationLine(
                record_id,
                _text(row["order_no"]),
                _text(row["transaction_type"]),
                currency,
                period,
                _money(row["amount"], currency),
                SignSemantics(_text(row["sign_semantics"])),
                None if version is None else _text(version),
                source,
                f"{source}/{record_id}",
            )
        )
    if len({line.record_id for line in lines}) != len(lines):
        raise ValueError("duplicate record_id")
    return tuple(lines)


def _difference(value: object) -> GoldenDifference:
    row = _row(value, "order_no difference evidence")
    return GoldenDifference(
        _text(row["order_no"]),
        _optional_money(row["difference"]),
        EvidenceCompleteness(_text(row["evidence"])),
    )


def _reconciliation(
    directory: Path,
) -> tuple[InMemoryReconciliationFeeRatePort, dict[str, GoldenReconciliationCase]]:
    data = _row(_read(directory / "reconciliation_cases.json"), "validity cases")
    validity: Validity = {}
    scopes: list[FeeScheduleScope] = []
    for version, raw in _row(data["validity"]).items():
        interval = _row(raw)
        _row(interval, "start end scopes" if "scopes" in interval else "start end")
        start = _date(interval["start"])
        end = None if interval["end"] is None else _date(interval["end"])
        if end is not None and end < start:
            raise ValueError("Invalid fee validity interval")
        validity[_text(version)] = start, end
        for entry in _array(interval.get("scopes", [])):
            scope = _row(entry, "region fee_type size_weight_tier")
            scopes.append(
                FeeScheduleScope(
                    version,
                    _text(scope["region"]),
                    _text(scope["fee_type"]),
                    _text(scope["size_weight_tier"]),
                )
            )
    cases: dict[str, GoldenReconciliationCase] = {}
    for name, raw in _row(data["cases"]).items():
        row = _row(
            raw,
            "period store_id as_of resolution_deadlines expected_lines actual_lines "
            "ranked_differences",
        )
        period = _text(row["period"])
        _date(period + "-01")
        deadlines = _row(row["resolution_deadlines"])
        cases[_text(name)] = GoldenReconciliationCase(
            period,
            _text(row["store_id"]),
            _date(row["as_of"]),
            {_text(k): _date(v) for k, v in deadlines.items()},
            _lines(row["expected_lines"], period, "orders"),
            _lines(row["actual_lines"], period, "settlements"),
            tuple(_difference(item) for item in _array(row["ranked_differences"])),
        )
    if not cases or len({(c.period, c.store_id) for c in cases.values()}) != len(cases):
        raise ValueError("Expected distinct settlement batches")
    return InMemoryReconciliationFeeRatePort(validity, scopes=scopes), cases


def load_reconciliation_cases(
    directory: Path = DEFAULT_PROFIT_RECONCILIATION_GOLDEN_DIR,
) -> dict[str, GoldenReconciliationCase]:
    return _reconciliation(directory)[1]


def build_profit_service_from_golden(
    directory: Path = DEFAULT_PROFIT_RECONCILIATION_GOLDEN_DIR,
) -> ProfitReconciliationService:
    orders = load_profit_bridge_cases(directory)
    fee_rates, cases = _reconciliation(directory)
    return ProfitReconciliationService(
        InMemoryOrderEconomicsRepository([c.order for c in orders.values()]),
        InMemorySettlementRepository(
            {(c.period, c.store_id): c.expected_lines for c in cases.values()},
            {(c.period, c.store_id): c.actual_lines for c in cases.values()},
        ),
        # 汇率随订单保存，避免同日不同情景互相污染。
        InMemoryExchangeRateRepository(),
        fee_rates,
    )
