from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from math import gcd

from jun_commerce.domain.shared import (
    CurrencyMismatchError,
    ExchangeRate,
    InvalidExchangeRateError,
    MissingExchangeRateError,
    Money,
    MultiCurrencyConverter,
    RateConverter,
    StopReason,
    USDToCNYConverter,
    format_percentage,
    safe_ratio,
)

from .models import (
    CaliberPenetrationReport,
    CaliberSummary,
    CaliberType,
    DeductionScopeItem,
    DeductionScopeTable,
    DeductionStatus,
    FxMetadata,
    MultiSkuProfitSummary,
    OrderEconomicRecord,
    ProfitBridgeResult,
)


def convert_cny_cost_to_usd(
    cogs_cny: Money, fx_rate: ExchangeRate | None, *, converter: RateConverter | None = None
) -> tuple[Money, Decimal, FxMetadata]:
    if fx_rate is None:
        raise MissingExchangeRateError("historical rate, fx_source and fx_date required")
    if {fx_rate.base_currency, fx_rate.quote_currency} != {"USD", "CNY"}:
        raise InvalidExchangeRateError("expected a rate between USD and CNY")
    if cogs_cny.currency != "CNY":
        raise CurrencyMismatchError("expected CNY")
    if cogs_cny.cents < 0:
        raise ValueError("negative CNY cost")
    if converter is None:
        converter = USDToCNYConverter()
    amount, exact = converter.convert(cogs_cny, fx_rate)
    if not isinstance(exact, Decimal) or not exact.is_finite() or exact < 0:
        raise ValueError("expected finite nonnegative Decimal cost")
    if amount != Money.from_decimal(exact, "USD"):
        raise ValueError("inconsistent converted cost")
    return amount, exact, FxMetadata.from_exchange_rate(fx_rate)


@dataclass(frozen=True)
class SettlementProfitBridge(ProfitBridgeResult):
    exact_cost_cents_ratio: tuple[int, int] | None = None
    settlement_amount: Money | None = None


def compute_profit_bridge(
    record: OrderEconomicRecord,
    *,
    fallback_fx_rate: ExchangeRate | None = None,
    converter: RateConverter | None = None,
) -> ProfitBridgeResult:
    net = record.gross_sales - record.discount - record.refund
    cost = record.cogs_local or record.cogs_usd
    if record.cogs_local is not None and record.cogs_usd is not None and cost != record.cogs_usd:
        raise ValueError("cogs_local conflicts with cogs_usd")
    cost_ratio = (cost.cents, 1) if cost is not None else None
    metadata = None
    stop = None
    notes = []
    if record.cogs_cny is not None:
        fx = record.fx_rate if record.fx_rate is not None else fallback_fx_rate
        future_fx = fx is not None and fx.fx_date > record.as_of
        try:
            if future_fx:
                raise MissingExchangeRateError("future exchange rate")
            if net.currency == "USD" and converter is not None:
                converted, exact, metadata = convert_cny_cost_to_usd(
                    record.cogs_cny, fx, converter=converter
                )
            else:
                converted, exact = MultiCurrencyConverter().convert_to(
                    record.cogs_cny, net.currency, fx
                )
                if fx is not None and net.currency != "CNY":
                    metadata = FxMetadata.from_exchange_rate(fx)
        except MissingExchangeRateError:
            stop = StopReason.MISSING_FX
            cost = None
            cost_ratio = None
            notes.append(
                "汇率日期 fx_date 晚于观察日 as_of"
                if future_fx
                else "缺失历史汇率、来源 fx_source 或日期 fx_date，无法核定"
                + ("美元成本" if net.currency == "USD" else "成本")
            )
        else:
            if cost is not None and cost != converted:
                field = "cogs_local" if record.cogs_local is not None else "cogs_usd"
                raise ValueError(f"{field} conflicts with converted cogs_cny")
            cost = converted
            if metadata is None:
                cost_ratio = (cost.cents, 1)
            elif (
                net.currency != "USD"
                or converter is None
                or type(converter) in (USDToCNYConverter, MultiCurrencyConverter)
            ):
                fx_num, fx_den = metadata.rate.as_integer_ratio()
                if metadata.base_currency == "CNY":
                    cost_ratio = (record.cogs_cny.cents * fx_num, fx_den)
                else:
                    cost_ratio = (record.cogs_cny.cents * fx_den, fx_num)
            else:
                num, den = exact.as_integer_ratio()
                cost_ratio = (num * 100, den)
    if cost is not None and cost.currency != net.currency:
        raise CurrencyMismatchError("USD cost requires USD sales")

    platform, fulfillment, ads = record.platform_fee, record.fulfillment_fee, record.ad_fee
    deductions = (
        ("discount", record.discount),
        ("refund", record.refund),
        ("cogs_usd" if net.currency == "USD" else "cogs_converted", cost),
        ("platform_fee", platform),
        ("fulfillment_fee", fulfillment),
        ("ad_fee", ads),
    )
    scope = DeductionScopeTable(
        CaliberType.CONTRIBUTION_PROFIT,
        tuple(
            DeductionScopeItem(
                name,
                DeductionStatus.INCLUDED if amount is not None else DeductionStatus.UNKNOWN,
                amount,
                record.source_system,
            )
            for name, amount in deductions
        ),
    )
    profit_ratio = None
    profit = None
    rate = None
    if cost is None or platform is None or fulfillment is None or ads is None:
        notes.append("缺失成本或费用：" + "、".join(i.item_name for i in scope.unknown_items))
    else:
        other_cents = (net - platform - fulfillment - ads).cents
        cost_num, cost_den = cost_ratio or (cost.cents, 1)
        profit_num = other_cents * cost_den - cost_num
        divisor = gcd(profit_num, cost_den)
        profit_num, profit_den = profit_num // divisor, cost_den // divisor
        profit_ratio = (profit_num, profit_den)
        profit = profit_from_cents(profit_num, profit_den, net.currency)
        if net.cents > 0:
            rate = safe_ratio(profit_num, profit_den * net.cents)
    if net.cents <= 0:
        notes.append("净销售非正，无法计算贡献率")

    return SettlementProfitBridge(
        exact_cost_cents_ratio=cost_ratio,
        settlement_amount=record.settlement_amount,
        order_no=record.order_no,
        sku_key=record.sku_key,
        currency=net.currency,
        caliber_version=record.caliber_version,
        business_date=record.business_date,
        as_of=record.as_of,
        gross_sales=record.gross_sales,
        discount=record.discount,
        refund=record.refund,
        net_sales=net,
        cogs_usd=cost if cost is not None and cost.currency == "USD" else None,
        cogs_converted=cost,
        cogs_cny=record.cogs_cny,
        fx_metadata=metadata,
        platform_fee=platform,
        fulfillment_fee=fulfillment,
        ad_fee=ads,
        contribution_profit=profit,
        exact_profit_cents_ratio=profit_ratio,
        contribution_rate=rate,
        contribution_rate_display=format_percentage(rate, 2),
        deduction_scope=scope,
        stop_reason=stop,
        note="；".join(notes) or None,
    )


def meets_contribution_rate_threshold(
    result: ProfitBridgeResult, target_rate: Decimal
) -> bool | None:
    if not isinstance(target_rate, Decimal):
        raise TypeError("expected Decimal threshold")
    if not target_rate.is_finite():
        raise ValueError("non-finite threshold")
    if result.contribution_profit is None or result.net_sales.cents <= 0:
        return None
    num, denom = target_rate.as_integer_ratio()
    profit_num, profit_den = result.exact_profit_cents_ratio or (
        result.contribution_profit.cents,
        1,
    )
    return profit_num * denom >= num * profit_den * result.net_sales.cents


def _validate_snapshot(record: OrderEconomicRecord, bridge: ProfitBridgeResult) -> None:
    message = "利润桥快照与当前订单经济明细不一致"
    if (
        bridge.net_sales != record.gross_sales - record.discount - record.refund
        or getattr(bridge, "settlement_amount", None) != record.settlement_amount
    ):
        raise ValueError(message)
    shared_fields = (
        "order_no",
        "sku_key",
        "caliber_version",
        "business_date",
        "as_of",
        "gross_sales",
        "discount",
        "refund",
        "cogs_cny",
        "platform_fee",
        "fulfillment_fee",
        "ad_fee",
    )
    if any(getattr(record, key) != getattr(bridge, key) for key in shared_fields):
        raise ValueError(message)
    local = record.cogs_local or record.cogs_usd
    check_local = record.cogs_cny is None or (local is not None and bridge.stop_reason is None)
    if check_local and local != (bridge.cogs_converted or bridge.cogs_usd):
        raise ValueError(message)
    if bridge.currency == "USD" and check_local and local != bridge.cogs_usd:
        raise ValueError(message)
    if (
        record.cogs_cny is not None
        and bridge.currency != "CNY"
        and record.fx_rate is not None
        and not (
            record.fx_rate.fx_date > record.as_of
            and bridge.stop_reason is StopReason.MISSING_FX
            and bridge.fx_metadata is None
        )
        and bridge.fx_metadata != FxMetadata.from_exchange_rate(record.fx_rate)
    ):
        raise ValueError(message)


def summarize_four_calibers(
    record: OrderEconomicRecord,
    *,
    bridge: ProfitBridgeResult | None = None,
    fallback_fx_rate: ExchangeRate | None = None,
    converter: RateConverter | None = None,
) -> tuple[CaliberSummary, ...]:
    if bridge is None:
        bridge = compute_profit_bridge(
            record, fallback_fx_rate=fallback_fx_rate, converter=converter
        )
    else:
        _validate_snapshot(record, bridge)

    source = record.source_system
    items = bridge.deduction_scope.items

    def summary(
        caliber: CaliberType,
        definition: str,
        amount: Money | None,
        sources: tuple[str, ...],
        scope: DeductionScopeTable,
        note: str | None = None,
    ) -> CaliberSummary:
        evidence = ((source,) if source else ()) + sources
        return CaliberSummary(
            caliber,
            definition,
            amount,
            evidence,
            scope,
            record.caliber_version,
            record.business_date,
            record.as_of,
            note,
        )

    excluded = tuple(
        DeductionScopeItem(i.item_name, DeductionStatus.EXCLUDED, source=source) for i in items
    )
    receipt = record.cash_received - record.refund if record.cash_received is not None else None
    receipt_items = tuple(
        DeductionScopeItem("refund", DeductionStatus.INCLUDED, record.refund, source)
        if i.item_name == "refund"
        else i
        for i in excluded
    )
    # 结算总额无法证明平台逐项扣费情况。
    settlement_items = tuple(
        DeductionScopeItem(i.item_name, DeductionStatus.UNKNOWN, source=source) for i in items
    )
    profit_sources = ("gross_sales",) + tuple(i.item_name for i in items if i.amount is not None)
    if bridge.fx_metadata is not None:
        profit_sources += ("cogs_cny", bridge.fx_metadata.fx_source)
    return (
        summary(
            CaliberType.ORDER_GMV,
            "订单额：扣除折扣和退款前的标价销售额",
            record.gross_sales,
            ("gross_sales",),
            DeductionScopeTable(CaliberType.ORDER_GMV, excluded),
        ),
        summary(
            CaliberType.NET_RECEIPT,
            "净实收：收款减已退款",
            receipt,
            ("cash_received", "refund"),
            DeductionScopeTable(CaliberType.NET_RECEIPT, receipt_items),
            "缺失 cash_received" if receipt is None else None,
        ),
        summary(
            CaliberType.CONTRIBUTION_PROFIT,
            "贡献利润：净销售减商品成本、平台费、履约费和广告费",
            bridge.contribution_profit,
            profit_sources,
            bridge.deduction_scope,
            bridge.note,
        ),
        summary(
            CaliberType.SETTLEMENT,
            "结算：平台应付或实付金额",
            record.settlement_amount,
            ("settlement_amount",),
            DeductionScopeTable(CaliberType.SETTLEMENT, settlement_items),
            "缺失 settlement_amount" if record.settlement_amount is None else None,
        ),
    )


def _merged_scope(bridges: Sequence[ProfitBridgeResult]) -> tuple[DeductionScopeItem, ...]:
    statuses: dict[str, list[DeductionStatus]] = {}
    for bridge in bridges:
        for item in bridge.deduction_scope.items:
            statuses.setdefault(item.item_name.strip(), []).append(item.status)

    result = []
    for name, values in statuses.items():
        if len(values) != len(bridges) or DeductionStatus.UNKNOWN in values:
            status = DeductionStatus.UNKNOWN
        elif DeductionStatus.EXCLUDED in values:
            status = DeductionStatus.EXCLUDED
        else:
            status = DeductionStatus.INCLUDED
        result.append(DeductionScopeItem(name, status))
    return tuple(result)


@dataclass(frozen=True)
class ExactMultiSkuSummary(MultiSkuProfitSummary):
    exact_profit_cents_ratio: tuple[int, int] | None = None
    settlement_amount: Money | None = None
    cogs_usd: Money | None = None
    cogs_converted: Money | None = None


def profit_from_cents(numerator: int, denominator: int, currency: str) -> Money:
    amount = safe_ratio(numerator, denominator * 100)
    assert amount is not None
    return Money.from_decimal(amount, currency)


def _sum_cents(ratios: Sequence[tuple[int, int]]) -> tuple[int, int]:
    total_num, total_den = 0, 1
    for num, den in ratios:
        if den == 0:
            raise ZeroDivisionError("金额分母不能为零")
        if den < 0:
            num, den = -num, -den
        # 按最小公倍数通分，每次累加后约分，保留精确分币数。
        common = gcd(total_den, den)
        total_num = total_num * (den // common) + num * (total_den // common)
        total_den *= den // common
        divisor = gcd(total_num, total_den)
        total_num //= divisor
        total_den //= divisor
    return total_num, total_den


def _complete_total(amounts: Sequence[Money | None], currency: str) -> Money | None:
    cents = 0
    for amount in amounts:
        if amount is None or amount.currency != currency:
            return None
        cents += amount.cents
    return Money(cents, currency)


def compute_multi_sku_contribution(
    bridges: Sequence[ProfitBridgeResult],
) -> MultiSkuProfitSummary:
    if not bridges:
        raise ValueError("at least one profit bridge required")

    currencies = {b.currency for b in bridges}
    versions = {b.caliber_version for b in bridges}
    incomplete = tuple(
        dict.fromkeys(
            b.sku_key for b in bridges if b.net_sales is None or b.contribution_profit is None
        )
    )
    reasons = []
    if len(currencies) != 1:
        reasons.append("跨币种不可合并")
    if len(versions) != 1:
        reasons.append("跨口径版本不可合并")

    net = profit = rate = None
    exact_ratio = None
    settlement = cost = None
    if not reasons:
        currency = bridges[0].currency
        settlement = _complete_total(
            [getattr(b, "settlement_amount", None) for b in bridges], currency
        )
        cost_ratios = [
            getattr(b, "exact_cost_cents_ratio", None) or (value.cents, 1)
            for b in bridges
            if (value := b.cogs_converted or b.cogs_usd) is not None and value.currency == currency
        ]
        if len(cost_ratios) == len(bridges):
            num, den = _sum_cents(cost_ratios)
            cents = (2 * abs(num) + den) // (2 * den)
            cost = Money(cents if num >= 0 else -cents, currency)
        if all(b.net_sales is not None for b in bridges):
            net = sum((b.net_sales for b in bridges), Money(0, currency))
        if incomplete:
            reasons.append("部分 SKU 缺少净销售、成本、费用或历史汇率，无法合计贡献利润")
        elif net is not None:
            exact_ratio = _sum_cents(
                [
                    b.exact_profit_cents_ratio or (b.contribution_profit.cents, 1)
                    for b in bridges
                    if b.contribution_profit is not None
                ]
            )
            profit = profit_from_cents(*exact_ratio, currency)
            if net.cents <= 0:
                reasons.append("合计净销售非正，无法计算贡献率")
            else:
                numerator, denominator = exact_ratio
                rate = safe_ratio(numerator, denominator * net.cents)

    return ExactMultiSkuSummary(
        settlement_amount=settlement,
        cogs_usd=cost if cost is not None and cost.currency == "USD" else None,
        cogs_converted=cost,
        exact_profit_cents_ratio=exact_ratio,
        sku_keys=tuple(dict.fromkeys(b.sku_key for b in bridges)),
        currency=bridges[0].currency if len(currencies) == 1 else "",
        caliber_version=bridges[0].caliber_version if len(versions) == 1 else "",
        total_net_sales=net,
        total_contribution_profit=profit,
        contribution_rate=rate,
        contribution_rate_display=format_percentage(rate, 2),
        deduction_scope=_merged_scope(bridges),
        missing_or_blocked_reason="；".join(reasons) or None,
        incomplete_sku_keys=incomplete,
    )


def analyze_caliber_penetration(
    records: Sequence[OrderEconomicRecord],
    *,
    missing_order_nos: Sequence[str] = (),
    bridges: Sequence[ProfitBridgeResult] | None = None,
    report_caliber_name: str = "线上报表贡献利润口径",
    management_caliber_name: str = "管理/课堂贡献利润口径",
) -> CaliberPenetrationReport:
    orders = dict.fromkeys(r.order_no for r in records)
    orders.update(dict.fromkeys(missing_order_nos))
    missing = set(missing_order_nos)
    has_cost = has_settlement = bool(records) and not missing
    if bridges is None:
        bridges = tuple(compute_profit_bridge(record) for record in records)
    for record, bridge in zip(records, bridges, strict=True):
        try:
            _validate_snapshot(record, bridge)
        except CurrencyMismatchError as exc:
            raise ValueError("利润桥快照与当前订单经济明细不一致") from exc
        if bridge.cogs_converted is None and bridge.cogs_usd is None:
            has_cost = False
        if record.settlement_amount is None:
            has_settlement = False
        if record.settlement_amount is None or bridge.contribution_profit is None:
            missing.add(record.order_no)

    backfill = tuple(order for order in orders if order in missing)
    warning = None
    if backfill:
        warning = "缺失经济明细，需补齐后再核算。禁止将缺失成本按 0 计算并视为完整利润。"
    elif not orders:
        warning = "无订单明细，无法确认完整利润。"

    included, unknown = DeductionStatus.INCLUDED, DeductionStatus.UNKNOWN
    return CaliberPenetrationReport(
        report_caliber_name=report_caliber_name,
        management_caliber_name=management_caliber_name,
        caliber_differences=(
            f"{report_caliber_name} = 净结算 − 按历史汇率折算的售出成本。",
            f"线上报表可能未扣广告、头程与管理费，与{management_caliber_name}不可直接对比。",
        ),
        total_orders=len(orders),
        complete_orders=len(orders) - len(backfill),
        missing_detail_count=len(backfill),
        orders_requiring_backfill=backfill,
        deduction_scope=(
            DeductionScopeItem("settlement_amount", included if has_settlement else unknown),
            DeductionScopeItem(
                "cogs_usd" if all(b.currency == "USD" for b in bridges) else "cogs_converted",
                included if has_cost else unknown,
            ),
            DeductionScopeItem("ad_fee", unknown, note="净结算可能未扣广告费"),
            DeductionScopeItem("first_leg_freight", unknown, note="净结算可能未扣头程"),
            DeductionScopeItem("management_fee", unknown, note="净结算可能未扣管理费"),
        ),
        complete_profit_available=bool(orders) and not backfill,
        warning=warning,
    )
