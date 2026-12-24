from __future__ import annotations

from decimal import Decimal
from math import gcd

from jun_commerce.domain.shared import (
    CurrencyMismatchError,
    ExchangeRate,
    MissingExchangeRateError,
    Money,
    RateConverter,
    StopReason,
    USDToCNYConverter,
    format_percentage,
    safe_ratio,
)

from .models import (
    CaliberSummary,
    CaliberType,
    DeductionScopeItem,
    DeductionScopeTable,
    DeductionStatus,
    FxMetadata,
    OrderEconomicRecord,
    ProfitBridgeResult,
)


def convert_cny_cost_to_usd(
    cogs_cny: Money, fx_rate: ExchangeRate | None, *, converter: RateConverter | None = None
) -> tuple[Money, Decimal, FxMetadata]:
    if fx_rate is None:
        raise MissingExchangeRateError("historical rate, fx_source and fx_date required")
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


def compute_profit_bridge(
    record: OrderEconomicRecord,
    *,
    fallback_fx_rate: ExchangeRate | None = None,
    converter: RateConverter | None = None,
) -> ProfitBridgeResult:
    net = record.gross_sales - record.discount - record.refund
    cost = record.cogs_usd
    cost_ratio = None
    metadata = None
    stop = None
    notes = []
    if record.cogs_cny is not None:
        fx = record.fx_rate if record.fx_rate is not None else fallback_fx_rate
        future_fx = fx is not None and fx.fx_date > record.as_of
        try:
            converted, exact, metadata = convert_cny_cost_to_usd(
                record.cogs_cny, None if future_fx else fx, converter=converter
            )
        except MissingExchangeRateError:
            stop = StopReason.MISSING_FX
            cost = None
            notes.append(
                "汇率日期 fx_date 晚于观察日 as_of"
                if future_fx
                else "缺失历史汇率、来源 fx_source 或日期 fx_date，无法核定美元成本"
            )
        else:
            if cost is not None and cost != converted:
                raise ValueError("cogs_usd conflicts with converted cogs_cny")
            cost = converted
            if converter is None or type(converter) is USDToCNYConverter:
                fx_num, fx_den = metadata.rate.as_integer_ratio()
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
        ("cogs_usd", cost),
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
        amount = safe_ratio(profit_num, profit_den * 100)
        assert amount is not None
        profit = Money.from_decimal(amount, net.currency)
        if net.cents > 0:
            rate = safe_ratio(profit_num, profit_den * net.cents)
    if net.cents <= 0:
        notes.append("净销售非正，无法计算贡献率")

    return ProfitBridgeResult(
        order_no=record.order_no,
        currency=net.currency,
        caliber_version=record.caliber_version,
        business_date=record.business_date,
        as_of=record.as_of,
        gross_sales=record.gross_sales,
        discount=record.discount,
        refund=record.refund,
        net_sales=net,
        cogs_usd=cost,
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
        shared_fields = (
            "order_no",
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
            raise ValueError("bridge belongs to a different order or snapshot")
        check_usd = record.cogs_cny is None or (
            record.cogs_usd is not None and bridge.stop_reason is None
        )
        if check_usd and record.cogs_usd != bridge.cogs_usd:
            raise ValueError("bridge cost differs from order")
        if (
            record.cogs_cny is not None
            and record.fx_rate is not None
            and not (
                record.fx_rate.fx_date > record.as_of
                and bridge.stop_reason is StopReason.MISSING_FX
                and bridge.fx_metadata is None
            )
            and bridge.fx_metadata != FxMetadata.from_exchange_rate(record.fx_rate)
        ):
            raise ValueError("bridge does not use the saved rate")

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
