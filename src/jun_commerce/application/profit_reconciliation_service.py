from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

from jun_commerce.domain.profit_reconciliation import (
    CaliberSummary,
    DiscrepancyItem,
    DiscrepancyStatus,
    ExchangeRateRepository,
    MatchRecord,
    OrderEconomicRecord,
    OrderEconomicsRepository,
    ProfitBridgeResult,
    ReconciliationFeeRatePort,
    SettlementRepository,
    build_discrepancy_table,
    compute_profit_bridge,
    match_reconciliation_lines,
    rank_discrepancies,
    summarize_four_calibers,
)
from jun_commerce.domain.shared import RateConverter, StopReason


@dataclass(frozen=True)
class ReconciliationReport:
    period: str
    store_id: str
    as_of: date
    matches: tuple[MatchRecord, ...]
    discrepancies: tuple[DiscrepancyItem, ...]
    row_expansion_count: int
    pending_verification_count: int
    missing_fee_rate_count: int


@dataclass(frozen=True)
class ProfitReconciliationService:
    order_repo: OrderEconomicsRepository
    settlement_repo: SettlementRepository
    fx_repo: ExchangeRateRepository
    fee_rate_port: ReconciliationFeeRatePort | None = None
    converter: RateConverter | None = None

    def _bridge(self, record: OrderEconomicRecord) -> ProfitBridgeResult:
        fallback = None
        if record.cogs_cny is not None and record.fx_rate is None:
            fallback = self.fx_repo.by_date(record.business_date)
            # 由利润桥统一校验保存和查询所得汇率的观察日，保留停止原因。
        return compute_profit_bridge(record, fallback_fx_rate=fallback, converter=self.converter)

    def compute_order_profit_bridge(self, order_no: str) -> tuple[ProfitBridgeResult, ...]:
        return tuple(self._bridge(r) for r in self.order_repo.by_order_no(order_no))

    def summarize_order_calibers(self, order_no: str) -> tuple[tuple[CaliberSummary, ...], ...]:
        return tuple(
            summarize_four_calibers(r, bridge=self._bridge(r))
            for r in self.order_repo.by_order_no(order_no)
        )

    def reconcile_period(
        self,
        period: str,
        store_id: str,
        *,
        as_of: date,
        resolution_deadlines: Mapping[str, date] | None = None,
    ) -> ReconciliationReport:
        matches = match_reconciliation_lines(
            self.settlement_repo.expected_lines(period, store_id),
            self.settlement_repo.actual_lines(period, store_id),
        )
        items = build_discrepancy_table(
            matches,
            as_of=as_of,
            fee_rate_port=self.fee_rate_port,
            resolution_deadlines=resolution_deadlines,
        )
        currencies = {i.impact_amount.currency for i in items if i.impact_amount is not None}
        fx = self.fx_repo.by_date(as_of) if currencies == {"USD", "CNY"} else None
        if fx is not None and fx.fx_date > as_of:
            fx = None
        return ReconciliationReport(
            period=period,
            store_id=store_id,
            as_of=as_of,
            matches=matches,
            discrepancies=rank_discrepancies(items, fx_rate=fx),
            row_expansion_count=sum(m.row_expansion_flag for m in matches),
            pending_verification_count=sum(
                i.status is DiscrepancyStatus.PENDING_VERIFICATION for i in items
            ),
            missing_fee_rate_count=sum(
                i.next_evidence.startswith(StopReason.MISSING_FEE_RATE.value) for i in items
            ),
        )
