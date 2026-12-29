"""Read-only adapters for imported planning evidence."""

from collections.abc import Sequence
from datetime import date

from jun_commerce.domain.procurement_v2.models import SkuCrossModuleFact, ToolInvestigationRecord
from jun_commerce.domain.shared.fx import ExchangeRate
from jun_commerce.domain.shared.money import Money
from jun_commerce.infrastructure.erp import JunCommerceERPAdapter, parse_exchange_rate
from jun_commerce.infrastructure.erp.procurement_snapshot import Snapshot, screen_prices


class ERPExchangeRates:
    def __init__(self, erp: JunCommerceERPAdapter) -> None:
        self.erp = erp

    def get_rate(
        self, base_currency: str, quote_currency: str, as_of: date | None = None
    ) -> ExchangeRate | None:
        if (base_currency, quote_currency) != ("USD", "CNY"):
            return None
        day = as_of or date.today()
        rows = self.erp.list_exchange_rate_history()["items"]
        if not isinstance(rows, list):
            raise ValueError("Invalid FX history")
        rates = [
            parse_exchange_rate(row)
            for row in rows
            if isinstance(row, dict)
            and row.get("date") == day.isoformat()
            and row.get("base_currency") == base_currency
            and row.get("quote_currency") == quote_currency
        ]
        if len(set(rates)) > 1:
            raise ValueError("Conflicting exchange rates")
        return rates[0] if rates else None


class SnapshotProcurementV2DataPort:
    def __init__(
        self, snapshot: Snapshot, store_name: str | None = None, fx: ExchangeRate | None = None
    ) -> None:
        self.fx = fx
        self.snapshot = snapshot
        self.store_name = store_name

    def with_fx(self, fx: ExchangeRate) -> "SnapshotProcurementV2DataPort":
        return SnapshotProcurementV2DataPort(self.snapshot, self.store_name, fx)

    def list_sku_facts(
        self, as_of: date, sku_keys: Sequence[str] | None = None
    ) -> tuple[SkuCrossModuleFact, ...]:
        facts = []
        for p in self.snapshot.products:
            if (
                (self.store_name is not None and self.store_name != p.store_name)
                or (sku_keys is not None and p.sku not in sku_keys)
                or p.as_of > as_of
            ):
                continue
            candidates = [
                q.candidate()
                for q in p.offers
                if (not q.valid_from or q.valid_from <= as_of)
                and (not q.valid_to or q.valid_to >= as_of)
            ]
            winner = screen_prices(candidates, fx=self.fx).selected
            facts.append(
                SkuCrossModuleFact(
                    sku_key=p.sku,
                    as_of=as_of,
                    daily_sales=p.daily_sales,
                    baseline_daily_sales=None,
                    available_qty=p.local_available + p.fba_available,
                    in_transit=(),
                    unit_cost=winner.unit_price if winner else None,
                    unit_profit=Money(p.unit_profit_cents, p.cost_currency)
                    if p.unit_profit_cents is not None
                    else None,
                    gross_margin_rate=p.gross_margin_rate,
                    moq=max(p.moq, winner.moq) if winner else p.moq,
                    carton_qty=p.carton,
                    lead_time_days=winner.lead_time_days if winner else None,
                    safety_days=p.safety_days,
                    supplier_id=winner.supplier_id if winner else None,
                    supplier_compliant=winner is not None,
                    evidence_updated_at=p.as_of.isoformat(),
                )
            )
        return tuple(facts)

    def investigate_sales_spike(
        self, sku_key: str, as_of: date
    ) -> tuple[ToolInvestigationRecord, ...]:
        return ()
