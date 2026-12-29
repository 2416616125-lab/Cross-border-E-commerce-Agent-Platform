"""Read a server-selected export. Never fall back to demo data on import errors."""

import json
import os
from collections import OrderedDict
from dataclasses import replace
from datetime import date
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

from pydantic import Field, model_validator

from jun_commerce.application.operations.reporting import (
    OrderLine,
    Period,
    ProductPlan,
    Settlement,
    SharedFee,
    Shop,
    Traffic,
    allocate,
)
from jun_commerce.application.operations.statements import identity
from jun_commerce.domain.ads_operations import AdTrafficFact, BusinessModel, SearchTermReviewPolicy
from jun_commerce.domain.profit_reconciliation import (
    ReconciliationLine,
    RefundDisposalType,
    SignSemantics,
)
from jun_commerce.domain.profit_reconciliation.ports import FeeScheduleScope
from jun_commerce.domain.shared import ExchangeRate, Money
from jun_commerce.domain.shared.currencies import CURRENCY_CODES
from jun_commerce.infrastructure.repositories.ads_operations_golden import (
    GoldenAdTrafficCase,
    GoldenDimensionCase,
    load_ad_traffic_cases,
    load_ads_p1_cases,
)
from jun_commerce.infrastructure.repositories.profit_reconciliation_golden import (
    build_profit_service_from_golden,
    load_profit_bridge_cases,
    load_reconciliation_cases,
)
from jun_commerce.infrastructure.repositories.profit_reconciliation_memory import (
    InMemoryReconciliationFeeRatePort,
)

from . import schemas as s

SAMPLE = Path(__file__).resolve().parents[4] / "data/golden/operations.json"


class ReturnRecord(s.RequestModel):
    return_id: s.Text
    refund_type: RefundDisposalType
    inspection_record_id: s.Text | None = None
    inventory_disposal_record_id: s.Text | None = None
    cost_reversal_evidence: s.Text | None = None


class ImportedLine(s.RequestModel):
    id: s.Text
    quantity: int = Field(strict=True, gt=0)
    source: s.Text
    refund_evidence: ReturnRecord | None = None
    detail: s.ProfitDetailRequest
    cogs_local: str | None = Field(default=None, pattern=r"^\d{1,15}(\.\d{1,2})?$")


class Posting(s.RequestModel):
    record_id: s.Text
    order_no: s.Text
    transaction_type: s.Text
    amount: str = Field(pattern=r"^\d{1,15}(\.\d{1,2})?$")
    sign: SignSemantics
    fee_rate_version: s.Text | None = None
    evidence_ref: s.Text

    def to_line(self, period: str, source: str, currency: str) -> ReconciliationLine:
        return ReconciliationLine(
            self.record_id,
            self.order_no,
            self.transaction_type,
            currency,
            period,
            Money.from_str(self.amount, currency),
            self.sign,
            self.fee_rate_version,
            source,
            self.evidence_ref,
        )


class Receipt(s.RequestModel):
    id: s.Text
    date: date
    amount: str = Field(pattern=r"^-?\d{1,15}(\.\d{1,2})?$")


class Batch(s.RequestModel):
    id: s.Text
    start: date
    end: date
    due: date | None = None
    expected: list[Posting]
    actual: list[Posting]
    bank: list[Receipt] = []

    def to_batch(self, cutoff: date, currency: str) -> Settlement:
        if self.end > cutoff or any(r.date > cutoff for r in self.bank):
            raise ValueError("statement after cutoff")
        month = self.end.strftime("%Y-%m")
        return Settlement(
            self.id,
            Period(self.start, self.end),
            tuple(p.to_line(month, "订单", currency) for p in self.expected),
            tuple(p.to_line(month, "平台", currency) for p in self.actual),
            tuple((r.id, r.date, Money.from_str(r.amount, currency).cents) for r in self.bank),
            self.due,
            {},
        )


class FeeRule(s.RequestModel):
    version: s.Text
    region: s.Text
    fee_type: s.Text
    spec: s.Text
    start: date
    end: date | None = None


class Inventory(s.RequestModel):
    mode: BusinessModel
    goal: s.Text
    inventory: int = Field(ge=0, strict=True)
    daily_units: Decimal = Field(ge=0, allow_inf_nan=False)
    incoming: int = Field(ge=0, strict=True)
    eta: date | None = None


class CampaignLine(s.RequestModel):
    fact_id: s.Text
    business_date: date
    campaign_id: s.Text
    sku: s.Text
    currency: s.Text | None
    attribution_window_days: int | None = Field(strict=True, le=365)
    impressions: int = Field(strict=True, ge=0)
    clicks: int = Field(strict=True, ge=0)
    attributed_orders: int = Field(strict=True, ge=0)
    spend_cents: int = Field(strict=True, ge=0)
    attributed_sales_cents: int = Field(strict=True, ge=0)
    keyword_text: s.Text | None = None
    match_type: s.Text | None = None
    search_term: s.Text | None = None
    placement: s.Text | None = None


class ApprovalFX(s.RequestModel):
    base_currency: str = "USD"
    quote_currency: str = "CNY"
    rate: Decimal = Field(gt=0, allow_inf_nan=False)
    day: date
    source: s.Text


class SharedCharge(s.RequestModel):
    reference: s.Text
    field: Literal["platform_fee", "fulfillment_fee", "ad_fee"]
    amount: str = Field(pattern=r"^\d{1,15}(\.\d{1,2})?$")
    basis: s.Text
    weights: dict[s.Text, Annotated[int, Field(strict=True, gt=0)]] = Field(min_length=1)


class StoreSearchPolicy(s.AdsReviewPolicy):
    incompatible_attributes_by_sku: dict[s.Text, tuple[s.Text, ...]] = Field(default_factory=dict)


class StoreInput(s.RequestModel):
    store_id: s.Text
    name: s.Text
    currency: str = "USD"
    caliber_version: s.Text
    as_of: date
    start: date
    end: date
    coverage_from: date
    coverage_to: date
    access: list[s.Text]
    products: dict[s.Text, s.Text]
    orders: list[dict[str, object]]
    shared_fees: list[SharedCharge] = []
    batches: list[Batch] = []
    fee_schedules: list[FeeRule] = []
    ads: list[CampaignLine] = []
    expected_campaigns: list[s.Text] = []
    brand_terms: list[s.Text] = []
    approval_fx: ApprovalFX | None = None
    plans: dict[s.Text, Inventory] = {}
    targets: dict[Literal["profit_rate_bps", "acos_bps"], int] = {}
    search_policy: StoreSearchPolicy | None = None

    def traffic(self) -> Traffic | None:
        policy = self.search_policy
        by_sku = policy.incompatible_attributes_by_sku if policy else {}
        if by_sku.keys() - self.products.keys():
            raise ValueError("unknown search policy SKU")
        if not (self.ads or self.plans or self.expected_campaigns or self.targets):
            return None
        facts = tuple(AdTrafficFact(store_id=self.store_id, **v.model_dump()) for v in self.ads)
        if len({v.fact_id for v in facts}) != len(facts):
            raise ValueError("duplicate traffic fact")
        if (set(self.plans) | {v.sku for v in facts}) - self.products.keys():
            raise ValueError("unknown SKU")
        plans = {sku: ProductPlan(**item.model_dump()) for sku, item in self.plans.items()}
        return Traffic(
            facts,
            tuple(self.brand_terms),
            tuple(self.expected_campaigns),
            plans,
            {key: value for key, value in self.targets.items()},
            SearchTermReviewPolicy(**policy.model_dump(exclude={"incompatible_attributes_by_sku"}))
            if policy
            else None,
            by_sku.copy(),
        )

    @model_validator(mode="after")
    def valid_dates(self) -> "StoreInput":
        if self.currency not in CURRENCY_CODES:
            raise ValueError("invalid store currency")
        if (
            (self.end - self.start).days >= 366
            or not self.coverage_from <= self.start <= self.end <= self.coverage_to <= self.as_of
        ):
            raise ValueError("invalid source dates")
        return self

    def shop(self) -> Shop:
        fx = self.approval_fx
        if fx and fx.day > self.as_of:
            raise ValueError("future risk conversion")
        rate = (
            ExchangeRate(fx.rate, fx.day, fx.source, fx.base_currency, fx.quote_currency)
            if fx
            else None
        )
        rows = []
        seen = set()
        for raw in self.orders:
            detail = raw.copy()
            meta: dict[str, object] = {
                k: detail.pop(k)
                for k in ("id", "quantity", "source", "refund_evidence")
                if k in detail
            }
            fields = dict(
                store_id=self.store_id, caliber_version=self.caliber_version, as_of=self.as_of
            )
            if fields.keys() & detail.keys():
                raise ValueError("order cannot override store scope")
            if self.currency != "USD" and "cogs_usd" in detail:
                raise ValueError("USD cost requires explicit FX conversion for non-USD store")
            if "cogs_local" in detail:
                if "cogs_usd" in detail or detail.get("cogs_cny") is not None:
                    raise ValueError("duplicate cost columns")
                meta["cogs_local"] = detail.pop("cogs_local")
            line = ImportedLine.model_validate(dict(**meta, detail=detail | fields))
            record = replace(line.detail.record(), source_system=line.source)
            cost = (
                Money.from_str(line.cogs_local, self.currency)
                if line.cogs_local is not None
                else None
            )
            if self.currency == "USD":
                if cost is not None:
                    record = replace(record, cogs_local=cost)
            else:
                if record.cogs_cny is not None:
                    # Order-level rates have an implicit USD/CNY pair.
                    if (
                        any((line.detail.fx_rate, line.detail.fx_source, line.detail.fx_date))
                        or rate is None
                        or (rate.base_currency, rate.quote_currency)
                        not in ((self.currency, "CNY"), ("CNY", self.currency))
                    ):
                        raise ValueError("CNY cost requires matching historical FX")
                    record = replace(record, fx_rate=rate)

                def local(value: Money | None) -> Money | None:
                    return Money(value.cents, self.currency) if value is not None else None

                record = replace(
                    record,
                    gross_sales=Money(record.gross_sales.cents, self.currency),
                    discount=Money(record.discount.cents, self.currency),
                    refund=Money(record.refund.cents, self.currency),
                    platform_fee=local(record.platform_fee),
                    fulfillment_fee=local(record.fulfillment_fee),
                    ad_fee=local(record.ad_fee),
                    settlement_amount=local(record.settlement_amount),
                    cash_received=local(record.cash_received),
                    cogs_local=cost,
                )
            if line.id in seen or record.sku_key not in self.products:
                raise ValueError("duplicate order line or unknown SKU")
            if not self.coverage_from <= record.business_date <= self.coverage_to:
                raise ValueError("order outside declared range")
            if line.refund_evidence and record.refund.cents == 0:
                raise ValueError("refund evidence on an unrefunded order")
            seen.add(line.id)
            evidence = (
                line.refund_evidence.model_dump(mode="json") if line.refund_evidence else None
            )
            rows.append(OrderLine(line.id, line.quantity, record, evidence))
        for ids in (
            [b.id for b in self.batches],
            [r.id for b in self.batches for r in b.bank],
            [p.record_id for b in self.batches for p in b.expected],
            [p.record_id for b in self.batches for p in b.actual],
        ):
            if len(ids) != len(set(ids)):
                raise ValueError("duplicate statement evidence")
        valid: dict[str, tuple[date, date | None]] = {}
        scopes = []
        for rule in self.fee_schedules:
            dates = (rule.start, rule.end)
            if valid.setdefault(rule.version, dates) != dates or (
                rule.end and rule.end < rule.start
            ):
                raise ValueError("inconsistent fee period")
            scopes.append(FeeScheduleScope(rule.version, rule.region, rule.fee_type, rule.spec))
        return Shop(
            self.store_id,
            self.name,
            self.currency,
            self.caliber_version,
            self.as_of,
            Period(self.start, self.end),
            Period(self.coverage_from, self.coverage_to),
            self.products.copy(),
            allocate(
                rows,
                [
                    SharedFee(
                        f.reference,
                        f.field,
                        Money.from_str(f.amount, self.currency),
                        f.basis,
                        f.weights.copy(),
                    )
                    for f in self.shared_fees
                ],
            ),
            tuple(self.access),
            tuple(b.to_batch(self.as_of, self.currency) for b in self.batches),
            InMemoryReconciliationFeeRatePort(valid, scopes=scopes),
            self.traffic(),
            rate,
        )


class Export(s.RequestModel):
    stores: list[StoreInput]


def _examples() -> list[Shop]:
    cases = load_profit_bridge_cases()
    lines = tuple(OrderLine(c.order.order_no, None, c.order) for c in cases.values())
    period = Period(date(2026, 1, 1), date(2026, 1, 31))
    shops = [
        Shop(
            "US",
            "订单核验样例",
            "USD",
            "v1",
            period.end,
            period,
            period,
            {r.sku: r.sku for r in lines},
            lines,
            (),
        )
    ]
    rates = build_profit_service_from_golden().fee_rate_port
    for case in load_reconciliation_cases().values():
        batch = Settlement(
            case.store_id,
            period,
            case.expected_lines,
            case.actual_lines,
            (),
            None,
            case.resolution_deadlines,
        )
        shops.append(
            Shop(
                case.store_id,
                case.store_id + " · 账单样例",
                "USD",
                "v1",
                case.as_of,
                period,
                period,
                {},
                (),
                (),
                (batch,),
                rates,
            )
        )
    cases_ads: dict[str, GoldenAdTrafficCase | GoldenDimensionCase] = {
        **load_ad_traffic_cases(),
        **load_ads_p1_cases().scenarios(),
    }
    labels = {
        "acc_033_classroom_funnel": "漏斗核算",
        "acc_034_weighted_vs_row_avg": "加权费率",
        "acc_035_grouping_and_blocking": "币种与归因窗口",
        "acc_042_zero_denominators": "零分母",
        "fr_071_low_sample_zero_orders": "小样本",
        "drilldown_anomaly_case": "搜索词与广告位",
        "low_impressions": "低曝光",
        "no_clicks": "无点击",
        "no_conversion": "无转化",
        "immature": "归因未满",
    }
    for sid, campaign in cases_ads.items():
        facts = tuple(replace(f, store_id=sid) for f in campaign.facts)
        cutoff = campaign.observation_cutoff
        days = Period(min(f.business_date for f in facts), max(f.business_date for f in facts))
        shops.append(
            Shop(
                sid,
                campaign.store_id + " · " + labels.get(sid, sid),
                "USD",
                "v1",
                cutoff,
                days,
                Period(days.start, cutoff),
                {f.sku: f.sku for f in facts},
                (),
                (),
                ads=Traffic(facts, ("desk",), (), {}, {}),
            )
        )
    return shops


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate field")
    return result


def dataset_namespace(source_path: str | None) -> str:
    if source_path is None:
        return "example"
    ns = os.getenv("JUN_COMMERCE_OPERATIONS_NAMESPACE", "").strip()
    return "ns-" + identity(ns) if ns else "source-" + identity(str(Path(source_path).resolve()))


_cache: OrderedDict[tuple[Path, int, int, int, int, str], Export] = OrderedDict()
_cache_lock = Lock()


def read_stores() -> tuple[bool, list[Shop]]:
    path = os.environ.get("JUN_COMMERCE_OPERATIONS_FILE")
    sample = path is None
    target = (SAMPLE if path is None else Path(path)).resolve(strict=True)
    with target.open("rb") as stream:
        st = os.fstat(stream.fileno())
        raw = stream.read()
    key = (target, st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size, sha256(raw).hexdigest())
    with _cache_lock:
        source = _cache.get(key)
        if source is not None:
            _cache.move_to_end(key)
    if source is None:
        source = Export.model_validate(json.loads(raw.decode("utf-8"), object_pairs_hook=_unique))
    shops = [item.shop() for item in source.stores]
    if sample:
        shops.extend(_examples())
    if len({shop.store_id for shop in shops}) != len(shops):
        raise ValueError("duplicate store")
    with _cache_lock:
        _cache[key] = source
        if len(_cache) > 16:
            _cache.popitem(last=False)
    return sample, shops
