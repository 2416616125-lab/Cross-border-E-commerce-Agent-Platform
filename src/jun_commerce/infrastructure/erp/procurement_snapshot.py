"""Read-only, paginated ERP import. Retain purchasing fields only, never raw responses."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from datetime import date, datetime
from decimal import Decimal
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StrictInt, StringConstraints, model_validator

from jun_commerce.domain.procurement_v2.planner import _scaled_cost
from jun_commerce.domain.shared.fx import ExchangeRate
from jun_commerce.domain.shared.money import Money
from jun_commerce.domain.supply_chain import SupplierCandidate
from jun_commerce.domain.supply_chain.supplier_scoring import (
    SupplierExclusion,
    SupplierSelectionResult,
    compliance_issue,
    select_supplier,
)

from .jun_commerce_erp import ERPAdapterError, JunCommerceERPAdapter, parse_money

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
Quantity = Annotated[StrictInt, Field(ge=0, le=10**9)]
Positive = Annotated[StrictInt, Field(gt=0, le=10**9)]
Days = Annotated[StrictInt, Field(gt=0, le=3650)]
Row = dict[str, Any]
Source = Literal["模拟 ERP", "ERP 接口", "ERP 导出"]


Currency = Literal["CNY", "USD"]


def screen_prices(
    candidates: Sequence[SupplierCandidate],
    *,
    exclusions: Sequence[SupplierExclusion] = (),
    fx: ExchangeRate | None = None,
) -> SupplierSelectionResult:
    """Score in common sub-cent units, but retain native prices for any order."""
    currencies = {c.unit_price.currency for c in candidates}
    if len(currencies) <= 1:
        return select_supplier(candidates, exclusions=exclusions)
    if fx is None:
        raise ValueError("Mixed supplier currencies require FX")
    original = {c.supplier_id: c.unit_price for c in candidates}
    normalized = [
        replace(c, unit_price=Money(_scaled_cost(c.unit_price, "CNY", fx), "CNY"))
        for c in candidates
    ]
    scored = select_supplier(normalized, exclusions=exclusions)
    rankings = tuple(replace(row, unit_price=original[row.supplier_id]) for row in scored.rankings)
    return replace(scored, rankings=rankings, selected=rankings[0] if rankings else None)


class Offer(BaseModel):
    currency: Currency = "CNY"
    supplier_code: Text
    supplier_name: Text
    price_cents: Positive
    minimum_quantity: Positive
    lead_days: Days
    valid_from: date | None = None
    valid_to: date | None = None
    # Older local snapshots do not contain the result of a supplier check.
    compliance: str | None = None
    quality_note: str = Field(default="", max_length=500)

    def candidate(self) -> SupplierCandidate:
        return SupplierCandidate(
            self.supplier_code,
            self.supplier_name,
            Money(self.price_cents, self.currency),
            self.lead_days,
            self.minimum_quantity,
            self.compliance or "",
            self.quality_note,
        )


class Product(BaseModel):
    store_name: Text = "default"
    cost_currency: Currency = "CNY"
    budget_currency: Currency = "CNY"
    unit_profit_cents: StrictInt | None = None
    gross_margin_rate: Decimal | None = Field(default=None, ge=0, le=1)
    sku: Text
    name: Text
    as_of: date
    daily_sales: Decimal = Field(ge=0, max_digits=15, decimal_places=6)
    local_available: Quantity
    fba_available: Quantity
    cost_cents: Positive
    lead_days: Days
    safety_days: Quantity = Field(le=3650)
    moq: Positive
    carton: Positive
    budget_cents: Positive
    offers: list[Offer]
    raw_offers: list[Offer] = Field(default_factory=list)
    excluded_suppliers: list[SupplierExclusion] = Field(default_factory=list)
    # This ERP field has no per-shipment ETA or confirmation. Display, never deduct it.
    inbound: Quantity | None = None

    @model_validator(mode="after")
    def consistent(self) -> Product:
        all_quotes = self.offers + self.raw_offers
        if self.as_of.year > 9988 or len({q.supplier_code for q in all_quotes}) != len(all_quotes):
            raise ValueError("Invalid snapshot date or ambiguous supplier price")
        return self


class Snapshot(BaseModel):
    source: Source
    products: list[Product] = Field(min_length=1)

    @model_validator(mode="after")
    def unique(self) -> Snapshot:
        if len({(p.store_name, p.sku) for p in self.products}) != len(self.products):
            raise ValueError("Duplicate SKU")
        for product in self.products:
            approved = []
            offers = product.offers + product.raw_offers
            codes = {q.supplier_code for q in offers}
            product.excluded_suppliers = [
                e for e in product.excluded_suppliers if e.supplier_id not in codes
            ]
            product.raw_offers = []
            for offer in offers:
                if issue := compliance_issue(offer.compliance):
                    product.raw_offers.append(offer)
                    product.excluded_suppliers.append(
                        SupplierExclusion(offer.supplier_code, offer.supplier_name, issue)
                    )
                else:
                    approved.append(offer)
            product.offers = approved
        return self


def pages(fetch: Callable[..., dict[str, object]]) -> list[Row]:
    """All four endpoints allow 100 rows. Refuse a truncated or drifting snapshot."""
    rows: list[Row] = []
    total: int | None = None
    while total is None or len(rows) < total:
        page = fetch(limit=100, offset=len(rows))
        batch, count = page.get("items"), page.get("total")
        if (
            type(count) is not int
            or count < 0
            or (total is not None and count != total)
            or not isinstance(batch, list)
            or not all(isinstance(r, dict) for r in batch)
            or len(batch) > 100
            or len(rows) + len(batch) > count
            or (not batch and count)
            or page.get("offset", len(rows)) != len(rows)
        ):
            raise ERPAdapterError("ERP pagination changed or is incomplete")
        total = count
        rows.extend(batch)
    return rows


def read_erp(client: JunCommerceERPAdapter) -> dict[str, list[Row]]:
    return {
        "products": pages(client.list_products),
        "replenishment": pages(client.list_replenishment),
        "suppliers": pages(client.list_suppliers),
        "supplier_quotes": pages(client.list_supplier_quotes),
    }


def _index(rows: Iterable[Row], field: str) -> dict[str, Row]:
    result: dict[str, Row] = {}
    for row in rows:
        key = row.get(field)
        if not isinstance(key, str) or not key.strip():
            continue
        key = key.strip()
        if key in result:
            raise ValueError("Duplicate ERP master record")
        result[key] = row
    return result


def _prices(
    data: dict[str, list[Row]], as_of: date
) -> tuple[dict[str, list[Offer]], dict[str, list[SupplierExclusion]]]:
    suppliers = _index(data["suppliers"], "supplier_code")
    prices: dict[str, list[Offer]] = defaultdict(list)
    excluded: dict[str, dict[str, SupplierExclusion]] = defaultdict(dict)
    for q in data["supplier_quotes"]:
        code = q.get("supplier_code")
        sku = q.get("sku")
        if not isinstance(code, str) or not code.strip() or not isinstance(sku, str):
            continue
        code = code.strip()
        sku = sku.strip()
        supplier = suppliers.get(code, {})
        name = supplier.get("name")
        name = name if isinstance(name, str) and name.strip() else "未登记名称"
        issue: str | None
        if not supplier:
            issue = "缺少供应商主数据"
        elif supplier.get("status_text") not in (
            "启用",
            "正常",
            "合作中",
            "有效",
            "active",
            "enabled",
        ):
            issue = "供应商未启用或合作状态未知"
        else:
            issue = None
        if issue:
            excluded[sku][code] = SupplierExclusion(code, name, issue)
            continue
        currency = q.get("currency")
        if (
            q.get("status") != "effective"
            or q.get("enabled") is not True
            or currency not in ("CNY", "USD")
        ):
            excluded[sku][code] = SupplierExclusion(code, name, "无有效报价")
            continue
        try:
            start, end = date.fromisoformat(q["valid_from"]), date.fromisoformat(q["valid_to"])
            if not start <= as_of <= end:
                excluded[sku][code] = SupplierExclusion(code, name, "报价不在有效期内")
                continue
            price = parse_money(q["unit_price"], currency).cents
            minimum = parse_money(q.get("minimum_amount", "0"), currency).cents
            if price <= 0 or minimum < 0 or type(q["minimum_quantity"]) is not int:
                raise ValueError("Invalid quotation")
            offer = Offer(
                supplier_code=code,
                supplier_name=supplier["name"],
                price_cents=price,
                currency=currency,
                minimum_quantity=max(q["minimum_quantity"], -(-minimum // price)),
                lead_days=q["lead_days"],
                valid_from=start,
                valid_to=end,
                compliance=supplier.get("compliance")
                if isinstance(supplier.get("compliance"), str | type(None))
                else "unknown",
                quality_note=supplier.get("quality_note") or "",
            )
            prices[sku].append(offer)
        except (KeyError, TypeError, ValueError, ArithmeticError):
            excluded[sku][code] = SupplierExclusion(code, name, "报价资料缺失或格式有误")
    # Two valid quote numbers for one SKU and supplier have no unambiguous price.
    # Exclude only that supplier. Retain the stock and other eligible offers.
    for sku, offers in prices.items():
        counts = Counter(q.supplier_code for q in offers)
        for offer in offers:
            code = offer.supplier_code
            if counts[code] > 1:
                excluded[sku][code] = SupplierExclusion(
                    code, offer.supplier_name, "多条有效报价冲突"
                )
            else:
                excluded[sku].pop(code, None)
        prices[sku] = [q for q in offers if counts[q.supplier_code] == 1]
    return prices, {sku: list(rows.values()) for sku, rows in excluded.items()}


def normalize(
    data: dict[str, list[Row]],
    *,
    source: Source,
    as_of: date,
    budget: Money,
    safety_days: int,
) -> Snapshot:
    """Join the latest recommendation to its product without summing overlapping stores."""
    master = _index(data["products"], "sku")
    prices, excluded = _prices(data, as_of)
    latest: dict[tuple[str, str], tuple[datetime, Row]] = {}
    ambiguous: set[tuple[str, str]] = set()
    for row in data["replenishment"]:
        sku = row.get("sku")
        if not isinstance(sku, str) or sku.strip() not in master:
            continue
        sku = sku.strip()
        try:
            stamp = datetime.fromisoformat(row["generated_at"])
        except (TypeError, KeyError, ValueError):
            continue
        if stamp.date() > as_of:
            continue
        store = row.get("store_name", "default")
        if not isinstance(store, str) or not store.strip():
            continue
        key = store.strip(), sku
        previous = latest.get(key)
        if not previous or stamp > previous[0]:
            latest[key] = stamp, row
            ambiguous.discard(key)
        elif previous[0] == stamp and previous[1] != row:
            ambiguous.add(key)
    products: list[Product] = []
    for (store, sku), (stamp, r) in latest.items():
        if (store, sku) in ambiguous:
            continue
        p = master[sku]
        if p.get("status") in {"停用", "禁用", "disabled", "inactive", "删除"}:
            continue
        try:
            currency = p.get("cost_currency", "CNY")
            if currency not in ("CNY", "USD") or budget.currency not in ("CNY", "USD"):
                continue
            item = Product(
                store_name=store,
                cost_currency=currency,
                budget_currency="USD" if budget.currency == "USD" else "CNY",
                unit_profit_cents=r.get("unit_profit_cents", p.get("unit_profit_cents")),
                gross_margin_rate=r.get("gross_margin_rate", p.get("gross_margin_rate")),
                sku=sku,
                name=p["name"],
                as_of=stamp.date(),
                daily_sales=r["daily_sales"],
                local_available=r["local_available"],
                fba_available=r["fba_available"],
                inbound=r.get("inbound"),
                cost_cents=parse_money(p["cost"], currency).cents,
                lead_days=p["procurement_lead_days"],
                moq=p["moq"],
                safety_days=r["safety_days"] if r.get("safety_days") is not None else safety_days,
                carton=p["default_carton_qty"],
                budget_cents=budget.cents,
                offers=prices[sku],
                excluded_suppliers=excluded.get(sku, []),
            )
        except (KeyError, ValueError, TypeError, ArithmeticError):
            continue
        products.append(item)
    if not products:
        raise ValueError("No unambiguous ERP products with complete replenishment data")
    return Snapshot(source=source, products=products)
