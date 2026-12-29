from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import NoReturn

from jun_commerce.domain.product_research.models import (
    CategoryNode,
    FeeSchedule,
    FulfillmentTierFee,
    KeywordTemplate,
    MarketListingSample,
    Marketplace,
    ProfitInput,
    ReviewSample,
    SizeTier,
    SupplierOffer,
    TrendPoint,
)
from jun_commerce.domain.shared.money import Money

from .in_memory import InMemoryResearchDataProvider
from .parsers import marketplace_currency, normalize_utc, ordered_trend_points

DEFAULT_PRODUCT_RESEARCH_GOLDEN_DIR = (
    Path(__file__).resolve().parents[4] / "data/golden/product_research"
)
Row = dict[str, object]


@dataclass(frozen=True)
class GoldenProfitCase:
    version: str
    inputs: ProfitInput


@dataclass(frozen=True)
class GoldenScenario:
    keyword: str
    marketplace: Marketplace
    timeframe: str
    trend: tuple[TrendPoint, ...]
    listings: tuple[MarketListingSample, ...]
    competitors: tuple[MarketListingSample, ...]
    profit: GoldenProfitCase | None


@dataclass(frozen=True)
class GoldenResearchScenarios:
    updated_at: datetime
    scenarios: tuple[GoldenScenario, ...]
    profit_cases: dict[str, GoldenProfitCase]


def _reject(raw: str) -> NoReturn:
    raise ValueError(f"Unexpected JSON number: {raw}")


def _unique(pairs: list[tuple[str, object]]) -> Row:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def _read(path: Path) -> object:
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_float=_reject,
        parse_constant=_reject,
        object_pairs_hook=_unique,
    )


def _row(value: object, keys: str = "", optional: str = "") -> Row:
    if not isinstance(value, dict):
        raise ValueError("Expected object")
    required = set(keys.split())
    if keys and not required <= value.keys() <= required.union(optional.split()):
        raise ValueError(f"Invalid fields for {keys}")
    return value


def _items(value: object) -> list[object]:
    if not isinstance(value, list) or not value:
        raise ValueError("Expected nonempty array")
    return value


def _text(value: object) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError("Expected nonempty trimmed string")
    return value


def _int(value: object) -> int:
    if type(value) is not int:
        raise ValueError("Expected integer")
    return value


def _flag(value: object) -> bool:
    if not isinstance(value, bool):
        raise ValueError("Expected boolean")
    return value


def _number(value: object) -> Decimal:
    raw = _text(value)
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", raw):
        raise ValueError("Expected decimal string")
    return Decimal(raw)


def _money(value: object, currency: str) -> Money:
    amount = _number(value)
    money = Money.from_str(_text(value), currency)
    if money.amount_decimal != amount or (currency == "JPY" and money.cents % 100):
        raise ValueError("Invalid currency precision")
    return money


def _tier(name: str, value: object, currency: str) -> FulfillmentTierFee:
    row = _row(value, "base_fee per_unit_weight_fee included_weight_grams monthly_storage_fee")
    return FulfillmentTierFee(
        SizeTier(name),
        _money(row["base_fee"], currency),
        _money(row["per_unit_weight_fee"], currency),
        _int(row["included_weight_grams"]),
        _money(row["monthly_storage_fee"], currency),
    )


def _schedule(value: object) -> FeeSchedule:
    row = _row(
        value,
        "version marketplace currency default_referral_rate "
        "category_referral_rates min_referral_fee tier_fees",
    )
    site = Marketplace(_text(row["marketplace"]))
    currency = marketplace_currency(site)
    if row["currency"] != currency:
        raise ValueError("Currency does not match marketplace")
    tiers = _row(row["tier_fees"])
    rates = _row(row["category_referral_rates"])
    if set(tiers) != {tier.value for tier in SizeTier} or not rates:
        raise ValueError("Incomplete fee schedule")
    return FeeSchedule(
        _text(row["version"]),
        site,
        currency,
        _number(row["default_referral_rate"]),
        tuple((_text(k), _number(v)) for k, v in rates.items()),
        _money(row["min_referral_fee"], currency),
        tuple(_tier(k, v, currency) for k, v in tiers.items()),
    )


def load_golden_fee_schedules(
    directory: Path = DEFAULT_PRODUCT_RESEARCH_GOLDEN_DIR,
) -> tuple[FeeSchedule, ...]:
    fees = tuple(_schedule(v) for v in _items(_read(directory / "fee_schedule.json")))
    if len({(f.marketplace, f.version) for f in fees}) != len(fees):
        raise ValueError("Duplicate fee version")
    return fees


def _profit(value: object) -> GoldenProfitCase:
    row = _row(
        value,
        "marketplace fee_schedule_version selling_price cost_price weight_grams size_tier category",
        "shipping_fee duty_rate",
    )
    site = Marketplace(_text(row["marketplace"]))
    currency = marketplace_currency(site)
    return GoldenProfitCase(
        _text(row["fee_schedule_version"]),
        ProfitInput(
            _money(row["selling_price"], currency),
            _money(row["cost_price"], currency),
            _int(row["weight_grams"]),
            SizeTier(_text(row["size_tier"])),
            site,
            _text(row["category"]),
            _money(row["shipping_fee"], currency) if "shipping_fee" in row else None,
            _number(row["duty_rate"]) if "duty_rate" in row else None,
        ),
    )


def _listing(value: object, currency: str) -> MarketListingSample:
    row = _row(
        value,
        "asin title price rating review_count brand is_new_product bsr "
        "bullet_count image_count has_video has_a_plus",
    )
    return MarketListingSample(
        _text(row["asin"]),
        _text(row["title"]),
        _money(row["price"], currency),
        _number(row["rating"]),
        _int(row["review_count"]),
        _text(row["brand"]),
        _flag(row["is_new_product"]),
        _int(row["bsr"]),
        _int(row["bullet_count"]),
        _int(row["image_count"]),
        _flag(row["has_video"]),
        _flag(row["has_a_plus"]),
    )


def _scenario(value: object, cases: dict[str, GoldenProfitCase]) -> GoldenScenario:
    row = _row(value, "keyword marketplace timeframe trend listings competitor_asins profit_case")
    site = Marketplace(_text(row["marketplace"]))
    listings = tuple(_listing(v, marketplace_currency(site)) for v in _items(row["listings"]))
    index = {v.asin: v for v in listings}
    asins = tuple(_text(v) for v in _items(row["competitor_asins"]))
    if (
        len(index) != len(listings)
        or len(set(asins)) != len(asins)
        or not index.keys() >= set(asins)
    ):
        raise ValueError("Duplicate or unknown ASIN")
    trend = _row(row["trend"])
    if not trend or any(not re.fullmatch(r"[0-9]{4}-[0-9]{2}", k) for k in trend):
        raise ValueError("Monthly trend required")
    points = ordered_trend_points(tuple(TrendPoint(k, _number(v)) for k, v in trend.items()))
    if row["timeframe"] != f"{len(points)}m":
        raise ValueError("Invalid monthly timeframe")
    profit = None
    if row["profit_case"] is not None:
        profit = cases.get(_text(row["profit_case"]))
        if profit is None or profit.inputs.marketplace != site:
            raise ValueError("Unknown or mismatched profit case")
    return GoldenScenario(
        _text(row["keyword"]),
        site,
        _text(row["timeframe"]),
        points,
        listings,
        tuple(index[k] for k in asins),
        profit,
    )


def load_golden_research_scenarios(
    directory: Path = DEFAULT_PRODUCT_RESEARCH_GOLDEN_DIR,
) -> GoldenResearchScenarios:
    row = _row(_read(directory / "scenarios.json"), "updated_at scenarios profit_cases")
    stamp = datetime.fromisoformat(_text(row["updated_at"]))
    if stamp.utcoffset() != timedelta(0):
        raise ValueError("UTC timestamp required")
    cases = {_text(k): _profit(v) for k, v in _row(row["profit_cases"]).items()}
    scenarios = tuple(_scenario(v, cases) for v in _items(row["scenarios"]))
    if len({(s.keyword.casefold(), s.marketplace) for s in scenarios}) != len(scenarios):
        raise ValueError("Duplicate research scenario")
    return GoldenResearchScenarios(normalize_utc(stamp), scenarios, cases)


def load_golden_research_provider(
    directory: Path = DEFAULT_PRODUCT_RESEARCH_GOLDEN_DIR,
) -> InMemoryResearchDataProvider:
    data = load_golden_research_scenarios(directory)
    provider = InMemoryResearchDataProvider(data.updated_at)
    for fee in load_golden_fee_schedules(directory):
        provider.set_fee_schedule(fee)
    for case in data.profit_cases.values():
        if provider.get_fee_schedule(case.inputs.marketplace, case.version) is None:
            raise ValueError("Missing golden fee version")
    for s in data.scenarios:
        provider.set_market_listings(s.keyword, s.marketplace, s.listings, "golden.market")
        provider.set_trend_series(
            s.keyword, s.marketplace, s.trend, "golden.trends", timeframe=s.timeframe
        )
        provider.set_competitors(s.keyword, s.marketplace, s.competitors, "golden.competitors")
    if any(
        (directory / name).exists()
        for name in ("categories.json", "keyword_fallbacks.json", "p1_scenarios.json")
    ):
        load_p1_data(provider, directory)
    return provider


def _category(raw: object) -> CategoryNode:
    r = _row(raw, "node_id name level bsr_baseline estimated_size children")
    children = r["children"]
    if not isinstance(children, list):
        raise ValueError("Expected category children")
    return CategoryNode(
        _text(r["node_id"]),
        _text(r["name"]),
        _int(r["level"]),
        _int(r["bsr_baseline"]),
        _int(r["estimated_size"]),
        tuple(_category(c) for c in children),
    )


def _offer(raw: object, currency: str) -> SupplierOffer:
    r = _row(
        raw, "supplier_name platform unit_price moq store_rating revenue_estimate contact_info url"
    )
    return SupplierOffer(
        _text(r["supplier_name"]),
        _text(r["platform"]),
        _money(r["unit_price"], currency),
        _int(r["moq"]),
        _number(r["store_rating"]),
        _money(r["revenue_estimate"], currency),
        _text(r["contact_info"]),
        _text(r["url"]),
    )


def load_p1_data(
    provider: InMemoryResearchDataProvider, directory: Path = DEFAULT_PRODUCT_RESEARCH_GOLDEN_DIR
) -> None:
    provider.categories = tuple(_category(v) for v in _items(_read(directory / "categories.json")))
    for code, raw in _row(_read(directory / "keyword_fallbacks.json")).items():
        site = Marketplace(code)
        row = _row(raw, "suffixes search_volume cpc")
        cpc = _money(row["cpc"], marketplace_currency(site))
        volume = int(_text(row["search_volume"]))
        provider.fallbacks[site] = tuple(
            KeywordTemplate(_text(v), volume, cpc, is_estimated=True)
            for v in _items(row["suffixes"])
        )
    for raw in _items(_read(directory / "p1_scenarios.json")):
        row = _row(raw, "keyword marketplace reviews suggestions offers")
        site = Marketplace(_text(row["marketplace"]))
        currency = marketplace_currency(site)
        name = _text(row["keyword"]).casefold()
        if name in provider.offers:
            raise ValueError("duplicate supplier product")
        for sample in _items(row["reviews"]):
            review = _row(sample, "asin rating text")
            provider.reviews.append(
                ReviewSample(
                    _text(review["asin"]), _number(review["rating"]), _text(review["text"]), site
                )
            )
        suggestions = []
        for sample in _items(row["suggestions"]):
            item = _row(sample, "text search_volume cpc")
            suggestions.append(
                KeywordTemplate(
                    _text(item["text"]), _int(item["search_volume"]), _money(item["cpc"], currency)
                )
            )
        provider.suggestions[name, site] = tuple(suggestions)
        provider.offers[name] = tuple(_offer(v, currency) for v in _items(row["offers"]))
