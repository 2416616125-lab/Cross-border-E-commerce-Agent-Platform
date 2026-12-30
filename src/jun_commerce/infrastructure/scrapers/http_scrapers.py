from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from dataclasses import field as data_field
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from functools import partial
from html.parser import HTMLParser
from http.cookiejar import CookieJar
from itertools import pairwise
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, TypeVar
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urljoin, urlsplit
from urllib.request import HTTPCookieProcessor, ProxyHandler, Request, build_opener, urlopen

from jun_commerce.config import (
    MAX_PAID_RESEARCH_REQUESTS,
    RESEARCH_MAX_PAID_REQUESTS_CEILING,
    validate_trends_proxy,
)
from jun_commerce.domain.product_research.calculators import compute_supplier_sourcing
from jun_commerce.domain.product_research.models import (
    CategoryNode,
    IncompleteRows,
    KeywordTemplate,
    MarketListingSample,
    Marketplace,
    ReviewSample,
    SupplierOffer,
    TrendPoint,
)
from jun_commerce.domain.shared.fx import ExchangeRate
from jun_commerce.domain.shared.money import Money
from jun_commerce.infrastructure.erp import JunCommerceERPAdapter

from .golden_loader import load_golden_research_provider, load_p1_data
from .in_memory import InMemoryResearchDataProvider, Sample
from .parsers import (
    is_anti_bot_html,
    marketplace_currency,
    parse_amazon_crawler_record,
    parse_amazon_price,
    parse_amazon_rating,
    parse_amazon_review_count,
    parse_google_trends_payload,
)

if TYPE_CHECKING:
    from jun_commerce.config import Settings

_LOG = logging.getLogger(__name__)
_SITES = {
    Marketplace.US: ("com", "ATVPDKIKX0DER"),
    Marketplace.UK: ("co.uk", "A1F83G8C2ARO7P"),
    Marketplace.DE: ("de", "A1PA6795UKMFR9"),
    Marketplace.JP: ("co.jp", "A1VC38T7YXB528"),
    Marketplace.CA: ("ca", "A2EUQ1WTGCTBG2"),
}
Transport = Callable[[str, dict[str, str], float], tuple[int, str]]


def _body_limit(status: int) -> int:
    return 8 * 1024 * 1024 if status == 200 else 65536


def _read_response(response: Any, status: int) -> tuple[int, str]:
    limit = _body_limit(status)
    try:
        raw = response.read(limit)
    except Exception:
        if not isinstance(response, HTTPError):
            raise
        return status, ""
    charset = getattr(response.headers, "get_content_charset", lambda: None)()
    encoding = charset if isinstance(charset, str) and charset.strip() else "utf-8"
    try:
        return status, raw.decode(encoding, errors="replace")
    except LookupError:
        return status, raw.decode("utf-8", errors="replace")


def _transport(url: str, headers: dict[str, str], timeout: float) -> tuple[int, str]:
    request = Request(url)
    for name, value in headers.items():
        request.add_unredirected_header(name, value)
    with urlopen(request, timeout=timeout) as response:
        return _read_response(response, int(response.status))


T = TypeVar("T")
_ProductKey = tuple[Marketplace, str, bytes]


class _CollectionError(Exception):
    pass


class _LimitReachedError(_CollectionError):
    pass


@dataclass
class ResearchBudget:
    """A single serial research execution, shared across stages, never across users."""

    limit: int
    attempts: list[str] = data_field(default_factory=list)
    searches: dict[tuple[object, Marketplace, str], Sample[MarketListingSample]] = data_field(
        default_factory=dict
    )
    limited: bool = False
    # One entry per outbound attempt. Neither HTTP 200 nor a charged request
    # implies that the requested evidence (e.g. reviews) was available.
    outcomes: list[str] = data_field(default_factory=list)
    blocked_sources: set[str] = data_field(default_factory=set)
    direct_attempts: int = 0
    cache_hits: int = 0
    # One hit per historical data set. Detail and comments can have different ages.
    _seen_products: set[tuple[_ProductKey, int]] = data_field(default_factory=set, repr=False)

    def reserve(self, engine: str) -> None:
        if len(self.attempts) >= self.limit:
            self.limited = True
            if not self.limit:
                raise _LimitReachedError("未授权付费查询")
            raise _LimitReachedError("达到本次调研付费请求上限")
        self.attempts.append(engine)
        self.outcomes.append("pending")


@dataclass
class _PaidResponse:
    payload: dict[str, Any]
    usable: bool = False

    def organic_results(self) -> list[Any]:
        items = self.payload["organic_results"]
        if not isinstance(items, list):
            raise _CollectionError("查询结果格式异常")
        return items


_BUDGET: ContextVar[ResearchBudget | None] = ContextVar("research_budget", default=None)


ELASTIC_MAX_PAID_RESEARCH_REQUESTS = RESEARCH_MAX_PAID_REQUESTS_CEILING


def resolve_research_paid_limit(settings: Settings, *, env: Mapping[str, str] | None = None) -> int:
    key = "RESEARCH_ELASTIC_MAX_PAID_REQUESTS"
    raw = (os.environ if env is None else env).get(key, "")
    if isinstance(raw, str):
        if not raw.strip():
            return max(
                0, min(settings.research_max_paid_requests, ELASTIC_MAX_PAID_RESEARCH_REQUESTS)
            )
        if raw.isascii() and raw.isdecimal():
            digits = raw.lstrip("0") or "0"
            if len(digits) <= 2 and int(digits) <= ELASTIC_MAX_PAID_RESEARCH_REQUESTS:
                return int(digits)
    raise ValueError(f"Invalid {key}")


@contextmanager
def research_request(limit: int | None = None) -> Iterator[ResearchBudget]:
    if limit is not None:
        limit = max(0, min(limit, ELASTIC_MAX_PAID_RESEARCH_REQUESTS))
    current = _BUDGET.get()
    if current is not None:
        previous = current.limit
        current.limit = previous if limit is None else min(previous, limit)
        try:
            yield current
        finally:
            current.limit = previous
        return
    budget = ResearchBudget(MAX_PAID_RESEARCH_REQUESTS if limit is None else limit)
    token = _BUDGET.set(budget)
    try:
        yield budget
    finally:
        _BUDGET.reset(token)


def _sample(
    rows: Sequence[T],
    source: str,
    failures: dict[str, str] | None = None,
    *,
    updated_at: datetime | None = None,
) -> Sample[T]:
    stamp = updated_at or datetime.now(UTC)
    if failures:
        return IncompleteRows(rows, failures), source + "（采集失败）", stamp
    if failures is not None:
        return tuple(rows), source, stamp
    return tuple(rows), source if rows else source + "（采集失败或无样本）", stamp


class _Cards(HTMLParser):
    """按搜索结果、详情、评论或供应商卡片收集可见字段。"""

    def __init__(self, asin: str, reviews: bool, currency: str) -> None:
        super().__init__()
        self.currency = currency
        self.detail = bool(asin)
        self.reviews = reviews
        self.standard: list[dict[str, Any]] = []
        self.rows: list[dict[str, Any]] = []
        self.outside: dict[str, Any] = {}
        self.row = self.outside
        if asin:
            self.row = {"asin": asin}
            self.rows.append(self.row)
        self.fields: list[tuple[str, str, dict[str, Any], set[str]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: v or "" for k, v in attrs}
        tokens = set(a.get("class", "").split()) | {a.get("id", ""), a.get("data-hook", "")}
        parent = self.row
        standard = a.get("data-component-type") == "s-search-result"
        if self.reviews:
            if "review" in a.get("class", "").split() or a.get("data-hook") == "review":
                self.row = {"asin": a["data-asin"]} if a.get("data-asin") else {}
                self.rows.append(self.row)
        elif self.detail:
            if (
                a.get("data-asin") and a["data-asin"] != self.rows[0]["asin"]
            ) or "review" in tokens:
                self.row = {}
        elif (
            standard
            or a.get("data-asin")
            or tokens & {"offer-card", "organic-listing-offer", "search-card-item", "supplier-card"}
            or "data-moq" in a
        ):
            self.row = {k[5:].replace("-", "_"): v for k, v in a.items() if k.startswith("data-")}
            self.rows.append(self.row)
            if standard:
                self.standard.append(self.row)
        if tag == "a" and a.get("href"):
            self.row.setdefault("url", a["href"])
        if "asin" in self.row and not self.reviews:
            # Visible counts may be abbreviated (9.1K). Use the full accessible count.
            label = a.get("aria-label", "").strip()
            if label.lower().endswith((" rating", " ratings", " review", " reviews")):
                count = parse_amazon_review_count(label)
                if count is not None:
                    self.row.setdefault("review_count", count)
        if tag in {"br", "img", "input", "meta", "hr", "source", "link", "wbr"}:
            return
        field = ""
        if a.get("id") == "productTitle" or (
            not self.detail
            and (tag == "h2" or tokens & {"title", "offer-title", "search-card-e-title"})
        ):
            field = "title"
        elif tokens & {"a-offscreen", "price", "offer-price", "search-card-e-price-main"}:
            field = "price"
        elif tokens & {"a-icon-alt", "rating", "review-star-rating", "acrPopover", "store-rating"}:
            field = "rating"
        elif tokens & {"acrCustomerReviewText", "review-count"} or (
            tag == "span" and "s-underline-text" in tokens
        ):
            field = "review_count"
        elif tokens & {"review-body", "text", "review-text"} and self.reviews:
            field = "text"
        elif tokens & {"moq", "offer-moq", "search-card-m-sale-features__item"}:
            field = "moq"
        self.fields.append((tag, field, parent, tokens))

    def handle_endtag(self, tag: str) -> None:
        for i in reversed(range(len(self.fields))):
            if self.fields[i][0] == tag:
                self.row = self.fields[i][2]
                del self.fields[i:]
                break

    def handle_data(self, data: str) -> None:
        value = data.strip()
        if not value or self.row is self.outside:
            return
        for _, field, _, _ in reversed(self.fields):
            if not field:
                continue
            if field == "review_count":
                if any("a-price" in frame[3] for frame in self.fields):
                    return
                if parse_amazon_review_count(value) is None:
                    return
            if field == "price" and "asin" in self.row:
                if any("a-text-price" in frame[3] for frame in self.fields):
                    return
                price = parse_amazon_price(value, self.currency)
                if price is None:
                    return
                if not any("a-price" in frame[3] for frame in self.fields):
                    field = "_simple_price"
                previous = parse_amazon_price(self.row.get(field), self.currency)
                if previous is None or (previous.cents == 0 and price.cents > 0):
                    self.row[field] = value
                return
            if self.reviews and field == "rating" and parse_amazon_rating(value) is None:
                return
            if field == "text":
                self.row[field] = (self.row.get(field, "") + " " + value).strip()
            else:
                self.row.setdefault(field, value)
            return


def _records(
    body: str, asin: str = "", reviews: bool = False, currency: str = "USD"
) -> Sequence[object]:
    if body.lstrip().startswith("<"):
        parser = _Cards(asin, reviews, currency)
        parser.feed(body)
        rows = parser.standard or parser.rows
        if not rows:
            raise ValueError("unrecognized HTML")
        for row in rows:
            if "_simple_price" in row:
                simple = row.pop("_simple_price")
                primary = parse_amazon_price(row.get("price"), currency)
                if primary is None or primary.cents == 0:
                    row["price"] = simple
        return rows
    raw = json.loads(body, parse_float=Decimal)
    if isinstance(raw, dict):
        for key in ("results", "items", "products", "reviews", "offers", "data", "listings"):
            if isinstance(raw.get(key), list):
                raw = raw[key]
                break
        else:
            raw = [raw]
    if not isinstance(raw, list):
        raise ValueError("invalid records")
    return raw


_CURRENCY_MARKERS = {
    "CA$": "CAD",
    "C$": "CAD",
    "AU$": "AUD",
    "A$": "AUD",
    "US$": "USD",
    "$": "USD",
    "£": "GBP",
    "€": "EUR",
    "¥": "CNY",
    "￥": "CNY",
    "元": "CNY",
    "RMB": "CNY",
}
_PRICE_CODES = {"EUR", "GBP", "CNY", "USD", "CAD", "AUD", "JPY", "HKD"}


def _price_parts(price: str, currency: str = "", *, strict_dollar: bool = False) -> tuple[str, str]:
    # 完整匹配金额两侧，避免把未知代码的尾部误认成已知币种。
    match = re.fullmatch(r"([^\d\s]*)\s*(\d+(?:[.,]\d+)*)\s*([^\d\s]*)", price.strip())
    if not match:
        raise ValueError("invalid offer price")
    prefix, amount, suffix = match.groups()
    for marker in (prefix.upper(), suffix.upper()):
        if not marker:
            continue
        if marker == "$" and currency and (not strict_dollar or currency in {"USD", "CAD", "AUD"}):
            continue
        inferred = marker if marker in _PRICE_CODES else _CURRENCY_MARKERS.get(marker)
        if not inferred:
            raise ValueError("unknown currency marker")
        if currency and currency != inferred:
            raise ValueError("currency mismatch")
        currency = inferred
    if re.fullmatch(r"\d+,\d{1,2}", amount):
        amount = amount.replace(",", ".")
    return amount, currency


def _offer(row: dict[str, Any], platform: str, base: str) -> SupplierOffer:
    price = str(row.get("unit_price", row.get("price", ""))).strip()
    currency = (row.get("currency") or "").strip().upper()
    amount, currency = _price_parts(price, "CNY" if currency == "RMB" else currency)
    currency = currency or ("CNY" if platform == "1688" else "USD")
    if not re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d{1,2})?", amount):
        raise ValueError("invalid offer price")
    amount = amount.replace(",", "")
    raw_url = row["url"].strip()
    # urljoin 会为缺失主机的同协议绝对链接补入基站主机。
    url = raw_url if urlsplit(raw_url).scheme else urljoin(base, raw_url)
    parts = urlsplit(url)
    if (
        not raw_url
        or parts.scheme not in {"https", "http"}
        or not parts.netloc
        or not parts.hostname
    ):
        raise ValueError("invalid offer URL")
    moq = re.search(r"(?<![-.\d])\d+(?![.\d])", str(row["moq"]).replace(",", ""))
    if not moq:
        raise ValueError("missing MOQ")
    rating = parse_amazon_rating(row.get("store_rating", row.get("rating")))
    if rating is None:
        raise ValueError("missing rating")
    return SupplierOffer(
        row.get("supplier_name") or row["title"],
        platform,
        Money.from_str(amount, currency),
        int(moq[0]),
        rating,
        Money.from_str(str(row.get("revenue_estimate", "0")), currency),
        row.get("contact_info") or url,
        url,
    )


def _search_offer(item: dict[str, Any], platform: str) -> SupplierOffer:
    supplier = item.get("supplier")
    name = supplier.get("name") if isinstance(supplier, dict) else None
    price = str(item["price"]).strip() if item.get("price") is not None else ""
    currency = (item.get("currency") or "").strip().upper()
    if currency == "RMB":
        currency = "CNY"
    # extracted_price 不带币种。先核验原价，区间两端的币种必须一致。
    if price:
        for part in re.split(r"\s*[-–—~～]\s*", price, maxsplit=1):
            _, currency = _price_parts(part, currency, strict_dollar=True)
    row: dict[str, Any] = {"price": price, "currency": currency}
    row["supplier_name"] = name or item.get("title")
    row["url"] = item["link"]
    if item.get("extracted_price") is not None:
        row["unit_price"] = item["extracted_price"]
    row["moq"] = item.get("extracted_minimum_order") or item.get("minimum_order")
    row["store_rating"] = item.get("store_rating") or item.get("rating") or "0"
    return _offer(row, platform, "")


def _matches_product(row: dict[str, Any], product: str) -> bool:
    if not product:
        return True
    keywords = row.get("keywords")
    terms = keywords if isinstance(keywords, list) else [keywords]
    terms = [row.get("product_name"), row.get("sku"), *terms]
    if not any(terms):
        terms = [row.get("title"), row.get("supplier_name")]
    needle = product.strip().casefold()
    return any(isinstance(term, str) and needle in term.casefold() for term in terms)


def _catalog_offers(path: Path, product: str) -> tuple[SupplierOffer, ...]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        records: Sequence[object]
        if path.suffix.lower() == ".csv":
            records = list(csv.DictReader(stream))
        elif path.suffix.lower() == ".json":
            records = _records(stream.read())
        else:
            raise ValueError("unsupported supplier catalog")
    offers = []
    for row in records:
        if not isinstance(row, dict) or not _matches_product(row, product):
            continue
        fields = {key: value for key, value in row.items() if value not in ("", None)}
        offers.append(_offer(fields, fields["platform"], ""))
    return tuple(offers)


def load_supplier_catalog(path: Path) -> tuple[SupplierOffer, ...]:
    try:
        return _catalog_offers(path, "")
    except OSError:
        raise ValueError("supplier catalog unavailable") from None


def _erp_items(fetch: Callable[..., dict[str, object]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        page = fetch(limit=100, offset=offset)
        items = page["items"]
        if not isinstance(items, list):
            raise ValueError("invalid ERP page")
        rows.extend(item for item in items if isinstance(item, dict))
        offset += len(items)
        total = page.get("total")
        if not items or not isinstance(total, int) or offset >= total:
            return rows


def _erp_offers(
    adapter: JunCommerceERPAdapter, base_url: str, product: str
) -> tuple[SupplierOffer, ...]:
    suppliers = {
        str(item["supplier_code"]): item
        for item in _erp_items(adapter.list_suppliers)
        if item.get("supplier_code")
    }
    today = datetime.now(UTC).date()
    offers = []
    for quote in _erp_items(adapter.list_supplier_quotes):
        if (
            not _matches_product(quote, product)
            or quote.get("status") != "effective"
            or quote.get("enabled") is not True
            or not quote.get("valid_from")
            or not quote.get("valid_to")
            or not date.fromisoformat(quote["valid_from"])
            <= today
            <= date.fromisoformat(quote["valid_to"])
        ):
            continue
        supplier = suppliers.get(str(quote.get("supplier_code")), {})
        row = {**supplier, **quote}
        row["supplier_name"] = quote.get("supplier_name") or supplier.get("name")
        row["moq"] = quote.get("minimum_quantity", quote.get("moq"))
        row["contact_info"] = row.get("contact_info") or supplier.get("contact")
        row.setdefault("rating", "0")
        if not row.get("url"):
            row["url"] = "/api/v1/supplier-quotes?" + urlencode({"quote_no": quote["quote_no"]})
        platform = row.get("platform") or {"CNY": "1688", "USD": "Alibaba"}.get(row["currency"])
        if platform:
            offers.append(_offer(row, platform, base_url))
    return tuple(offers)


def _complete_trends(payload: dict[str, Any]) -> Sample[TrendPoint]:
    rows = payload["data"]
    if not isinstance(rows, list):
        raise ValueError("invalid trend data")
    result = parse_google_trends_payload(payload)
    if len(result[0]) != len(rows):
        raise ValueError("incomplete trend data")
    return result


def _trend_date(label: str) -> date:
    label = label.strip()
    if re.fullmatch(r"[0-9]{4}-[0-9]{1,2}", label):
        return date(int(label[:4]), int(label[5:]), 1)
    return date.fromisoformat(label)


def _timeline_series(timeline: object, source: str, *, native: bool) -> Sample[TrendPoint]:
    if not isinstance(timeline, list):
        raise ValueError("invalid timeline")
    data: list[dict[str, Any]] = []
    dates: list[date] = []
    for index, point in enumerate(timeline):
        if not isinstance(point, dict):
            raise ValueError("invalid trend row")
        partial_flags = (point.get("isPartial", False), point.get("partial_data", False))
        if not all(isinstance(flag, bool) for flag in partial_flags):
            raise ValueError("invalid partial flag")
        ongoing = any(partial_flags)
        if ongoing and index != len(timeline) - 1:
            raise ValueError("partial trend row")
        for key in ("hasData", "has_data"):
            if key in point:
                flags = point[key]
                if not isinstance(flags, list) or not flags or flags[0] is not True:
                    raise ValueError("missing trend observation")
        values = point.get("value" if native else "values")
        if not isinstance(values, list) or not values:
            raise ValueError("missing trend value")
        label = point.get("date")
        stamp = point.get("time" if native else "timestamp")
        if stamp is not None:
            if isinstance(stamp, bool) or not isinstance(stamp, (int, str)):
                raise ValueError("invalid trend timestamp")
            day = datetime.fromtimestamp(int(stamp), UTC).date()
            if not ongoing:
                dates.append(day)
            label = day.isoformat()
        if not isinstance(label, str) or not label.strip():
            raise ValueError("missing trend date")
        first = values[0]
        if native:
            value = first
        else:
            if not isinstance(first, dict):
                raise ValueError("invalid trend value")
            if any(first.get(key, True) is not True for key in ("has_data", "hasData")):
                raise ValueError("missing trend observation")
            value = first.get("extracted_value")
            if value is None:
                value = first.get("value")
        row = {"date": label, "value": value}
        if ongoing:
            # 剔除进行中周期前，按原始顺序检查整批日期，避免后续排序掩盖乱序。
            if not parse_google_trends_payload({"data": [row]})[0]:
                raise ValueError("invalid partial observation")
            history_dates = [_trend_date(r["date"]) for r in data]
            if (
                len(history_dates) < 2
                or not all(earlier < later for earlier, later in pairwise(history_dates))
                or history_dates[-1] >= _trend_date(label)
            ):
                raise ValueError("insufficient or unordered trend history")
            break
        data.append(row)
    # 只在整批时间戳均符合月度间隔时缩短标签，保留原日期与数值的对应关系。
    if (
        len(dates) == len(data) >= 2
        and len({(day.year, day.month) for day in dates}) == len(dates)
        and all(28 <= (later - earlier).days <= 31 for earlier, later in pairwise(sorted(dates)))
    ):
        for row in data:
            row["date"] = row["date"][:7]
    return _complete_trends({"source": source, "data": data})


_PRODUCT_SOURCE = "SearchApi (Amazon Product)"
_Product = tuple[list[MarketListingSample], list[ReviewSample]]


@dataclass(frozen=True)
class _CachedProduct:
    rows: _Product
    updated_at: tuple[datetime, datetime]

    def fresh(self, now: datetime, ttl: float) -> _Product:
        return (
            self.rows[0] if (now - self.updated_at[0]).total_seconds() < ttl else [],
            self.rows[1] if (now - self.updated_at[1]).total_seconds() < ttl else [],
        )


_PRODUCT_LIMIT = 256
_PRODUCTS: dict[_ProductKey, _CachedProduct] = {}
_CACHE_LOCK = Lock()
_PRODUCT_LOCKS = tuple(Lock() for _ in range(64))


def _has_content(value: object) -> bool:
    if isinstance(value, dict):
        return any(_has_content(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_content(item) for item in value)
    return isinstance(value, str) and value.strip().lower() not in {"", "false"}


def _media_items(value: object) -> list[str | dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, (str, dict)) and _has_content(item)]


def _has_a_plus(value: object) -> bool:
    if isinstance(value, dict):
        for flag in ("has_a_plus", "enabled", "is_enabled"):
            if flag in value and value[flag] is not True:
                return False
        return value.get("has_a_plus") is True or _has_content(value)
    if isinstance(value, list):
        return any(
            _has_content(item) if isinstance(item, str) else _has_a_plus(item) for item in value
        )
    return value is True


def _listing(
    row: dict[str, Any], market: Marketplace, asin: str = ""
) -> MarketListingSample | None:
    data = dict(row)
    data.setdefault("asin", row.get("ASIN", asin))
    if "评论数" in row:
        data.setdefault("review_count", row["评论数"])
    if row.get("extracted_price") is not None or "currency" in row:
        # A bare extracted number must not override a price in another currency.
        if isinstance(row.get("price"), str) and row["price"].strip():
            data.pop("extracted_price", None)
        data["price"] = _product_price(data, market)
    data.setdefault(
        "review_count",
        row.get("reviews_count", row.get("ratings_total", row.get("reviews", row.get("ratings")))),
    )
    data.setdefault("product_url", row.get("link") or row.get("商品链接"))
    if isinstance(data.get("brand"), dict):
        data["brand"] = data["brand"].get("name")
    images = _media_items(row.get("images"))
    first = images[0] if images else None
    data.setdefault(
        "image_url",
        row.get("thumbnail")
        or row.get("image")
        or row.get("商品图片")
        or (first.get("link") if isinstance(first, dict) else first),
    )
    data.setdefault("image_count", len(images))
    bullets = (
        row.get("feature_bullets")
        or row.get("feature_bullets_flat")
        or row.get("bullet_points")
        or row.get("features")
        or row.get("about_this_item")
    )
    if isinstance(bullets, list):
        data.setdefault("bullet_count", sum(1 for b in bullets if isinstance(b, str) and b.strip()))
    data.setdefault("has_video", bool(_media_items(row.get("videos"))))
    data.setdefault("has_a_plus", _has_a_plus(row.get("a_plus_content", row.get("a_plus"))))
    ranks = (
        row.get("bestsellers_rank") or row.get("best_sellers_rank") or row.get("best_seller_rank")
    )
    if isinstance(ranks, list) and ranks:
        ranks = ranks[0]
    data.setdefault("bsr", ranks.get("rank") if isinstance(ranks, dict) else ranks)
    try:
        return parse_amazon_crawler_record(data, market)
    except (ArithmeticError, ValueError, TypeError):
        return None


def _review(row: dict[str, Any], market: Marketplace, asin: str) -> ReviewSample | None:
    rating = parse_amazon_rating(row.get("rating"))
    body = (
        row.get("text")
        or row.get("body")
        or row.get("review")
        or row.get("snippet")
        or row.get("content")
    )
    if rating and rating >= 1 and rating == int(rating) and isinstance(body, str) and body.strip():
        return ReviewSample(asin, rating, body, market)
    return None


def _product_price(record: dict[str, Any], market: Marketplace) -> Money | None:
    currency = marketplace_currency(market)
    for offer in (record.get("buybox"), record.get("buybox_winner"), record):
        if not isinstance(offer, dict):
            continue
        values = (
            offer.get("extracted_price"),
            offer.get("price"),
            offer.get("amount") if offer is not record else None,
        )
        # extracted_price 可能不带币种，先核验报价及其价格对象。
        for metadata in (offer, *values):
            if (
                isinstance(metadata, dict)
                and "currency" in metadata
                and str(metadata["currency"]).strip().upper() != currency
            ):
                return None
        for value in values:
            if isinstance(value, dict):
                value = value.get("extracted_price", value.get("value", value.get("amount")))
            price = parse_amazon_price(value, currency)
            if price is not None:
                return price
    return None


def _clean_text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _product_brand(record: dict[str, Any]) -> str | None:
    brand = record.get("brand")
    direct = _clean_text(brand.get("name") if isinstance(brand, dict) else brand)
    if direct:
        return direct
    for field in ("attributes", "specifications"):
        entries = record.get(field)
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            value = _clean_text(entry.get("value"))
            if value and any(_clean_text(entry.get(k)).lower() == "brand" for k in ("name", "key")):
                return value
    return None


def _summary_reviews(summary: dict[str, Any], market: Marketplace, asin: str) -> list[ReviewSample]:
    reviews = []
    seen: set[tuple[str, str]] = set()
    aspects = summary.get("aspects")
    for aspect in aspects if isinstance(aspects, list) else []:
        if not isinstance(aspect, dict):
            continue
        snippets = aspect.get("review_snippets")
        if not isinstance(snippets, list):
            continue
        name = _clean_text(aspect.get("name")) or None
        sentiment = _clean_text(aspect.get("sentiment")).lower()
        if sentiment not in ("positive", "negative", "mixed"):
            sentiment = "mixed"
        for row in snippets:
            if not isinstance(row, dict):
                continue
            text = (
                _clean_text(row.get("snippet"))
                or _clean_text(row.get("text"))
                or _clean_text(row.get("body"))
            )
            if not text:
                continue
            path = re.split(r"[?#]", _clean_text(row.get("link")), maxsplit=1)[0]
            review_id = path.rstrip("/").rsplit("/", 1)[-1]
            key = ("id", review_id) if re.fullmatch("R[A-Za-z0-9]+", review_id) else ("text", text)
            if key in seen:
                continue
            seen.add(key)
            reviews.append(ReviewSample(asin, None, text, market, sentiment=sentiment, aspect=name))
    if not reviews and (body := _clean_text(summary.get("summary"))):
        reviews.append(ReviewSample(asin, None, body, market, sentiment="mixed", aspect="summary"))
    return reviews


def _product_reviews(
    payload: dict[str, Any], product: dict[str, Any], market: Marketplace, asin: str
) -> list[ReviewSample]:
    groups: list[Any] = []
    for source in (payload, product):
        results = source.get("review_results")
        if isinstance(results, dict):
            groups.extend([results.get("local"), results.get("global")])
        else:
            groups.append(results)
        groups.extend([source.get("top_reviews"), source.get("reviews")])
        if product is payload:
            break
    reviews = []
    ids: set[str] = set()
    anonymous: set[tuple[Decimal, str]] = set()
    for items in groups:
        if not isinstance(items, list):
            continue
        for row in items:
            if not isinstance(row, dict):
                continue
            # SearchApi 的 asin 既可能标识商品，也可能标识评论。
            row_asin = str(row.get("asin") or "").strip()
            review_id = str(row.get("id") or row.get("review_id") or "").strip()
            if row_asin and row_asin.upper() != asin:
                if row_asin != row.get("id") and not re.fullmatch("R[A-Za-z0-9]+", row_asin):
                    continue
                review_id = review_id or row_asin
            review = _review(row, market, asin)
            if review is None or review.rating is None:
                continue
            if review_id:
                if review_id in ids:
                    continue
                ids.add(review_id)
            else:
                key = (review.rating, review.text.strip())
                if key in anonymous:
                    continue
                anonymous.add(key)
            reviews.append(review)
    summary = payload.get("ai_summary")
    if not reviews and isinstance(summary, dict):
        return _summary_reviews(summary, market, asin)
    return reviews


def _unique_asins(asins: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(a.upper() for a in asins if re.fullmatch("[A-Za-z0-9]+", a)))


def _trends_session(proxy: str | None) -> Transport:
    validate_trends_proxy(proxy)
    cookies = HTTPCookieProcessor(CookieJar())
    opener = (
        build_opener(ProxyHandler({"https": proxy, "http": proxy}), cookies)
        if proxy
        else build_opener(cookies)
    )

    def send(url: str, headers: dict[str, str], timeout: float) -> tuple[int, str]:
        with opener.open(Request(url, headers=headers), timeout=timeout) as response:
            return _read_response(response, int(response.status))

    return send


class HttpResearchDataProvider:
    def __init__(
        self,
        delay_seconds: float = 1.5,
        max_retries: int = 3,
        timeout_seconds: float = 15,
        transport: Transport | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        searchapi_api_key: str | None = None,
        serpapi_api_key: str | None = None,
        supplier_catalog_path: Path | None = None,
        erp_supplier_fetcher: Callable[[str], Sequence[SupplierOffer]] | None = None,
        trends_proxy: str | None = None,
        product_cache_ttl_seconds: float = 6 * 3600,
        fx_resolver: Callable[[date | None], ExchangeRate | None] | None = None,
    ) -> None:
        validate_trends_proxy(trends_proxy)
        if not 0 <= product_cache_ttl_seconds < float("inf"):
            raise ValueError("invalid product cache TTL")
        self.product_cache_ttl_seconds = product_cache_ttl_seconds
        if delay_seconds < 0 or max_retries < 0 or timeout_seconds <= 0:
            raise ValueError("invalid request settings")
        self.delay_seconds = delay_seconds
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self._searchapi_api_key = searchapi_api_key
        # Share cached products only between collectors using the same account.
        self._product_scope = hashlib.sha256((searchapi_api_key or "").encode()).digest()
        self._serpapi_api_key = serpapi_api_key
        self.fx_resolver = fx_resolver
        self._supplier_catalog_path = supplier_catalog_path
        self._erp_supplier_fetcher = erp_supplier_fetcher
        self._transport = transport or _transport
        self._sleep = sleep_fn or time.sleep
        self._lock = Lock()
        self._search_lock = Lock()
        self._search_scope = object()
        self._searches: dict[
            tuple[Marketplace, str], tuple[float, Sample[MarketListingSample]]
        ] = {}
        self._trends_proxy = trends_proxy
        self._reference = InMemoryResearchDataProvider()
        load_p1_data(self._reference)

    def _get(
        self,
        url: str,
        *,
        bearer: str | None = None,
        paid: bool = False,
        amazon_currency: str | None = None,
        once: bool = False,
        transport: Transport | None = None,
        source: str | None = None,
    ) -> str:
        scope = source or urlsplit(url).netloc
        budget = _BUDGET.get()
        if not paid and budget and scope in budget.blocked_sources:
            raise _CollectionError("反爬验证拦截，已停止直连采集并降级")
        headers = {"User-Agent": "JunCommerce/1.0"}
        if bearer:
            headers["Authorization"] = "Bearer " + bearer
        if amazon_currency:
            # Amazon may otherwise localize prices to the collector's location.
            headers["Cookie"] = f"i18n-prefs={amazon_currency}"
        retries = 0 if once or paid else self.max_retries
        for attempt in range(retries + 1):
            retry_after = None
            body = ""
            try:
                with self._lock:
                    if self.delay_seconds:
                        self._sleep(self.delay_seconds)
                    if not paid and budget:
                        budget.direct_attempts += 1
                    status, body = (transport or self._transport)(
                        url, headers, self.timeout_seconds
                    )
            except _CollectionError:
                raise
            except HTTPError as exc:
                status = exc.code
                try:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    if exc.fp is not None:
                        status, body = _read_response(exc, status)
                finally:
                    if exc.fp is not None:
                        exc.close()
            except (TimeoutError, URLError) as exc:
                if isinstance(exc, URLError) and not isinstance(exc.reason, TimeoutError):
                    _LOG.warning("采集连接失败")
                    raise _CollectionError("连接失败") from None
                status = 0
            except Exception:
                _LOG.warning("采集请求失败")
                raise _CollectionError("请求失败") from None
            body = body[: _body_limit(status)]
            if status == 403 or is_anti_bot_html(body):
                if not paid and budget:
                    budget.blocked_sources.add(scope)
                raise _CollectionError(f"HTTP {status} 反爬验证拦截，已停止直连采集并降级")
            if status == 200:
                return body
            _LOG.warning("采集失败 HTTP %s", status or "timeout")
            if attempt == retries or (status not in (0, 429) and not 500 <= status < 600):
                break
            delay = 2.0**attempt
            if isinstance(retry_after, str) and re.fullmatch("[0-9]+", retry_after.strip()):
                digits = retry_after.strip().lstrip("0")
                delay = 10.0 if len(digits) > 1 else int(digits or "0")
            self._sleep(delay)
        raise _CollectionError(f"HTTP {status}" if status else "请求超时")

    def _rows(
        self,
        url: str,
        name: str,
        failures: dict[str, str],
        asin: str = "",
        *,
        reviews: bool = False,
        currency: str | None = None,
        scope: str | None = None,
    ) -> list[dict[str, Any]]:
        try:
            body = self._get(url, once=reviews, amazon_currency=currency, source=scope)
            records = _records(body, asin, reviews, currency or "USD")
            if not all(isinstance(row, dict) for row in records):
                failures[name] = "响应解析失败"
            return [row for row in records if isinstance(row, dict)]
        except _CollectionError as exc:
            failures[name] = str(exc)
        except Exception:
            failures[name] = "响应解析失败"
        return []

    def fetch_market_listings(
        self, keyword: str, marketplace: Marketplace
    ) -> Sample[MarketListingSample]:
        return self.fetch_competitors(keyword, marketplace)

    @contextmanager
    def _paid_query(self, engine: str, **params: str) -> Iterator[_PaidResponse]:
        if self._searchapi_api_key:
            endpoint = "https://www.searchapi.io/api/v1/search"
        elif engine == "google_trends" and self._serpapi_api_key:
            endpoint = "https://serpapi.com/search.json"
            params["api_key"] = self._serpapi_api_key
        else:
            raise _CollectionError("未配置查询接口")
        url = endpoint + "?" + urlencode({"engine": engine, **params})
        with research_request() as budget:
            budget.reserve(engine)
            index = len(budget.attempts) - 1
            outcome = "failed"
            try:
                # Count timeouts as attempts and never retry a paid request.
                body = self._get(url, bearer=self._searchapi_api_key, paid=True)
                payload = json.loads(body, parse_float=Decimal)
                if not isinstance(payload, dict) or payload.get("error"):
                    raise _CollectionError("查询失败")
                result = _PaidResponse(payload)
                yield result
                outcome = "success" if result.usable else "empty"
            finally:
                budget.outcomes[index] = outcome

    def _product(self, market: Marketplace, asin: str, *, reviews: bool = False) -> _Product:
        domain = "amazon." + _SITES[market][0]
        with self._paid_query("amazon_product", asin=asin, amazon_domain=domain) as response:
            rows = self._parse_product(response.payload, market, asin, domain)
            response.usable = bool(rows[int(reviews)])
            return rows

    @staticmethod
    def _parse_product(
        payload: dict[str, Any], market: Marketplace, asin: str, domain: str
    ) -> _Product:
        product = payload.get("product")
        if not isinstance(product, dict) or not product:
            product = payload.get("product_results", payload)
        if not isinstance(product, dict):
            raise _CollectionError("商品不匹配")
        record = {**payload, **product}
        for source in (payload, product):
            if str(source.get("asin", source.get("ASIN", asin))).upper() != asin:
                raise _CollectionError("商品不匹配")
        record["price"] = _product_price(record, market)
        record["brand"] = _product_brand(record)
        record.pop("extracted_price", None)
        record.setdefault("product_url", record.get("link") or f"https://www.{domain}/dp/{asin}")
        listing = _listing(record, market, asin)
        reviews = _product_reviews(payload, product, market, asin)
        return ([listing] if listing else [], reviews)

    @staticmethod
    def clear_product_cache() -> None:
        with _CACHE_LOCK:
            _PRODUCTS.clear()

    def _asin_rows(
        self, market: Marketplace, asin: str, failures: dict[str, str], *, reviews: bool
    ) -> tuple[_Product, bool, datetime]:
        key = (market, asin.upper(), self._product_scope)
        # 查询与填充同一临界区，详情和评论并发回退只扣一次额度。
        with _PRODUCT_LOCKS[hash(key) % len(_PRODUCT_LOCKS)]:
            index = int(reviews)
            budget = _BUDGET.get()
            with _CACHE_LOCK:
                cached = _PRODUCTS.get(key) if self._searchapi_api_key else None
            if cached and cached.fresh(datetime.now(UTC), self.product_cache_ttl_seconds)[index]:
                if budget and (key, index) not in budget._seen_products:
                    budget.cache_hits += 1
                    budget._seen_products.add((key, index))
                return cached.rows, True, cached.updated_at[index]
            if (
                reviews
                and budget
                and ("amazon_product" in budget.attempts or "评论抽样" in failures)
            ):
                # Still accept cached comments, but don't fan out to every product page.
                failures.setdefault("评论抽样", "每次调研最多付费查询一件商品的评论")
                return ([], []), False, datetime.now(UTC)
            url = f"https://www.amazon.{_SITES[market][0]}/dp/{asin}"
            direct: _Product = ([], [])
            for row in self._rows(
                url,
                asin,
                failures,
                "" if reviews else asin,
                reviews=reviews,
                currency=marketplace_currency(market),
            ):
                if reviews:
                    if str(row.get("asin", asin)).upper() != key[1]:
                        continue
                    review = _review(row, market, asin)
                    if review:
                        direct[1].append(review)
                    else:
                        failures[asin] = "评论解析失败"
                else:
                    listing = _listing(row, market, asin)
                    if listing is None:
                        failures[asin] = "商品解析失败"
                    elif listing.asin.upper() == key[1]:
                        direct[0].append(listing)
            if any(direct) or not self._searchapi_api_key:
                return direct, False, datetime.now(UTC)
            try:
                result = self._product(market, key[1], reviews=reviews)
                now = datetime.now(UTC)
                if any(result) and self.product_cache_ttl_seconds:
                    # 补齐缺失部分时保留另一部分的采集时间，避免延长旧数据的有效期。
                    old: _Product = (
                        cached.fresh(now, self.product_cache_ttl_seconds) if cached else ([], [])
                    )
                    if budget:
                        # Reusing comments from this run's product query is not a historical hit.
                        for part, rows in enumerate(result):
                            if rows and not old[part]:
                                budget._seen_products.add((key, part))
                    entry = _CachedProduct(
                        (old[0] or result[0], old[1] or result[1]),
                        (
                            cached.updated_at[0] if cached and old[0] else now,
                            cached.updated_at[1] if cached and old[1] else now,
                        ),
                    )
                    with _CACHE_LOCK:
                        _PRODUCTS.pop(key, None)
                        _PRODUCTS[key] = entry
                        if len(_PRODUCTS) > _PRODUCT_LIMIT:
                            _PRODUCTS.pop(next(iter(_PRODUCTS)))
                failures.pop(asin, None)
                return result, True, now
            except _LimitReachedError as exc:
                failures["评论抽样" if reviews else asin] = str(exc)
                return direct, False, datetime.now(UTC)
            except Exception:
                failures[asin] = "商品查询失败"
                return direct, True, datetime.now(UTC)

    @research_request()
    def fetch_competitors(
        self, keyword: str, marketplace: Marketplace, asins: Sequence[str] = ()
    ) -> Sample[MarketListingSample]:
        rows: list[MarketListingSample] = []
        failures: dict[str, str] = {}
        if asins:
            sources = []
            stamps: list[datetime] = []
            for asin in _unique_asins(asins):
                product, paid, stamp = self._asin_rows(marketplace, asin, failures, reviews=False)
                if product[0]:
                    stamps.append(stamp)
                rows.extend(product[0])
                sources.append(_PRODUCT_SOURCE if paid else "Amazon 详情")
            return _sample(
                rows,
                " / ".join(dict.fromkeys(sources)) or "Amazon 详情",
                failures,
                updated_at=min(stamps, default=None),
            )

        # Share failures within a run, but only successful samples across runs.
        key = (marketplace, keyword)
        budget = _BUDGET.get()
        request_key = (self._search_scope, marketplace, keyword)
        if budget and request_key in budget.searches:
            return budget.searches[request_key]
        with self._search_lock:
            previous = self._searches.get(key)
            if previous and previous[0] > time.monotonic():
                if budget:
                    budget.cache_hits += 1
                    budget.searches[request_key] = previous[1]
                return previous[1]
            sample = self._search_listings(keyword, marketplace)
            if budget:
                budget.searches[request_key] = sample
            if (
                sample[0]
                and not isinstance(sample[0], IncompleteRows)
                and self.product_cache_ttl_seconds
            ):
                self._searches.pop(key, None)
                self._searches[key] = (time.monotonic() + self.product_cache_ttl_seconds, sample)
                if len(self._searches) > 128:
                    self._searches.pop(next(iter(self._searches)))
            return sample

    def _search_listings(
        self, keyword: str, marketplace: Marketplace
    ) -> Sample[MarketListingSample]:
        rows: list[MarketListingSample] = []
        failures: dict[str, str] = {}
        domain = "amazon." + _SITES[marketplace][0]
        url = f"https://www.{domain}/s?" + urlencode({"k": keyword})
        for record in self._rows(
            url, "Amazon", failures, currency=marketplace_currency(marketplace)
        ):
            sample = _listing(record, marketplace)
            if sample:
                rows.append(sample)
            else:
                failures["Amazon"] = "商品解析失败"
        if not self._searchapi_api_key or any(row.price is not None for row in rows):
            return _sample(rows, "Amazon 搜索", failures)
        backup: list[MarketListingSample] = []
        backup_failures: dict[str, str] = {}
        priced = False
        try:
            with self._paid_query("amazon_search", q=keyword, amazon_domain=domain) as response:
                for item in response.organic_results():
                    if isinstance(item, dict) and (sample := _listing(item, marketplace)):
                        backup.append(sample)
                    else:
                        backup_failures["Amazon"] = "商品解析失败"
                priced = response.usable = any(row.price is not None for row in backup)
        except _LimitReachedError as exc:
            failures["付费查询"] = str(exc)
            if rows:
                failures["Amazon"] = "缺少站点币种价格"
            return _sample(rows, "Amazon 搜索", failures)
        except Exception:
            backup_failures["Amazon"] = "搜索失败"
        if rows and not priced:
            # Preserve the original sample without mixing rows from separate searches.
            failures["Amazon"] = "缺少站点币种价格"
            return _sample(rows, "Amazon 搜索", failures)
        if backup and not priced:
            backup_failures["Amazon"] = "缺少站点币种价格"
        return _sample(backup, "SearchApi (Amazon Search)", backup_failures)

    @research_request()
    def fetch_reviews(
        self, asins: Sequence[str], marketplace: Marketplace, max_reviews: int = 100
    ) -> Sample[ReviewSample]:
        rows: list[ReviewSample] = []
        failures: dict[str, str] = {}
        sources = []
        stamps: list[datetime] = []
        for asin in _unique_asins(asins):
            product, paid, stamp = self._asin_rows(marketplace, asin, failures, reviews=True)
            if product[1]:
                stamps.append(stamp)
            rows.extend(product[1])
            sources.append(_PRODUCT_SOURCE if paid else "Amazon 评论")
            if len(rows) >= max_reviews:
                break
        return _sample(
            rows[:max_reviews],
            " / ".join(dict.fromkeys(sources)) or "Amazon 评论",
            failures,
            updated_at=min(stamps, default=None),
        )

    @research_request()
    def fetch_trend_series(
        self, keyword: str, marketplace: Marketplace, timeframe: str = "12m"
    ) -> Sample[TrendPoint]:
        session = self._transport
        root = "https://trends.google.com/trends/"

        def request(path: str, req: object, token: str = "") -> Any:
            params = {"hl": "en-US", "tz": "0", "req": json.dumps(req)}
            if token:
                params["token"] = token
            body = self._get(
                root + "api/" + path + "?" + urlencode(params),
                transport=session,
                once=bool(self._searchapi_api_key or self._serpapi_api_key),
            )
            return json.loads(body.lstrip(")]}', \n"), parse_float=Decimal)

        source = "Google Trends"
        geo = "GB" if marketplace == Marketplace.UK else marketplace.value
        period = "today " + timeframe[:-1] + "-" + timeframe[-1:]
        try:
            if session is _transport:
                session = _trends_session(self._trends_proxy)
                self._get(root, transport=session, once=True)
            payload = request(
                "explore",
                {
                    "comparisonItem": [{"keyword": keyword, "geo": geo, "time": period}],
                    "category": 0,
                    "property": "",
                },
            )
            if "widgets" in payload:
                widget = next(w for w in payload["widgets"] if w["id"] == "TIMESERIES")
                payload = request("widgetdata/multiline", widget["request"], widget["token"])
            if "default" in payload:
                result = _timeline_series(payload["default"]["timelineData"], source, native=True)
            else:
                result = _complete_trends({**payload, "source": source})
            if result[0]:
                return result
        except Exception:
            _LOG.warning("趋势序列不可用")
        if self._searchapi_api_key or self._serpapi_api_key:
            try:
                vendor = "SearchApi" if self._searchapi_api_key else "SerpApi"
                source = f"{vendor} (Google Trends)"
                with self._paid_query(
                    "google_trends", q=keyword, geo=geo, date=period, data_type="TIMESERIES"
                ) as response:
                    timeline = response.payload["interest_over_time"]["timeline_data"]
                    result = _timeline_series(timeline, source, native=False)
                    response.usable = len(result[0]) >= 2
                    if result[0]:
                        return result
            except _LimitReachedError:
                source = "Google Trends"
            except Exception:
                _LOG.warning("趋势备用查询失败")
        return _sample((), source)

    def fetch_category_tree(
        self, category_name: str | None = None, max_depth: int = 3
    ) -> Sample[CategoryNode]:
        nodes, _, stamp = self._reference.fetch_category_tree(category_name, max_depth)
        return nodes, "categories.json", stamp

    def get_keyword_fallbacks(self, marketplace: Marketplace) -> Sequence[KeywordTemplate]:
        return self._reference.get_keyword_fallbacks(marketplace)

    def fetch_keyword_suggestions(
        self, seed_keyword: str, marketplace: Marketplace, max_keywords: int = 20
    ) -> Sample[KeywordTemplate]:
        suffix, mid = _SITES[marketplace]
        params = urlencode(
            {"prefix": seed_keyword, "mid": mid, "alias": "aps", "limit": max_keywords}
        )
        rows = []
        try:
            body = self._get(f"https://completion.amazon.{suffix}/api/2017/suggestions?{params}")
            payload = json.loads(body, parse_float=Decimal)
            choices = payload["suggestions"] if isinstance(payload, dict) else payload[1]
            template = self.get_keyword_fallbacks(marketplace)[0]
            for item in choices:
                word = item.get("value") if isinstance(item, dict) else item
                if isinstance(word, str) and word.strip():
                    rows.append(replace(template, text=word.strip()))
        except Exception:
            _LOG.warning("搜索建议不可用")
        return _sample(rows[:max_keywords], "Amazon Autocomplete (estimated volume and CPC)")

    @research_request()
    def fetch_suppliers(
        self,
        product_name: str,
        platforms: Sequence[str] = ("1688", "Alibaba"),
        min_price: Money | None = None,
        max_price: Money | None = None,
        max_moq: int | None = None,
    ) -> Sample[SupplierOffer]:
        urls = {
            "1688": "https://s.1688.com/selloffer/offer_search.htm?"
            + urlencode({"keywords": product_name}),
            "Alibaba": "https://www.alibaba.com/trade/search?"
            + urlencode({"SearchText": product_name}),
        }
        offers = []
        failures: dict[str, str] = {}
        for platform, url in urls.items():
            if platform not in platforms:
                continue
            for row in self._rows(url, platform, failures, scope=f"supplier:{platform}"):
                if row.get("platform", platform) != platform:
                    continue
                try:
                    offers.append(_offer(row, platform, url))
                except (KeyError, ValueError, TypeError, InvalidOperation, AttributeError):
                    failures[platform] = "报价解析失败"
        source = " / ".join(platform for platform in urls if platform in platforms)
        source += "（缺失营收以 0 占位）"
        if not offers and (self._supplier_catalog_path or self._erp_supplier_fetcher):
            sources = []
            fallback_failures = {}
            if self._supplier_catalog_path:
                sources.append("本地报价表")
                try:
                    offers.extend(_catalog_offers(self._supplier_catalog_path, product_name))
                except Exception:
                    fallback_failures["本地报价表"] = "读取失败"
            if self._erp_supplier_fetcher:
                sources.append(
                    "ERP 供应商库（缺失平台按 CNY→1688、USD→Alibaba 分组，缺失评分以 0 占位）"
                )
                try:
                    offers.extend(self._erp_supplier_fetcher(product_name))
                except Exception:
                    fallback_failures["ERP 供应商库"] = "读取失败"
            source = " / ".join(sources) + "（缺失营收以 0 占位）"
            failures = fallback_failures
            offers = [o for o in offers if o.platform in platforms]
        if not offers and self._searchapi_api_key:
            queried = []
            paid_failures: dict[str, str] = {}
            for platform, engine in (("1688", "search_1688"), ("Alibaba", "alibaba_search")):
                if platform not in platforms:
                    continue
                try:
                    with self._paid_query(engine, q=product_name) as response:
                        for item in response.organic_results():
                            if not isinstance(item, dict):
                                paid_failures[platform] = "报价解析失败"
                                continue
                            try:
                                offers.append(_search_offer(item, platform))
                                response.usable = True
                            except (
                                KeyError,
                                ValueError,
                                TypeError,
                                ArithmeticError,
                                AttributeError,
                            ):
                                paid_failures[platform] = "报价解析失败"
                except _LimitReachedError as exc:
                    paid_failures[platform] = str(exc)
                    continue
                except Exception:
                    paid_failures[platform] = "报价查询失败"
                queried.append(platform)
            if queried:
                source = f"SearchApi ({' / '.join(queried)})"
                failures = paid_failures
            else:
                failures.update(paid_failures)
        bound = min_price or max_price
        if (
            bound
            and self.fx_resolver
            and any(o.unit_price.currency != bound.currency for o in offers)
        ):
            stamp = datetime.now(UTC)
            try:
                fx = self.fx_resolver(stamp.date())
            except Exception:
                fx = None
            if fx is not None:
                result = compute_supplier_sourcing(
                    product_name,
                    offers,
                    platforms=platforms,
                    min_price=min_price,
                    max_price=max_price,
                    max_moq=max_moq,
                    source=source,
                    updated_at=stamp,
                    fx=fx,
                    allow_partial_fx=True,
                )
                return _sample(result.data.offers, source, failures)
        # 无汇率时按币种分别筛选，禁止跨币种比较。
        filtered: list[SupplierOffer] = []
        for currency in dict.fromkeys(o.unit_price.currency for o in offers):
            if any(b and b.currency != currency for b in (min_price, max_price)):
                continue
            group = [o for o in offers if o.unit_price.currency == currency]
            result = compute_supplier_sourcing(
                product_name,
                group,
                platforms=platforms,
                min_price=min_price,
                max_price=max_price,
                max_moq=max_moq,
                source=source,
                updated_at=datetime.now(UTC),
            )
            filtered.extend(result.data.offers)
        return _sample(filtered, source, failures)


def build_research_data_provider(
    settings: Settings,
) -> InMemoryResearchDataProvider | HttpResearchDataProvider:
    if settings.research_data_mode == "golden":
        return load_golden_research_provider()
    fetcher = None
    base_url = settings.erp_base_url
    if settings.erp_mode == "http" and base_url and settings.erp_app_id and settings.erp_app_secret:
        adapter = JunCommerceERPAdapter(
            base_url, settings.erp_app_id, settings.erp_app_secret.get_secret_value()
        )
        fetcher = partial(_erp_offers, adapter, base_url)
    return HttpResearchDataProvider(
        searchapi_api_key=settings.searchapi_api_key.get_secret_value()
        if settings.searchapi_api_key
        else None,
        serpapi_api_key=settings.serpapi_api_key.get_secret_value()
        if settings.serpapi_api_key
        else None,
        product_cache_ttl_seconds=settings.cache_ttl_hours * 3600,
        trends_proxy=settings.trends_proxy.get_secret_value() if settings.trends_proxy else None,
        supplier_catalog_path=settings.supplier_catalog_path,
        erp_supplier_fetcher=fetcher,
        delay_seconds=settings.scraper_delay_seconds,
        max_retries=settings.scraper_max_retries,
        timeout_seconds=settings.scraper_timeout_seconds,
    )
