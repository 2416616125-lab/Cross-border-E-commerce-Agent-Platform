from __future__ import annotations

import csv
import json
import logging
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from functools import partial
from html.parser import HTMLParser
from itertools import pairwise
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, TypeVar
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urljoin, urlsplit
from urllib.request import Request, urlopen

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


def _transport(url: str, headers: dict[str, str], timeout: float) -> tuple[int, str]:
    request = Request(url)
    for name, value in headers.items():
        request.add_unredirected_header(name, value)
    with urlopen(request, timeout=timeout) as response:
        return int(response.status), response.read().decode(
            response.headers.get_content_charset() or "utf-8", errors="replace"
        )


T = TypeVar("T")


class _CollectionError(Exception):
    pass


def _sample(rows: Sequence[T], source: str, failures: dict[str, str] | None = None) -> Sample[T]:
    if failures:
        return IncompleteRows(rows, failures), source + "（采集失败）", datetime.now(UTC)
    if failures is not None:
        return tuple(rows), source, datetime.now(UTC)
    return tuple(rows), source if rows else source + "（采集失败或无样本）", datetime.now(UTC)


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
        elif tokens & {"acrCustomerReviewText", "s-underline-text", "review-count"}:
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
            if field == "review_count" and parse_amazon_review_count(value) is None:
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


def _offer(row: dict[str, Any], platform: str, base: str) -> SupplierOffer:
    price = str(row.get("unit_price", row.get("price", ""))).strip()
    currency = (row.get("currency") or "").strip().upper()
    symbols = {
        "CA$": "CAD",
        "C$": "CAD",
        "US$": "USD",
        "£": "GBP",
        "€": "EUR",
        "¥": "CNY",
        "￥": "CNY",
        "$": "USD",
    }
    amount = price
    for prefix, inferred in symbols.items():
        if price.startswith(prefix):
            if currency and prefix != "$" and currency != inferred:
                raise ValueError("currency mismatch")
            currency = currency or inferred
            amount = price.removeprefix(prefix).strip()
            break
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


def _timeline_series(timeline: object, source: str, *, native: bool) -> Sample[TrendPoint]:
    if not isinstance(timeline, list):
        raise ValueError("invalid timeline")
    data = []
    dates: list[date] = []
    for point in timeline:
        if not isinstance(point, dict):
            raise ValueError("invalid trend row")
        if any(point.get(key, False) is not False for key in ("isPartial", "partial_data")):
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
        data.append({"date": label, "value": value})
    # 只在整批时间戳均符合月度间隔时缩短标签，保留原日期与数值的对应关系。
    if (
        len(dates) == len(data) >= 2
        and len({(day.year, day.month) for day in dates}) == len(dates)
        and all((later - earlier).days >= 28 for earlier, later in pairwise(sorted(dates)))
    ):
        for row in data:
            row["date"] = row["date"][:7]
    return _complete_trends({"source": source, "data": data})


def _trend_api_series(body: str, source: str) -> Sample[TrendPoint]:
    timeline = json.loads(body, parse_float=Decimal)["interest_over_time"]["timeline_data"]
    return _timeline_series(timeline, source, native=False)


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
    ) -> None:
        if delay_seconds < 0 or max_retries < 0 or timeout_seconds <= 0:
            raise ValueError("invalid request settings")
        self.delay_seconds = delay_seconds
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self._searchapi_api_key = searchapi_api_key
        self._serpapi_api_key = serpapi_api_key
        self._supplier_catalog_path = supplier_catalog_path
        self._erp_supplier_fetcher = erp_supplier_fetcher
        self._transport = transport or _transport
        self._sleep = sleep_fn or time.sleep
        self._lock = Lock()
        self._reference = InMemoryResearchDataProvider()
        load_p1_data(self._reference)

    def _get(self, url: str, *, bearer: str | None = None, once: bool = False) -> str:
        headers = {"User-Agent": "JunCommerce/1.0"}
        if bearer:
            headers["Authorization"] = "Bearer " + bearer
        retries = 0 if once else self.max_retries
        for attempt in range(retries + 1):
            try:
                with self._lock:
                    if self.delay_seconds:
                        self._sleep(self.delay_seconds)
                    status, body = self._transport(url, headers, self.timeout_seconds)
                if status == 200:
                    if is_anti_bot_html(body):
                        raise _CollectionError("反爬页面")
                    return body
            except _CollectionError:
                raise
            except HTTPError as exc:
                status = exc.code
                exc.close()
            except (TimeoutError, URLError) as exc:
                if isinstance(exc, URLError) and not isinstance(exc.reason, TimeoutError):
                    _LOG.warning("采集连接失败")
                    raise _CollectionError("连接失败") from None
                status = 0
            except Exception:
                _LOG.warning("采集请求失败")
                raise _CollectionError("请求失败") from None
            _LOG.warning("采集失败 HTTP %s", status or "timeout")
            if attempt == retries or (status not in (0, 429) and not 500 <= status < 600):
                break
            self._sleep(2.0**attempt)
        raise _CollectionError(f"HTTP {status}" if status else "请求超时")

    def _rows(
        self,
        url: str,
        name: str,
        failures: dict[str, str],
        asin: str = "",
        *,
        reviews: bool = False,
        currency: str = "USD",
    ) -> list[dict[str, Any]]:
        try:
            records = _records(self._get(url, once=reviews), asin, reviews, currency)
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

    def fetch_competitors(
        self, keyword: str, marketplace: Marketplace, asins: Sequence[str] = ()
    ) -> Sample[MarketListingSample]:
        base = f"https://www.amazon.{_SITES[marketplace][0]}"
        rows = []
        failures: dict[str, str] = {}
        for asin in dict.fromkeys(asins or ("",)):
            if asins and not re.fullmatch("[A-Za-z0-9]+", asin):
                continue
            url = base + ("/dp/" + asin if asin else "/s?" + urlencode({"k": keyword}))
            name = asin or "Amazon"
            for record in self._rows(
                url, name, failures, asin, currency=marketplace_currency(marketplace)
            ):
                if asin:
                    record.setdefault("asin", record.get("ASIN", asin))
                try:
                    sample = parse_amazon_crawler_record(record, marketplace)
                except (ArithmeticError, ValueError, TypeError):
                    sample = None
                if sample is None:
                    failures[name] = "商品解析失败"
                elif not asin or sample.asin.upper() == asin.upper():
                    rows.append(sample)
        return _sample(rows, "Amazon 详情" if asins else "Amazon 搜索", failures)

    def fetch_reviews(
        self, asins: Sequence[str], marketplace: Marketplace, max_reviews: int = 100
    ) -> Sample[ReviewSample]:
        rows = []
        failures: dict[str, str] = {}
        for asin in dict.fromkeys(asins):
            if not re.fullmatch("[A-Za-z0-9]+", asin):
                continue
            url = f"https://www.amazon.{_SITES[marketplace][0]}/dp/{asin}"
            for row in self._rows(url, asin, failures, reviews=True):
                if row.get("asin", asin) != asin:
                    continue
                rating = parse_amazon_rating(row.get("rating"))
                body = row.get("text") or row.get("body")
                if (
                    rating
                    and rating >= 1
                    and rating == int(rating)
                    and isinstance(body, str)
                    and body.strip()
                ):
                    rows.append(ReviewSample(asin, rating, body, marketplace))
                    if len(rows) >= max_reviews:
                        return _sample(rows, "Amazon 评论", failures)
                else:
                    failures[asin] = "评论解析失败"
        return _sample(rows, "Amazon 评论", failures)

    def fetch_trend_series(
        self, keyword: str, marketplace: Marketplace, timeframe: str = "12m"
    ) -> Sample[TrendPoint]:
        def request(path: str, req: object, token: str = "") -> Any:
            params = {"hl": "en-US", "tz": "0", "req": json.dumps(req)}
            if token:
                params["token"] = token
            body = self._get(
                "https://trends.google.com/trends/api/" + path + "?" + urlencode(params)
            )
            return json.loads(body.lstrip(")]}', \n"), parse_float=Decimal)

        source = "Google Trends"
        try:
            geo = "GB" if marketplace == Marketplace.UK else marketplace.value
            period = "today " + timeframe[:-1] + "-" + timeframe[-1]
            if self._searchapi_api_key or self._serpapi_api_key:
                params = dict(
                    engine="google_trends", q=keyword, geo=geo, date=period, data_type="TIMESERIES"
                )
                if self._searchapi_api_key:
                    source = "SearchApi (Google Trends)"
                    endpoint = "https://www.searchapi.io/api/v1/search"
                else:
                    source = "SerpApi (Google Trends)"
                    endpoint = "https://serpapi.com/search.json"
                    params["api_key"] = self._serpapi_api_key or ""
                body = self._get(endpoint + "?" + urlencode(params), bearer=self._searchapi_api_key)
                result = _trend_api_series(body, source)
                return result if result[0] else _sample((), source)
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
                result = _complete_trends(payload)
            if result[0]:
                return result
        except Exception:
            _LOG.warning("趋势序列不可用")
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
            for row in self._rows(url, platform, failures):
                if row.get("platform", platform) != platform:
                    continue
                try:
                    offers.append(_offer(row, platform, url))
                except (KeyError, ValueError, TypeError, InvalidOperation, AttributeError):
                    failures[platform] = "报价解析失败"
        source = "1688 / Alibaba（缺失营收以 0 占位）"
        if failures and not offers and (self._supplier_catalog_path or self._erp_supplier_fetcher):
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
        supplier_catalog_path=settings.supplier_catalog_path,
        erp_supplier_fetcher=fetcher,
        delay_seconds=settings.scraper_delay_seconds,
        max_retries=settings.scraper_max_retries,
        timeout_seconds=settings.scraper_timeout_seconds,
    )
