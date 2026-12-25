from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from html.parser import HTMLParser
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

from .golden_loader import load_golden_research_provider, load_p1_data
from .in_memory import InMemoryResearchDataProvider, Sample
from .parsers import (
    is_anti_bot_html,
    parse_amazon_crawler_record,
    parse_amazon_rating,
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
    with urlopen(Request(url, headers=headers), timeout=timeout) as response:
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

    def __init__(self, asin: str = "") -> None:
        super().__init__()
        self.rows: list[dict[str, Any]] = []
        self.row: dict[str, Any] = {}
        if asin:
            self.row = {"asin": asin}
            self.rows.append(self.row)
        self.fields: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: v or "" for k, v in attrs}
        tokens = set(a.get("class", "").split()) | {a.get("id", ""), a.get("data-hook", "")}
        if (
            a.get("data-asin")
            or tokens
            & {"review", "offer-card", "organic-listing-offer", "search-card-item", "supplier-card"}
            or "data-moq" in a
        ):
            self.row = {k[5:].replace("-", "_"): v for k, v in a.items() if k.startswith("data-")}
            self.rows.append(self.row)
            self.fields.clear()
        if tag == "a" and a.get("href"):
            self.row.setdefault("url", a["href"])
        if tag in {"br", "img", "input", "meta", "hr", "source", "link", "wbr"}:
            return
        field = ""
        if tag == "h2" or tokens & {"productTitle", "title", "offer-title", "search-card-e-title"}:
            field = "title"
        elif tokens & {"a-offscreen", "price", "offer-price", "search-card-e-price-main"}:
            field = "price"
        elif tokens & {"a-icon-alt", "rating", "review-star-rating", "acrPopover", "store-rating"}:
            field = "rating"
        elif tokens & {"acrCustomerReviewText", "s-underline-text", "review-count"}:
            field = "review_count"
        elif "review-body" in tokens:
            field = "text"
        elif tokens & {"moq", "offer-moq", "search-card-m-sale-features__item"}:
            field = "moq"
        self.fields.append((tag, field))

    def handle_endtag(self, tag: str) -> None:
        for i in reversed(range(len(self.fields))):
            if self.fields[i][0] == tag:
                del self.fields[i:]
                break

    def handle_data(self, data: str) -> None:
        if data.strip():
            for _, field in reversed(self.fields):
                if field:
                    self.row.setdefault(field, data.strip())
                    break


def _records(body: str, asin: str = "") -> Sequence[object]:
    if body.lstrip().startswith("<"):
        parser = _Cards(asin)
        parser.feed(body)
        if asin and len(parser.rows) > 1 and parser.rows[0] == {"asin": asin}:
            parser.rows.pop(0)
        if not parser.rows:
            raise ValueError("unrecognized HTML")
        return parser.rows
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
    currency = row.get("currency") or ("CNY" if platform == "1688" else "USD")
    if price.startswith(("¥", "￥")):
        currency = "CNY"
    elif price.startswith(("$", "US$")):
        currency = "USD"
    amount = price.removeprefix("US$").lstrip("¥￥$ ")
    if not re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d{1,2})?", amount):
        raise ValueError("invalid offer price")
    amount = amount.replace(",", "")
    url = urljoin(base, row["url"])
    if not row["url"] or urlsplit(url).scheme not in {"https", "http"}:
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


class HttpResearchDataProvider:
    def __init__(
        self,
        delay_seconds: float = 1.5,
        max_retries: int = 3,
        timeout_seconds: float = 15,
        transport: Transport | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        if delay_seconds < 0 or max_retries < 0 or timeout_seconds <= 0:
            raise ValueError("invalid request settings")
        self.delay_seconds = delay_seconds
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self._transport = transport or _transport
        self._sleep = sleep_fn or time.sleep
        self._lock = Lock()
        self._reference = InMemoryResearchDataProvider()
        load_p1_data(self._reference)

    def _get(self, url: str) -> str:
        for attempt in range(self.max_retries + 1):
            try:
                with self._lock:
                    if self.delay_seconds:
                        self._sleep(self.delay_seconds)
                    status, body = self._transport(
                        url, {"User-Agent": "JunCommerce/1.0"}, self.timeout_seconds
                    )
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
            if attempt == self.max_retries or (status not in (0, 429) and not 500 <= status < 600):
                break
            self._sleep(2.0**attempt)
        raise _CollectionError(f"HTTP {status}" if status else "请求超时")

    def _rows(
        self, url: str, name: str, failures: dict[str, str], asin: str = ""
    ) -> list[dict[str, Any]]:
        try:
            records = _records(self._get(url), asin)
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
            for record in self._rows(url, name, failures, asin):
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
            url = f"https://www.amazon.{_SITES[marketplace][0]}/product-reviews/{asin}"
            for row in self._rows(url, asin, failures):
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

        try:
            geo = "GB" if marketplace == Marketplace.UK else marketplace.value
            period = "today " + timeframe[:-1] + "-" + timeframe[-1]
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
                payload = {
                    "data": [
                        {
                            "date": datetime.fromtimestamp(int(p["time"]), UTC).date().isoformat(),
                            "value": p["value"][0],
                        }
                        for p in payload["default"]["timelineData"]
                    ]
                }
            result = parse_google_trends_payload(payload)
            if result[0]:
                return result
        except Exception:
            _LOG.warning("趋势序列不可用")
        return _sample((), "Google Trends")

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
            payload = json.loads(body)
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
                source="1688 / Alibaba",
                updated_at=datetime.now(UTC),
            )
            filtered.extend(result.data.offers)
        return _sample(filtered, "1688 / Alibaba（缺失营收以 0 占位）", failures)


def build_research_data_provider(
    settings: Settings,
) -> InMemoryResearchDataProvider | HttpResearchDataProvider:
    if settings.research_data_mode == "golden":
        return load_golden_research_provider()
    return HttpResearchDataProvider(
        delay_seconds=settings.scraper_delay_seconds,
        max_retries=settings.scraper_max_retries,
        timeout_seconds=settings.scraper_timeout_seconds,
    )
