from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from decimal import Decimal, DecimalException

from jun_commerce.domain.product_research.models import MarketListingSample, Marketplace, TrendPoint
from jun_commerce.domain.shared.money import Money

_CURRENCIES = {
    Marketplace.US: "USD",
    Marketplace.UK: "GBP",
    Marketplace.DE: "EUR",
    Marketplace.JP: "JPY",
    Marketplace.CA: "CAD",
}
_SYMBOLS = {"$": "USD", "£": "GBP", "€": "EUR", "¥": "JPY", "CA$": "CAD", "C$": "CAD"}
# 即使运行时关闭了整数转换位数限制，也沿用默认的十进制输入上限。
_INTEGER_LIMIT = 10**4300
_MAX_PRICE_CENTS = 2**63 - 1
_MAX_PRICE = Decimal(f"{_MAX_PRICE_CENTS}e-2")


def marketplace_currency(marketplace: Marketplace) -> str:
    return _CURRENCIES[marketplace]


def _numeric_text(raw: object) -> str:
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, bool) or not isinstance(raw, (int, Decimal)):
        return ""
    if isinstance(raw, int) and abs(raw) >= _INTEGER_LIMIT:
        return ""
    try:
        return str(raw)
    except (DecimalException, ValueError, OverflowError):
        return ""


def _decimal_value(raw: object) -> Decimal | None:
    text = _numeric_text(raw)
    if not text:
        return None
    try:
        value = Decimal(text)
    except (DecimalException, ValueError, OverflowError):
        return None
    return value if value.is_finite() else None


def parse_amazon_price(raw: object, currency: str) -> Money | None:
    currency = currency.strip().upper()
    if currency not in _CURRENCIES.values() or isinstance(raw, (bool, float)):
        return None
    if isinstance(raw, Money):
        if (
            raw.currency != currency
            or not 0 <= raw.cents <= _MAX_PRICE_CENTS
            or (currency == "JPY" and raw.cents % 100)
        ):
            return None
        return raw
    if isinstance(raw, (Decimal, int)):
        amount = _decimal_value(raw)
    elif isinstance(raw, str):
        match = re.fullmatch(r"(CA\$|C\$|[$£€¥])?\s*([0-9][0-9.,]*)\s*([$£€¥])?", raw.strip())
        if not match or (match[1] and match[3]):
            return None
        symbol = match[1] or match[3]
        if symbol and _SYMBOLS[symbol] != currency and not (symbol == "$" and currency == "CAD"):
            return None
        digits = match[2]
        if currency == "EUR" and re.fullmatch(r"(?:\d{1,3}(?:\.\d{3})+|\d+)(?:,\d{1,2})?", digits):
            digits = digits.replace(".", "").replace(",", ".")
        elif re.fullmatch(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?", digits):
            digits = digits.replace(",", "")
        else:
            return None
        amount = _decimal_value(digits)
    else:
        return None
    if amount is None or not 0 <= amount <= _MAX_PRICE:
        return None
    exponent = amount.as_tuple().exponent
    if not isinstance(exponent, int) or exponent < (0 if currency == "JPY" else -2):
        return None
    try:
        return Money.from_decimal(amount, currency)
    except (DecimalException, ValueError, OverflowError):
        return None


def parse_amazon_rating(raw: object) -> Decimal | None:
    match = re.fullmatch(
        r"(?:5つ星のうち\s*)?(\d+(?:[.,]\d+)?)(?:\s+(?:out of 5 stars|von 5 Sternen))?",
        _numeric_text(raw),
        re.I,
    )
    if not match:
        return None
    value = _decimal_value(match[1].replace(",", "."))
    return value if value is not None and value <= 5 else None


def parse_amazon_review_count(raw: object) -> int | None:
    text = _numeric_text(raw)
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1].strip()
    match = re.fullmatch(
        r"(\d+|\d{1,3}(?:,\d{3})+|\d{1,3}(?:\.\d{3})+)\+?(?:\s+(?:ratings?|reviews?))?", text, re.I
    )
    if not match or len(match[1]) > 40:
        return None
    try:
        return int(re.sub("[,.]", "", match[1]))
    except (DecimalException, ValueError, OverflowError):
        return None


def parse_amazon_crawler_record(
    record: Mapping[str, object], marketplace: Marketplace
) -> MarketListingSample | None:
    def read(key: str, alias: str = "") -> str:
        value = record.get(key, record.get(alias))
        return value.strip() if isinstance(value, str) else ""

    asin, title = read("asin", "ASIN"), read("title", "商品标题")
    if not asin or not title:
        return None
    return MarketListingSample(
        asin,
        title,
        parse_amazon_price(
            record.get("price", record.get("价格")), marketplace_currency(marketplace)
        ),
        parse_amazon_rating(record.get("rating", record.get("评分"))),
        parse_amazon_review_count(record.get("review_count", record.get("评论数"))),
        brand=read("brand") or None,
        is_new_product=record.get("is_new_product") is True,
        bsr=parse_amazon_review_count(record.get("bsr")) or None,
        bullet_count=parse_amazon_review_count(record.get("bullet_count")) or 0,
        image_count=parse_amazon_review_count(record.get("image_count")) or 0,
        has_video=record.get("has_video") is True,
        has_a_plus=record.get("has_a_plus") is True,
        image_url=read("image_url", "商品图片"),
        product_url=read("product_url", "商品链接"),
    )


def normalize_utc(stamp: datetime) -> datetime:
    if stamp.utcoffset() is None:
        raise ValueError("timezone-aware timestamp required")
    return stamp.astimezone(UTC)


def ordered_trend_points(points: Sequence[TrendPoint]) -> tuple[TrendPoint, ...]:
    """日、月序列按日历排序。纯自定义标签沿用数据源给出的顺序。"""
    calendar: dict[date, TrendPoint] = {}
    granularity: str | None = None
    for point in points:
        label = point.label.strip()
        if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", label):
            kind = "daily"
            key = date.fromisoformat(label)
        elif re.fullmatch(r"[0-9]{4}-[0-9]{1,2}", label):
            kind = "monthly"
            key = date(int(label[:4]), int(label[5:]), 1)
            label = key.isoformat()[:7]
        else:
            kind = "custom"
            key = None
        if granularity is not None and kind != granularity:
            raise ValueError("Cannot mix daily, monthly and custom trend labels")
        granularity = kind
        if key is None:
            continue
        if key in calendar and calendar[key].value != point.value:
            raise ValueError(f"Conflicting values for trend date {label}")
        calendar[key] = TrendPoint(label, point.value)
    if granularity == "custom":
        return tuple(points)
    return tuple(calendar[k] for k in sorted(calendar))


def parse_google_trends_payload(
    payload: Mapping[str, object] | None, *, fallback_updated_at: datetime | None = None
) -> tuple[tuple[TrendPoint, ...], str, datetime]:
    payload = payload or {}
    source = payload.get("source")
    stamp = payload.get("data_timestamp")
    updated = normalize_utc(fallback_updated_at or datetime.now(UTC))
    if isinstance(stamp, str):
        if not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})", stamp
        ):
            raise ValueError("ISO timestamp with UTC offset required")
        updated = normalize_utc(datetime.fromisoformat(stamp.replace("Z", "+00:00")))
    elif isinstance(stamp, datetime):
        updated = normalize_utc(stamp)
    elif stamp is not None:
        raise ValueError("invalid timestamp")
    points = []
    rows = payload.get("data")
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            label, value = row.get("date"), row.get("value")
            if (
                not isinstance(label, str)
                or not label.strip()
                or isinstance(value, (bool, float))
                or not isinstance(value, (int, Decimal, str))
            ):
                continue
            if isinstance(value, str) and not re.fullmatch(
                r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?", value.strip()
            ):
                continue
            number = _decimal_value(value)
            if number is not None and number >= 0:
                points.append(TrendPoint(label.strip(), number))
    return (
        ordered_trend_points(points),
        source.strip() if isinstance(source, str) and source.strip() else "Google Trends",
        updated,
    )


def is_anti_bot_html(html: str) -> bool:
    if html.lstrip().startswith(("{", "[")):
        return False
    if re.search(
        r"validateCaptcha|opfcaptcha|cf-browser-verification|cdn-cgi/challenge-platform"
        r"|rgv587_flag|baxia-dialog|punish\?x5secdata|<form\b[^>]*captcha",
        html,
        re.I,
    ):
        return True
    visible = re.sub(r"<(script|style)\b[^>]*>.*?</\1\s*>", " ", html, flags=re.I | re.S)
    return bool(
        re.search(
            r"captcha|(?:robot|amazon bot)\s+check"
            r"|sorry,\s*we\s+just\s+need\s+to\s+make\s+sure"
            r"|automated\s+access\s+to\s+amazon\s+data|just\s+a\s+moment"
            r"|attention\s+required"
            r"|\bpunish\b|baxia|rgv587_flag|滑动验证|安全验证|访问验证",
            visible,
            re.I,
        )
    )
