from __future__ import annotations

import re
from collections.abc import Mapping

from jun_commerce.domain.shared.ports import LLMMessage

from .models import RESEARCH_PARAM_KEYS, Marketplace, ParsedIntent, ResearchIntent
from .prompts import build_research_intent_system_prompt


def detect_language(text: str) -> str:
    for pattern, lang in ((r"[\u3040-\u30ff]", "ja"), (r"[㐀-鿿]", "zh"), (r"[a-zA-Z]", "en")):
        if re.search(pattern, text):
            return lang
    return "zh"


def query_message(text: str) -> LLMMessage:
    safe = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return LLMMessage("user", f"<user_query>{safe}</user_query>")


def build_intent_messages(user_input: str) -> tuple[LLMMessage, ...]:
    prompt = build_research_intent_system_prompt()
    return LLMMessage("system", prompt), query_message(user_input)


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


_PERIOD = re.compile(
    r"(?<![0-9])([0-9]+)\s*(days?|weeks?|months?|years?|[dwmy天周月年]|个月)(?![a-z])", re.I
)
_UNITS = {"天": "d", "周": "w", "个": "m", "月": "m", "年": "y"}
_SITES = {
    Marketplace.US: ("美国", r"united states|america|amazon\.com|us"),
    Marketplace.UK: ("英国", r"united kingdom|britain|amazon\.co\.uk|uk"),
    Marketplace.DE: ("德国", r"germany|amazon\.de|de"),
    Marketplace.JP: ("日本", r"japan|amazon\.co\.jp|jp"),
    Marketplace.CA: ("加拿大", r"canada|amazon\.ca|ca"),
}
_RULES = {
    ResearchIntent.FULL_PIPELINE: (
        r"完整调研|选品调研|产品调研|调研|选品|full[ _]pipeline|full research"
    ),
    ResearchIntent.MARKET_OVERVIEW: r"市场概览|市场分析|market[ _]overview",
    ResearchIntent.TREND: r"趋势分析|趋势|走势|trends?",
    ResearchIntent.COMPETITOR: r"竞品分析|竞品|竞争对手|competitors?",
    ResearchIntent.PROFIT: r"利润测算|利润|盈利|profit",
    ResearchIntent.KEYWORD: r"关键词分析|关键词|keywords?",
    ResearchIntent.REVIEW: r"评论分析|评论|评价|reviews?",
    ResearchIntent.SUPPLIER: r"供应商|寻源|suppliers?",
    ResearchIntent.CATEGORY: r"类目分析|类目|category",
    ResearchIntent.SCORE: r"综合评分|评分|打分|score",
    ResearchIntent.QNA: r"问答|qna",
}
_FIELD = re.compile(r'(?<!\S)(\w+)=(?:"([^"]*)"|(\S*))(?=\s|$)')


def normalize_timeframe(raw: str) -> str | None:
    match = _PERIOD.fullmatch(raw.strip())
    if not match or not (count := match[1].lstrip("0")):
        return None
    unit = match[2][0].lower()
    return count + _UNITS.get(unit, unit)


def is_invalid_zero_timeframe(raw: str) -> bool:
    match = _PERIOD.fullmatch(raw.strip())
    return match is not None and not match[1].strip("0")


def _site_pattern(site: Marketplace) -> str:
    country, aliases = _SITES[site]
    return rf"(?:{country}|(?<![a-z0-9])(?:{aliases})(?![a-z0-9]))"


def _canon(key: str, val: str) -> str:
    if key == "timeframe":
        return normalize_timeframe(val) or val.casefold()
    if key == "asins":
        return ",".join(p.strip() for p in val.split(",") if p.strip())
    return val.upper() if key in {"currency", "marketplace"} else val


def _fields(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw, quoted, bare in _FIELD.findall(text):
        k, v = "category" if raw == "类目" else raw.lower(), (quoted or bare).strip()
        if k in out and (not out[k] or _canon(k, out[k]) != _canon(k, v)):
            v = ""
        out[k] = v
    return out


def _grounded(key: str, value: str, text: str) -> bool:
    if key == "timeframe" and (period := normalize_timeframe(value)):
        return any(normalize_timeframe(m[0]) == period for m in _PERIOD.finditer(text))
    if key == "asins":
        identifiers = _canon(key, value).split(",")
        return all(
            asin and re.search(rf"(?<![a-z0-9]){re.escape(asin)}(?![a-z0-9])", text, re.I)
            for asin in identifiers
        )
    if re.fullmatch(r"-?(?:\d+(?:\.\d+)?|\.\d+)", value):
        # Do not accept a substring of a different amount, such as 8 from 18.50.
        return bool(re.search(rf"(?<![\d.\-]){re.escape(value)}(?!\d|\.\d)", text))
    return value.casefold() in text.casefold()


def coerce_parsed_intent(raw_payload: Mapping[str, object], user_input: str) -> ParsedIntent:
    try:
        intent = ResearchIntent(_text(raw_payload.get("intent")))
    except ValueError:
        return parse_intent_rule_based(user_input)
    keyword = _text(raw_payload.get("keyword")) or user_input.strip()
    code = _text(raw_payload.get("marketplace")).upper()
    site = next((m for m in Marketplace if m.value == code), Marketplace.US)
    if site != Marketplace.US and not re.search(_site_pattern(site), user_input, re.I):
        site = Marketplace.US
    params = {}
    raw = raw_payload.get("additional_params")
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            key, value = _text(k).lower(), _text(v)
            if key in RESEARCH_PARAM_KEYS and value and _grounded(key, value, user_input):
                params[key] = value
    for k, v in _fields(user_input).items():
        if k in RESEARCH_PARAM_KEYS and (
            not _canon(k, v) or _canon(k, params.get(k, "")) != _canon(k, v)
        ):
            params[k] = ""
    return ParsedIntent(intent, keyword, site, params, used_llm=True)


def parse_intent_rule_based(user_input: str) -> ParsedIntent:
    fields = _fields(user_input)
    text = _FIELD.sub(" ", user_input)
    params = {k: _canon(k, v) for k, v in fields.items() if k in RESEARCH_PARAM_KEYS}
    site = next((m for m in Marketplace if m == fields.get("marketplace", "").upper()), None)
    if site is None:
        for candidate in Marketplace:
            if match := re.search(_site_pattern(candidate) + "站?", text, re.I):
                site = candidate
                text = text[: match.start()] + " " + text[match.end() :]
                break
    # A request to assess a named product is different from asking what a metric means.
    text = " ".join(text.split())
    opportunity = re.fullmatch(
        r"(?:请)?(?:帮我)?(?:分析|评估|看看)(?:一下)?\s*(.+?)\s*的市场机会[。！？?]?", text
    )
    if opportunity and (product := opportunity[1].strip()):
        return ParsedIntent(ResearchIntent.FULL_PIPELINE, product, site or Marketplace.US, params)
    if (
        re.fullmatch(
            r"(?:请问)?(?:(?:什么是|如何理解).+|.+(?:是什么|是什么意思|怎么算|如何计算))[。！？?]?",
            text,
        )
        and not fields
    ):
        return ParsedIntent(ResearchIntent.QNA, text, site or Marketplace.US, params)
    intent = next((i for i, p in _RULES.items() if re.search(p, text, re.I)), ResearchIntent.QNA)
    text = re.sub(_RULES[intent], " ", text, count=1, flags=re.I)
    keyword = " ".join(text.split()).strip(" ,，.。!?！？、:：;；")
    return ParsedIntent(intent, keyword or user_input.strip(), site or Marketplace.US, params)
