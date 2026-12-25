from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import cast

import structlog
from structlog.typing import EventDict, FilteringBoundLogger, WrappedLogger

_MASK = "[REDACTED]"
_FIELD = re.compile(
    r"databaseurl|dsn|connectionstring|secret|token|password|passwd|apikey|authorization|auth|credential|buyer|customer"
    r"|phone|mobile|tel|email|mail|address|idcard|ssn|passport"
    r"|(?:recipient|contact|full)\w*name"
    r"|买家姓名|买家|收件人|客户姓名|手机号|手机|电话|联系电话|收货地址|地址|身份证|邮箱|密码|密钥|令牌|凭据"
)
_ASSIGNMENT = re.compile(
    r"""(?<![\w.-])["']?(?P<key>[A-Za-z0-9_.\-\u4e00-\u9fff]+"""
    r"""(?:[ \t]+(?:key|card|name))?)["']?[ \t]*[:=：][ \t]*""",
    re.IGNORECASE,
)
_QUOTED = re.compile(r""""(?:\\[^\r\n]|[^"\\\r\n])*"?|'(?:\\[^\r\n]|[^'\\\r\n])*'?""")
_BRACKETS = {"(": ")", "（": "）", "[": "]", "【": "】", "{": "}"}
_VALUE_BOUNDARY = re.compile(
    r"[\r\n;；|()（）\[\]【】{}]|[ \t,，](?=" + _ASSIGNMENT.pattern + ")",
    re.IGNORECASE,
)
_AUTH_SCHEME = re.compile(r"[\w.-]+[ \t]+")
_TOKEN68 = re.compile(r"[a-zA-Z0-9._~+/-]+=+(?=$|[\s,，;；|)}\]】）])")
_AUTH_PARAM = re.compile(r"[\w.-]+[ \t]*=[ \t]*")
_AUTH_SEPARATOR = re.compile(r"[ \t]*,[ \t]*")
# Comma-delimited auth parameters and log fields share the same syntax.
# Keep ambiguous parameters private unless they are known business fields.
_BUSINESS_FIELD = re.compile(r"(?:order_no|order_id|sku|sku_key)[ \t]*=", re.IGNORECASE)
_AUTH_TOKEN = re.compile(r"""[^\s,;；|)}\]】）"']+""")
_INTERNATIONAL_PHONE = re.compile(
    r"(?<![0-9A-Za-z_])\+\d{1,3}(?:[\s\-]?\d{2,4}){2,5}(?![0-9A-Za-z_])"
)
_DATABASE_AUTH = re.compile(r"postgres(?:ql)?://[^:\s]+:[^@\s]+@", re.IGNORECASE)
_PRIVATE_TEXT = re.compile(
    r"\bsk[-_][^\s]+|\bBearer\s+[^\s]+"
    r"|[\w.%+-]+@[\w.-]+\.[a-z]{2,}"
    r"|(?<!\d)\d{17}[\dx](?!\d)"
    r"|(?<![\w+])\d{10,15}(?!\w)"
    r"|(?<!\d)(?:\+?86[ -]?)?1[3-9]\d[ -]?\d{4}[ -]?\d{4}(?!\d)"
    r"|(?<!\d)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\d)",
    re.IGNORECASE,
)


def _is_sensitive_key(key: str) -> bool:
    return bool(_FIELD.search(re.sub(r"[.\-_\s]", "", key.lower())))


def _mask_phone(match: re.Match[str]) -> str:
    phone = match.group()
    return _MASK if 8 <= len(re.sub(r"\D", "", phone)) <= 15 else phone


def _auth_end(text: str, start: int) -> int:
    # A padded token or a list of Digest parameters can look like business fields.
    scheme = _AUTH_SCHEME.match(text, start)
    if not scheme:
        return start
    pos = scheme.end()
    token = _TOKEN68.match(text, pos)
    if token:
        return token.end()
    while param := _AUTH_PARAM.match(text, pos):
        value = _QUOTED.match(text, param.end()) or _AUTH_TOKEN.match(text, param.end())
        if not value:
            break
        separator = _AUTH_SEPARATOR.match(text, value.end())
        if (
            not separator
            or _BUSINESS_FIELD.match(text, separator.end())
            or not _AUTH_PARAM.match(text, separator.end())
        ):
            return value.end()
        pos = separator.end()
    return pos


def _value_end(text: str, match: re.Match[str]) -> int:
    start = match.end()
    quoted = _QUOTED.match(text, start)
    if quoted:
        return quoted.end()
    pos = _auth_end(text, start) if "authorization" in match["key"].lower() else start
    depths: dict[str, int] = dict.fromkeys(_BRACKETS.values(), 0)
    boundary: re.Match[str]
    for boundary in _VALUE_BOUNDARY.finditer(text, pos):
        char: str = boundary.group()
        if char in _BRACKETS:
            depths[_BRACKETS[char]] += 1
            continue
        if depths.get(char, 0) > 0:
            depths[char] -= 1
            continue
        if any(depths.values()):
            if char in ";；|":
                continue
            if char in " \t,，" and not _BUSINESS_FIELD.match(text, boundary.end()):
                continue
        end: int = boundary.start()
        if char in " \t,，":
            while end > start and text[end - 1] in " \t,，":
                end -= 1
        return end
    return len(text)


def _mask_assignments(text: str) -> str:
    # Only consume a value for sensitive keys so "ValueError: token=..." is scanned too.
    parts: list[str] = []
    start = 0
    for match in _ASSIGNMENT.finditer(text):
        if match.start() < start or not _is_sensitive_key(match["key"]):
            continue
        end = _value_end(text, match)
        if end > match.end():
            parts.extend((text[start : match.end()], _MASK))
            start = end
    parts.append(text[start:])
    return "".join(parts)


def _clean_text(text: str) -> str:
    text = _DATABASE_AUTH.sub(_MASK, text)
    text = _INTERNATIONAL_PHONE.sub(_mask_phone, _mask_assignments(text))
    return _PRIVATE_TEXT.sub(_MASK, text)


def _clean_mapping(data: Mapping[str, object]) -> EventDict:
    return {
        _clean_text(str(key)): _MASK if _is_sensitive_key(str(key)) else _clean(value)
        for key, value in data.items()
    }


def _clean(value: object) -> object:
    if isinstance(value, Mapping):
        return _clean_mapping(value)
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return _clean_text(str(value))


def redact_sensitive_data(
    logger: WrappedLogger, method_name: str, event_dict: EventDict
) -> EventDict:
    return _clean_mapping(event_dict)


def configure_logging(level: str = "INFO") -> None:
    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.format_exc_info,
            redact_sensitive_data,
            structlog.processors.JSONRenderer(ensure_ascii=False),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelNamesMapping()[level]),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=False,
    )


def get_logger(name: str) -> FilteringBoundLogger:
    if not structlog.is_configured():
        configure_logging()
    return cast(FilteringBoundLogger, structlog.get_logger().bind(logger=name))


_PHONE = r"[+＋]?[0-9０-９](?:[\s\u3000.()（）\-－—–]*[0-9０-９]){6,}"
_CONTACT = re.compile(
    r"(?:微信|vx|wechat|qq|whatsapp|telegram)\s*(?:账号|号|id)?\s*(?:是|为)?\s*[:：=]?\s*"
    rf"(?:{_PHONE}[\w.@-]*|@?[\w.+@-]+)"
    r"|[\w.%+-]+@[\w.-]+"
    rf"|{_PHONE}",
    re.IGNORECASE,
)
_ADDRESS = re.compile(
    r"(?:(?:收货|配送|送货)?地址|(?:shipping\s+|delivery\s+)?address)\s*[:：=是]?[^\r\n;；。]+"
    r"|[\u4e00-\u9fff]{2,16}[省市区县镇路街][\w －-]{1,60}[路街巷弄号室栋楼][^\r\n;；。]*"
    r"|\b\d{1,6}\s+(?:[\w.'-]+\s+){1,6}(?:street|st|road|rd|avenue|ave|lane|ln|"
    r"boulevard|blvd|drive|dr|way|court|ct)\b[^\r\n;；。]*",
    re.IGNORECASE,
)


def redact_pii(text: str) -> str:
    """Mask free-form contact details before logging or retaining customer text."""
    return _clean_text(_CONTACT.sub(_MASK, _ADDRESS.sub(_MASK, text)))
