from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import cast

import structlog
from structlog.typing import EventDict, FilteringBoundLogger, WrappedLogger

_MASK = "[REDACTED]"
_SENSITIVE = (
    r"api[-_]?key|secret|token|password|authorization|phone|mobile|email|id[-_]?card|address"
)
_FIELD = re.compile(rf"(?:{_SENSITIVE})$", re.IGNORECASE)
_ASSIGNMENT = re.compile(
    rf"""((?<![\w-])["']?[\w-]*(?:{_SENSITIVE})["']?\s*[:=]\s*)"""
    r"""(?:"[^"]*"|'[^']*'|[^\r\n,;&}]+)""",
    re.IGNORECASE,
)
_PRIVATE_TEXT = re.compile(
    r"\bsk-[\w.-]+|\bBearer\s+[\w.~/+=-]+"
    r"|[\w.%+-]+@[\w.-]+\.[a-z]{2,}"
    r"|(?<!\d)(?:\+?86[ -]?)?1[3-9]\d[ -]?\d{4}[ -]?\d{4}(?!\d)"
    r"|(?<!\d)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\d)",
    re.IGNORECASE,
)


def _clean_text(text: str) -> str:
    return _PRIVATE_TEXT.sub(_MASK, _ASSIGNMENT.sub(r"\1" + _MASK, text))


def _clean_mapping(data: Mapping[str, object]) -> EventDict:
    return {
        _clean_text(str(key)): _MASK if _FIELD.search(str(key)) else _clean(value)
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
