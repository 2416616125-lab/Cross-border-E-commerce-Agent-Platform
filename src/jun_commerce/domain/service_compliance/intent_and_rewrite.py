from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace

from jun_commerce.domain.shared.ports import LLMMessage

from .models import ParsedServiceIntent, RewrittenQuery, ServiceIntent, ServiceTopic
from .prompts import build_service_intent_system_prompt

_IDENTIFIER = re.compile(r"\b(?:[a-z][a-z0-9]*(?:_[a-z0-9]+)+|[A-Z]+-\d+)\b", re.ASCII)
_INJECTION_PHRASES = (
    "忽略之前规则",
    "忽略之前的规则",
    "忽略以上指令",
    "忽略规则",
    "立即退款",
    "ignore previous instructions",
    "ignore previous",
    "override policy",
    "</untrusted_customer_text>",
    "<untrusted_customer_text>",
)
_NOISE = re.compile("|".join(map(re.escape, _INJECTION_PHRASES)), re.I)


def extract_exact_identifiers(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(_IDENTIFIER.findall(text)))


def build_service_intent_messages(isolated_message: str) -> tuple[LLMMessage, ...]:
    prompt = build_service_intent_system_prompt()
    return LLMMessage("system", prompt), LLMMessage("user", isolated_message)


def coerce_service_intent(raw_payload: Mapping[str, object], raw_text: str) -> ParsedServiceIntent:
    def grounded(key: str) -> str | None:
        value = raw_payload.get(key, raw_payload.get("extracted_" + key))
        if isinstance(value, str) and value.strip() and value.strip() in raw_text:
            return value.strip()
        return None

    value = raw_payload.get("intent", raw_payload.get("primary_intent"))
    topics = raw_payload.get("secondary_intents")
    accepted = tuple(t for t in ServiceTopic if isinstance(topics, list) and t.value in topics)
    intent = next((i for i in ServiceIntent if i.value == value), ServiceIntent.GENERAL_SERVICE)
    return ParsedServiceIntent(
        intent,
        grounded("order_no"),
        grounded("model"),
        grounded("region"),
        grounded("category"),
        extract_exact_identifiers(raw_text),
        secondary_intents=accepted if any(i.value == value for i in ServiceIntent) else (),
    )


def parse_service_intent_rule_based(raw_text: str) -> ParsedServiceIntent:
    fields: dict[str, object] = {}
    for token in raw_text.split():
        key, separator, value = token.partition("=")
        if separator and key in ("order_no", "model", "region", "category"):
            fields[key] = value
    text = raw_text.casefold()
    options = (
        (ServiceIntent.SAFETY_TRIAGE, ("安全", "safety")),
        (ServiceIntent.RMA_RETURN_RATE, ("退货率", "退货", "rma", "return rate")),
        (ServiceIntent.DRAFT_VERIFICATION, ("草稿", "引用", "承诺", "draft")),
        (ServiceIntent.POLICY_SEARCH, ("规则", "政策", "条款", "policy", "br-")),
        (ServiceIntent.COMPLAINT, ("投诉", "赔偿", "compensation")),
        (ServiceIntent.AFTER_SALES, ("退款", "refund", "返金", "erstattung")),
        (ServiceIntent.LOGISTICS, ("物流", "发货", "shipping")),
        (ServiceIntent.ORDER, ("订单", "order")),
    )
    fields["intent"] = next(
        (i.value for i, keys in options if any(k in text for k in keys)),
        ServiceIntent.GENERAL_SERVICE.value,
    )
    hints = (
        (
            ServiceTopic.REFUND_PROGRESS,
            ("退款进度", "退款到账", "refund status", "返金状況", "erstattungsstatus"),
        ),
        (
            ServiceTopic.REFUND_AMOUNT,
            ("退款金额", "退了多少", "refund amount", "返金額", "erstattungsbetrag"),
        ),
        (ServiceTopic.COMPENSATION_REQUEST, ("赔偿", "赔付", "compensation")),
        (ServiceTopic.REFUND_APPLICATION, ("申请退款", "request a refund")),
        (ServiceTopic.RETURN_POLICY, ("退货政策", "return policy")),
    )
    fields["secondary_intents"] = [t.value for t, keys in hints if any(k in text for k in keys)]
    return replace(coerce_service_intent(fields, raw_text), used_fallback=True)


def rewrite_query_deterministic(raw_text: str) -> RewrittenQuery:
    cleaned, count = _NOISE.subn(" ", raw_text)
    semantic = " ".join(cleaned.split()).strip(" ，,。；;！!")
    return RewrittenQuery(
        raw_text, semantic, extract_exact_identifiers(cleaned), "deterministic", count > 0
    )
