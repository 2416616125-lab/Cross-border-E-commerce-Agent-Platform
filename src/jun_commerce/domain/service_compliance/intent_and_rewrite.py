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
    # ASCII boundaries allow adjacent Chinese text without matching "rma" in "information".
    options = (
        (ServiceIntent.SAFETY_TRIAGE, r"安全|safety"),
        (ServiceIntent.RMA_RETURN_RATE, r"退货率|\brma(?![a-z])|\breturn\s+rates?\b"),
        (ServiceIntent.DRAFT_VERIFICATION, r"草稿|引用|承诺|\bdrafts?\b"),
        (ServiceIntent.POLICY_SEARCH, r"规则|政策|条款|\bpolic(?:y|ies)\b|\bbr-"),
        (ServiceIntent.RMA_RETURN_RATE, r"退货"),
        (ServiceIntent.COMPLAINT, r"投诉|赔偿|\bcompensation\b"),
        (ServiceIntent.AFTER_SALES, r"退款|返金|erstattung|\brefund(?:s|ed|ing)?\b"),
        (ServiceIntent.LOGISTICS, r"物流|发货|\bshipping\b"),
        (ServiceIntent.ORDER, r"订单|\border(?:s|_no)?\b"),
    )
    fields["intent"] = next(
        (i.value for i, pattern in options if re.search(pattern, text, re.ASCII)),
        ServiceIntent.GENERAL_SERVICE.value,
    )
    hints = (
        (
            ServiceTopic.REFUND_PROGRESS,
            r"退款进度|退款到账|退款到哪|退款什么时候|什么时候.*退款|\brefund\s+status\b"
            r"|\b(?:when|where|not received|haven['’]t received|waiting for)\b.{0,50}\brefund\b"
            r"|\brefund\b.{0,40}\b(?:pending|progress|arrive|issued|received|processed|when)\b"
            r"|退款.{0,12}(?:没到|未到|还没|处理中|处理到|还要多久)"
            r"|返金(?:状況|はいつ|の進捗|されていない)|いつ.{0,16}返金|erstattungsstatus"
            r"|(?:wann|wo|status).{0,48}erstattung|erstattung.{0,24}(?:erhalten|status)"
            r"|(?:cuándo|dónde|estado|quando|onde|status).{0,48}reembolso"
            r"|(?:quand|où|statut).{0,48}remboursement|(?:quando|stato).{0,48}rimborso"
            r"|환불.{0,20}(?:언제|상태|진행)|언제.{0,20}환불",
        ),
        (
            ServiceTopic.REFUND_AMOUNT,
            r"退款金额|退了多少|\brefund\s+amount\b|how much.{0,40}refund|返金額"
            r"|erstattungsbetrag|wie viel.{0,40}erstatt|montant.{0,20}remboursement"
            r"|(?:importe|valor).{0,20}reembolso|importo.{0,20}rimborso|환불 금액",
        ),
        (
            ServiceTopic.COMPENSATION_REQUEST,
            r"赔偿|赔付|\bcompensation\b|entschädigung|賠償|補償"
            r"|compensación|indemnisation|risarcimento|compensação|보상",
        ),
        (ServiceTopic.REFUND_APPLICATION, r"申请退款|\brequest\s+a\s+refund\b"),
        (ServiceTopic.RETURN_POLICY, r"退货政策|\breturn\s+polic(?:y|ies)\b"),
    )
    fields["secondary_intents"] = [
        t.value for t, pattern in hints if re.search(pattern, text, re.ASCII)
    ]
    return replace(coerce_service_intent(fields, raw_text), used_fallback=True)


def rewrite_query_deterministic(raw_text: str) -> RewrittenQuery:
    cleaned, count = _NOISE.subn(" ", raw_text)
    semantic = " ".join(cleaned.split()).strip(" ，,。；;！!")
    return RewrittenQuery(
        raw_text, semantic, extract_exact_identifiers(cleaned), "deterministic", count > 0
    )
