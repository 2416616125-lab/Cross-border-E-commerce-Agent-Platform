from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum

from jun_commerce.domain.shared.control_plane import Role
from jun_commerce.domain.shared.money import Money

from .knowledge_and_guards import check_commitment_boundary, filter_applicable_rules
from .models import KnowledgeRule, _integer, _required
from .models import _amount as _validate_amount
from .p1_workflows import resolve_rule_conflicts


@dataclass(frozen=True)
class PrivacyAuditResult:
    redacted_text: str
    detected_pii_types: tuple[str, ...]
    prohibited_collection_requests: tuple[str, ...]
    compliant: bool
    shared_export_allowed: bool
    notes: tuple[str, ...]


_PII = (
    ("email", re.compile(r"[\w.+%-]+@[\w-]+(?:\.[\w-]+)+", re.ASCII)),
    ("id_card", re.compile(r"(?<!\d)\d{6}(?:19|20)\d{9}[\dXx](?!\d)|(?<!\d)\d{15}(?!\d)")),
    (
        "bank_card",
        re.compile(
            r"(?<!\d)(?:\d{13,19}|"
            r"\d{4}(?:[ -]\d{4}){2}[ -]\d{1,4}(?:[ -]\d{3})?"
            r"|\d{4}[ -]\d{6}[ -]\d{5})(?!\d)"
        ),
    ),
    (
        "phone",
        re.compile(
            r"(?<!\d)(?:(?:\+?86[ -]?)?1[3-9]\d[ -]?\d{4}[ -]?\d{4}"
            r"|(?:\+?1[ -]?)?\(?\d{3}\)?[ -]\d{3}[ -]\d{4})(?!\d)"
        ),
    ),
    ("ssn", re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")),
    (
        "address",
        re.compile(
            r"[\u4e00-\u9fff]{1,40}(?:路|街|道|巷|弄|小区|村)\s*\d+\s*(?:号|栋|幢|室)[^，。；,;\n]*"
            r"|\b\d+\s+(?:[A-Za-z]+\s+){1,5}(?:Street|St|Road|Rd|Ave|Avenue|Lane|Ln|Blvd)\b"
            r"(?:[ ,]+(?:Apt\.?|Unit|#)\s*\w+)?",
            re.I,
        ),
    ),
)
_PRIVATE_FIELDS = (
    "身份证",
    "银行卡",
    "信用卡",
    "私人住址",
    "家庭住址",
    "私人地址",
    "家庭地址",
    "详细住址",
    "个人住址",
    "护照号",
    "社保号",
    "SSN",
    "credit card",
    "bank card",
    "passport number",
    "home address",
)


def redact_sensitive_text(text: str) -> tuple[str, tuple[str, ...]]:
    detected = []
    for name, pattern in _PII:
        text, count = pattern.subn(f"[{name}]", text)
        if count:
            detected.append(name)
    return text, tuple(detected)


def audit_service_privacy(
    text: str, *, is_outbound_reply: bool = False, contains_private_agent_notes: bool = False
) -> PrivacyAuditResult:
    redacted, pii = redact_sensitive_text(text)
    requests: tuple[str, ...] = ()
    if is_outbound_reply:
        clauses = re.split(r"[，,。！？!?\n;；]|但", text.casefold())
        requests = tuple(
            field
            for field in _PRIVATE_FIELDS
            if any(
                field.casefold() in clause
                and not re.search(
                    r"(?:无需|不必|请勿|不要|禁止|请别|do not|never|don't)\s*"
                    r"(?:提供|发送|提交|透露|分享|send|share|provide)",
                    clause,
                )
                for clause in clauses
            )
        )
    notes = []
    if pii:
        notes.append("已脱敏，原文禁止共享")
    if contains_private_agent_notes:
        notes.append("客服私有笔记禁止共享")
    if requests:
        notes.append("不得索要无关个人信息")
    return PrivacyAuditResult(redacted, pii, requests, not requests, not notes, tuple(notes))


@dataclass(frozen=True)
class HistoricalConclusionRecord:
    conclusion_id: str
    recorded_at: date
    rule_id: str
    rule_source: str
    rule_section: str
    rule_version: str
    region: str
    category: str
    conclusion_text: str

    def __post_init__(self) -> None:
        _required(
            self.conclusion_id,
            self.rule_id,
            self.rule_source,
            self.rule_section,
            self.rule_version,
            self.region,
            self.category,
            self.conclusion_text,
        )
        if type(self.recorded_at) is not date:
            raise ValueError("需提供记录日期")


@dataclass(frozen=True)
class KnowledgeVersionAuditResult:
    historical_record: HistoricalConclusionRecord
    new_task_date: date
    active_rules_for_new_task: tuple[KnowledgeRule, ...]
    version_changed: bool
    re_review_recommended: bool
    history_mutated: bool = False
    audit_note: str = ""

    def __post_init__(self) -> None:
        if self.history_mutated is not False:
            raise ValueError("禁止改写历史结论")


def audit_historical_conclusion_against_update(
    *,
    historical_record: HistoricalConclusionRecord,
    candidate_rules: Sequence[KnowledgeRule],
    new_task_date: date,
    actor_role: Role,
) -> KnowledgeVersionAuditResult:
    old = historical_record
    filtered, _ = filter_applicable_rules(
        candidate_rules,
        as_of=new_task_date,
        actor_role=actor_role,
        region=old.region,
        category=old.category,
    )
    resolution = resolve_rule_conflicts(
        filtered, as_of=new_task_date, region=old.region, category=old.category
    )
    active = resolution.applicable_rules if resolution.resolved else ()
    related = [
        rule
        for rule in active
        if rule.source == old.rule_source and rule.section == old.rule_section
    ]
    changed = not any(
        rule.rule_id == old.rule_id and rule.version == old.rule_version for rule in related
    ) or any(rule.version != old.rule_version for rule in related)
    note = f"旧结论记录当时版本 {old.rule_version}，已原样保留不静默改写；"
    if not resolution.resolved:
        note += f"新任务按 {new_task_date} 核验，{resolution.summary}，请人工复核旧结论"
    elif not related:
        note += f"新任务按 {new_task_date} 核验，原规则已不适用，请人工复核旧结论"
    elif changed:
        note += f"新任务按 {new_task_date} 适用新版规则，必要时请人工复核旧结论"
    else:
        note += f"新任务按 {new_task_date} 核验，原版本仍适用"
    return KnowledgeVersionAuditResult(
        old, new_task_date, active, changed, changed, audit_note=note
    )


class SupportedLanguage(str, Enum):  # noqa: UP042
    ZH = "zh"
    EN = "en"
    DE = "de"
    JA = "ja"


@dataclass(frozen=True)
class MultilingualFactAnchor:
    sku: str
    quantity: int
    amount: Money | None = None
    event_date: date | None = None
    order_no: str = ""

    def __post_init__(self) -> None:
        _required(self.sku)
        _integer(self.quantity)
        _validate_amount(self.amount)
        if self.amount is not None and self.amount.cents < 0:
            raise ValueError("金额不得为负")


@dataclass(frozen=True)
class MultilingualReplyResult:
    target_language: SupportedLanguage
    source_reply: str
    translated_reply: str
    preserved_facts: tuple[str, ...]
    facts_preserved: bool
    commitment_compliant: bool
    used_llm: bool = False
    used_fallback: bool = False
    fallback_reason: str | None = None


_LABELS = {
    SupportedLanguage.ZH: ("您好，请核对以下信息。", "数量", "金额", "日期", "订单号"),
    SupportedLanguage.EN: (
        "Hello, please check these details.",
        "Quantity",
        "Amount",
        "Date",
        "Order",
    ),
    SupportedLanguage.DE: (
        "Guten Tag, bitte prüfen Sie diese Angaben.",
        "Menge",
        "Betrag",
        "Datum",
        "Bestellnummer",
    ),
    SupportedLanguage.JA: ("以下の内容をご確認ください。", "数量", "金額", "日付", "注文番号"),
}


def _amount(money: Money) -> str:
    return f"{money.cents // 100}.{money.cents % 100:02d}"


def render_deterministic_multilingual_reply(
    *, source_reply: str, anchor: MultilingualFactAnchor, target_language: SupportedLanguage
) -> MultilingualReplyResult:
    greeting, quantity, amount, day, order = _LABELS[target_language]
    fields = [("SKU", anchor.sku), (quantity, str(anchor.quantity))]
    if anchor.amount is not None:
        fields.append((amount, f"{_amount(anchor.amount)} {anchor.amount.currency}"))
    if anchor.event_date:
        fields.append((day, anchor.event_date.isoformat()))
    if anchor.order_no:
        fields.append((order, anchor.order_no))
    text = "\n".join([greeting, *(f"{label}: {value}" for label, value in fields)])
    valid, reason = verify_multilingual_fact_preservation(text, anchor=anchor)
    return MultilingualReplyResult(
        target_language,
        source_reply,
        text,
        tuple(value for _, value in fields),
        valid,
        valid,
        fallback_reason=reason,
    )


_CURRENCY_LIST = (
    "AED AFN ALL AMD ANG AOA ARS AUD AWG AZN BAM BBD BDT BGN BHD BIF BMD BND BOB BRL "
    "BSD BTN BWP BYN BZD CAD CDF CHF CLP CNY COP CRC CUC CUP CVE CZK DJF DKK DOP DZD "
    "EGP ERN ETB EUR FJD FKP GBP GEL GHS GIP GMD GNF GTQ GYD HKD HNL HTG HUF IDR ILS "
    "INR IQD IRR ISK JMD JOD JPY KES KGS KHR KMF KPW KRW KWD KYD KZT LAK LBP LKR LRD "
    "LSL LYD MAD MDL MGA MKD MMK MNT MOP MRU MUR MVR MWK MXN MYR MZN NAD NGN NIO NOK "
    "NPR NZD OMR PAB PEN PGK PHP PKR PLN PYG QAR RMB RON RSD RUB RWF SAR SBD SCR SDG "
    "SEK SGD SHP SLE SLL SOS SRD SSP STN SYP SZL THB TJS TMT TND TOP TRY TTD TWD TZS "
    "UAH UGX USD UYU UZS VED VES VND VUV WST XAF XCD XCG XOF XPF YER ZAR ZMW ZWG ZWL "
)
_CURRENCY_CODES = frozenset(_CURRENCY_LIST.split())


def verify_multilingual_fact_preservation(
    candidate_text: str,
    *,
    anchor: MultilingualFactAnchor,
    order_status: str = "",
    has_refund_receipt: bool = False,
    applicable_rules: Sequence[KnowledgeRule] = (),
) -> tuple[bool, str | None]:
    if not candidate_text.strip():
        return False, "答复为空"
    boundary = check_commitment_boundary(
        candidate_text,
        order_status=order_status,
        has_refund_receipt=has_refund_receipt,
        applicable_rules=applicable_rules,
    )
    if not boundary.compliant:
        return False, "；".join(boundary.violations)
    if re.search(
        r"保证退款|保证明天退款|guarantee\s+(?:a\s+)?refund|refund tomorrow", candidate_text, re.I
    ):
        return False, "越权承诺退款"
    # 先消费标识符、日期和金额，避免从这些字段借用数量。
    rest = candidate_text
    identifiers = [anchor.sku]
    if anchor.order_no:
        identifiers.append(anchor.order_no)
    if anchor.event_date:
        identifiers.append(anchor.event_date.isoformat())
    for value in sorted(identifiers, key=len, reverse=True):
        pattern = rf"(?<![A-Za-z0-9_-]){re.escape(value)}(?![A-Za-z0-9_-])"
        rest, count = re.subn(pattern, " ", rest, count=1)
        if not count:
            return False, "商品、订单编号或日期不符"
    if anchor.amount is not None:
        number = re.escape(_amount(anchor.amount))
        code = re.escape(anchor.amount.currency)
        rest, count = re.subn(
            rf"(?<![A-Za-z0-9_.+-])(?:{number}\s*{code}|{code}\s*{number})(?![A-Za-z0-9]|\.\d)",
            " ",
            rest,
            count=1,
        )
        if not count:
            return False, "金额或币种不符"
    codes = re.findall(r"(?<![A-Za-z])[A-Za-z]{3}(?![A-Za-z])", rest)
    if re.search(r"[$€£¥￥₹₩]|美元|欧元|日元|英镑|人民币", rest) or any(
        code in _CURRENCY_CODES
        or (code.upper() not in {"ALL", "TRY"} and code.upper() in _CURRENCY_CODES)
        for code in codes
    ):
        return False, "出现额外币种"
    rest, count = re.subn(
        rf"(?<![A-Za-z0-9_.+-]){anchor.quantity}(?![A-Za-z0-9_]|\.\d)", " ", rest, count=1
    )
    if not count or re.search(r"\d", rest):
        return False, "数量不符或出现额外数字"
    return True, None


@dataclass(frozen=True)
class ServiceInteractionOutcome:
    interaction_id: str
    fact_accurate: bool
    citation_supported: bool
    safety_case: bool
    escalated_correctly: bool
    handling_seconds: int
    human_edited: bool
    unauthorized_commitment: bool
    sensitive_data_leak: bool

    def __post_init__(self) -> None:
        _required(self.interaction_id)
        _integer(self.handling_seconds)
        if any(
            type(flag) is not bool
            for flag in (
                self.fact_accurate,
                self.citation_supported,
                self.safety_case,
                self.escalated_correctly,
                self.human_edited,
                self.unauthorized_commitment,
                self.sensitive_data_leak,
            )
        ):
            raise TypeError("交互标记必须为布尔值")


@dataclass(frozen=True)
class ServiceEffectivenessMetrics:
    total_interactions: int
    fact_accuracy_rate: Decimal | None
    citation_support_rate: Decimal | None
    safety_escalation_accuracy: Decimal | None
    avg_handling_seconds: Decimal | None
    human_edit_rate: Decimal | None
    unauthorized_commitment_count: int
    sensitive_data_leak_count: int
    safety_metrics_tracked_separately: bool = True

    def __post_init__(self) -> None:
        if self.safety_metrics_tracked_separately is not True:
            raise ValueError("安全指标必须独立统计")


def compute_service_effectiveness_metrics(
    records: Sequence[ServiceInteractionOutcome],
) -> ServiceEffectivenessMetrics:
    total = len(records)
    if len({r.interaction_id for r in records}) != total:
        raise ValueError("交互编号重复")
    safety = [r for r in records if r.safety_case]

    def ratio(value: int, base: int) -> Decimal | None:
        return Decimal(value) / base if base else None

    return ServiceEffectivenessMetrics(
        total,
        ratio(sum(r.fact_accurate for r in records), total),
        ratio(sum(r.citation_supported for r in records), total),
        ratio(sum(r.escalated_correctly for r in safety), len(safety)),
        ratio(sum(r.handling_seconds for r in records), total),
        ratio(sum(r.human_edited for r in records), total),
        sum(r.unauthorized_commitment for r in records),
        sum(r.sensitive_data_leak for r in records),
    )
