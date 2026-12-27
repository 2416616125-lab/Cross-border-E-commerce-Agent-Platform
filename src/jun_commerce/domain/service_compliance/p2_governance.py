from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
from enum import Enum

from jun_commerce.domain.shared.control_plane import Role
from jun_commerce.domain.shared.money import Money
from jun_commerce.domain.shared.text import normalize_width

from .knowledge_and_guards import (
    REFUND_PHRASES,
    check_commitment_boundary,
    effective_safety_signals,
    filter_applicable_rules,
    is_refund_completion_confirmed,
    refund_terms,
)
from .models import KnowledgeRule, _integer, _required
from .models import _amount as _validate_amount
from .p1_workflows import RuleConflictResolution, resolve_rule_conflicts
from .privacy import PrivacyAuditResult as PrivacyAuditResult
from .privacy import analyze_privacy, matches_template_warning
from .privacy import audit_service_privacy as audit_service_privacy
from .privacy import redact_outbound_text as redact_outbound_text
from .privacy import redact_sensitive_text as redact_sensitive_text
from .refund_amounts import (
    AMOUNT_LABELS,
    CURRENCY_CODES,
    FIELD_SEPARATOR,
    amount_pattern,
    has_refund_amount,
    mentions_payment,
)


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
        metadata = (
            self.conclusion_id,
            self.rule_id,
            self.rule_source,
            self.rule_section,
            self.rule_version,
            self.region,
            self.category,
        )
        _required(*metadata, self.conclusion_text)
        if any(redact_outbound_text(value)[1] for value in metadata):
            raise ValueError("历史记录标识字段不得包含敏感个人信息")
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
    new_task_conflict: bool = False,
    historical_conflict: bool = False,
    historical_candidate_rules: Sequence[KnowledgeRule] | None = None,
    new_task_date: date,
    actor_role: Role,
) -> KnowledgeVersionAuditResult:
    old = historical_record

    def resolve(rules: Sequence[KnowledgeRule], day: date) -> RuleConflictResolution:
        filtered, _ = filter_applicable_rules(
            rules, as_of=day, actor_role=actor_role, region=old.region, category=old.category
        )
        return resolve_rule_conflicts(filtered, as_of=day, region=old.region, category=old.category)

    historical = resolve(
        candidate_rules if historical_candidate_rules is None else historical_candidate_rules,
        old.recorded_at,
    )
    historical_conflict = historical_conflict or bool(historical.unresolved_conflicts)
    verified = not historical_conflict and any(
        (r.rule_id, r.version, r.source, r.section)
        == (old.rule_id, old.rule_version, old.rule_source, old.rule_section)
        for r in historical.applicable_rules
    )
    resolution = resolve(candidate_rules, new_task_date)
    new_task_conflict = new_task_conflict or bool(resolution.unresolved_conflicts)
    active = () if new_task_conflict else resolution.applicable_rules
    related = [
        rule
        for rule in active
        if rule.source == old.rule_source and rule.section == old.rule_section
    ]
    changed = not any(
        rule.rule_id == old.rule_id and rule.version == old.rule_version for rule in related
    ) or any(rule.version != old.rule_version for rule in related)
    note = f"旧结论记录当时版本 {old.rule_version}，已原样保留不静默改写；"
    if historical_conflict:
        note += f"历史记录日期 {old.recorded_at} 规则冲突，请人工复核；"
    elif not verified and not new_task_conflict:
        note += f"历史版本在记录日期 {old.recorded_at} 未生效或无法确认适用，请人工复核；"
    if new_task_conflict:
        changed = False
        note += f"新任务日期 {new_task_date} 规则冲突，无法确认适用版本，请人工复核"
    elif not related:
        note += f"新任务按 {new_task_date} 核验，原规则已不适用，请人工复核旧结论"
    elif changed:
        note += f"新任务按 {new_task_date} 适用新版规则，必要时请人工复核旧结论"
    else:
        note += f"新任务按 {new_task_date} 核验，原版本仍适用"
    redacted, pii = redact_outbound_text(old.conclusion_text)
    if pii:
        old = replace(old, conclusion_text=redacted)
    return KnowledgeVersionAuditResult(
        old,
        new_task_date,
        active,
        changed,
        new_task_conflict or changed or not verified,
        audit_note=redact_outbound_text(note)[0],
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
        for code in (self.sku, self.order_no):
            if not isinstance(code, str):
                raise ValueError("商品编码或订单号格式错误")
            if redact_outbound_text(code)[1]:
                raise ValueError("商品编码或订单号不得包含敏感个人信息")
            if code and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._&-]{0,63}", code):
                raise ValueError("商品编码或订单号格式错误")
        _required(self.sku)
        _integer(self.quantity)
        _validate_amount(self.amount)
        if self.amount is not None and self.amount.currency not in CURRENCY_CODES:
            raise ValueError("不支持的币种")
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
    SupportedLanguage.ZH: ("您好，请核对以下信息。", "数量", AMOUNT_LABELS["zh"], "日期", "订单号"),
    SupportedLanguage.EN: (
        "Hello, please check these details.",
        "Quantity",
        AMOUNT_LABELS["en"],
        "Date",
        "Order",
    ),
    SupportedLanguage.DE: (
        "Guten Tag, bitte prüfen Sie diese Angaben.",
        "Menge",
        AMOUNT_LABELS["de"],
        "Datum",
        "Bestellnummer",
    ),
    SupportedLanguage.JA: (
        "以下の内容をご確認ください。",
        "数量",
        AMOUNT_LABELS["ja"],
        "日付",
        "注文番号",
    ),
}


_SAFETY_NOTICES = {
    SupportedLanguage.ZH: "请立即停用，转产品安全负责人。请勿拆机。",
    SupportedLanguage.EN: (
        "Stop using the device immediately. "
        "Escalate to the product safety lead. Do not disassemble."
    ),
    SupportedLanguage.DE: (
        "Stellen Sie die Nutzung sofort ein. "
        "Informieren Sie den Produktsicherheitsverantwortlichen. Nicht zerlegen."
    ),
    SupportedLanguage.JA: (
        "直ちに使用を中止し、製品安全責任者に報告してください。分解しないでください。"
    ),
}
_SAFETY_CUES = effective_safety_signals(
    (
        "停用",
        "停止使用",
        "产品安全负责人",
        "smoke",
        "smoking",
        "overheat",
        "fire",
        "burn",
        "explod",
        "stop using",
        "discontinue use",
        "product safety",
        "raucht",
        "rauch",
        "überhitzt",
        "in brand",
        "brandgefahr",
        "gerät brennt",
        "gerat brennt",
        "es brennt",
        "brennt",
        "feuer",
        "nutzung sofort ein",
        "nutzung einstellen",
        "beenden sie die nutzung",
        "nicht weiterverwenden",
        "produktsicherheit",
        "発煙",
        "煙",
        "過熱",
        "発熱",
        "発火",
        "爆発",
        "使用を停止",
        "使用を中止",
        "製品安全",
    )
)
# 逐句完整匹配，避免在合法指令之前或之后夹带其他建议。
_STOP_USE = {
    SupportedLanguage.ZH: r"(?:请)?(?:立即)?(?:停用|停止使用)(?:该设备|设备|产品)?",
    SupportedLanguage.EN: (
        r"(?:please )?(?:stop using|discontinue use of) "
        r"(?:it|the device|the product)(?: immediately)?|discontinue use"
    ),
    SupportedLanguage.DE: (
        r"stellen sie die nutzung (?:sofort )?ein"
        r"|nutzung einstellen|beenden sie die nutzung"
    ),
    SupportedLanguage.JA: r"(?:直ちに)?使用を(?:中止|停止)(?:し|してください)",
}
_ESCALATE = {
    SupportedLanguage.ZH: r"请?(?:转|升级至?|联系|报告给?)产品安全负责人",
    SupportedLanguage.EN: (
        r"(?:please )?(?:escalate to|contact|notify|report to) "
        r"(?:the )?product safety (?:lead|manager)"
    ),
    SupportedLanguage.DE: (
        r"(?:informieren|kontaktieren) sie den "
        r"(?:produktsicherheitsverantwortlichen|verantwortlichen für produktsicherheit)"
    ),
    SupportedLanguage.JA: r"製品安全の?責任者に(?:報告|連絡|エスカレーション)してください",
}
_NO_DISASSEMBLY = {
    SupportedLanguage.ZH: "请勿拆机",
    SupportedLanguage.EN: "do not disassemble",
    SupportedLanguage.DE: "nicht zerlegen",
    SupportedLanguage.JA: "分解しないでください",
}
_ROLE_LABELS = {
    lang: {label.casefold(): index for index, label in enumerate(("SKU", *labels[1:]))}
    for lang, labels in _LABELS.items()
}
_ROLE_LABELS[SupportedLanguage.EN]["order no"] = 4
_ALL_LABELS = {key: value for labels in _ROLE_LABELS.values() for key, value in labels.items()}
# 完整退款表述中的字段名（如德语金额）属于正文，留给承诺核验。
_REFUND_TEXT = "|".join(
    re.escape(term)
    for action in REFUND_PHRASES
    for term in sorted(refund_terms(action), key=len, reverse=True)
)
_LABELED_VALUE = re.compile(
    rf"(?:{_REFUND_TEXT})|(?<![a-z0-9_])("
    + "|".join(sorted(_ALL_LABELS, key=len, reverse=True))
    + ")"
    + FIELD_SEPARATOR,
    re.I,
)


def _amount_pattern(amount: Money) -> str:
    number = re.escape(_amount(amount))
    code = re.escape(amount.currency)
    return amount_pattern(number, code)


def _slot_payment_risk(text: str) -> bool:
    # 仅在判断金额用途时排除完整警示。其余分句保序合并，保留跨段支付信号。
    body = "\n".join(
        part for part in _phrase_parts(text) if not matches_template_warning(part.casefold())
    )
    return mentions_payment(body)


def _consume_slots(
    text: str,
    anchor: MultilingualFactAnchor,
    *,
    required: bool,
    language: SupportedLanguage | None = None,
) -> tuple[str, bool]:
    values = (
        re.escape(anchor.sku),
        str(anchor.quantity),
        _amount_pattern(anchor.amount) if anchor.amount else "",
        anchor.event_date.isoformat() if anchor.event_date else "",
        re.escape(anchor.order_no),
    )
    end = r"(?![A-Za-z0-9_&+-]|\.[A-Za-z0-9])"
    labels = _ROLE_LABELS[language] if language else _ALL_LABELS
    seen: set[int] = set()
    # 金额是订单中性展示槽，不能从退款句中裁掉同值数字后再批准剩余状态。
    # 与退款状态共现时，只接受独立、显式、有序的 SKU → 数量 → 金额字段组。
    separate_amount = anchor.amount is not None and _slot_payment_risk(text)
    parts = []
    pos = 0
    for match in _LABELED_VALUE.finditer(text):
        if match.start() < pos or match[1] is None:
            continue
        role = labels.get(match[1].casefold())
        if role is None or role in seen or not values[role]:
            return text, False
        value = re.compile(values[role] + end).match(text, match.end())
        if not value:
            return text, False
        if separate_amount:
            gap = text[pos : match.start()]
            if not seen:
                if role != 0 or (gap.strip() and not gap.rstrip(" \t").endswith(("\n", "。", "."))):
                    return text, False
            elif gap.strip(" \t\r\n/|,，;；") or role < max(seen):
                return text, False
        parts.append(text[pos : match.start()])
        pos = value.end()
        seen.add(role)
    if seen:
        if separate_amount and _slot_payment_risk(text[pos:]):
            return text, False
        parts.append(text[pos:])
        return "\n".join(parts), len(seen) == sum(bool(v) for v in values)
    # 纯字母标识符可能是指令中的单词，只能通过显式字段核验。
    if separate_amount:
        # 未带订单字段的纯状态原文仍可核验，匿名数字块不能证明金额用途。
        return text, not required and not has_refund_amount(text)
    if not (anchor.sku.isalpha() or anchor.order_no.isalpha()):
        block = r"(?<![A-Za-z0-9_.&+-])" + r"[ /\n\r]+".join(v for v in values if v) + end
        rest, count = re.subn(block, "\n", text, count=1)
        if count:
            return rest, True
    return text, not required


_NEUTRAL = {
    SupportedLanguage.ZH: {
        "您好",
        "请核对以下信息",
        "请核对",
        "请确认以下信息",
        "请核对订单信息",
        "请查看以下信息",
    },
    SupportedLanguage.EN: {
        "hello",
        "please check these details",
        "please check",
        "please verify these details",
        "please confirm these details",
        "please review these details",
        "please check the details",
    },
    SupportedLanguage.DE: {
        "guten tag",
        "bitte prüfen sie diese angaben",
        "bitte prüfen sie",
        "bitte überprüfen sie diese angaben",
    },
    SupportedLanguage.JA: {"以下の内容をご確認ください", "ご確認ください", "内容をご確認ください"},
}


def _render_phrases(action: str) -> dict[SupportedLanguage, str]:
    return {lang: REFUND_PHRASES[action][lang.value][0] for lang in SupportedLanguage}


_REFUNDED = _render_phrases("completed")
_PENDING_REVIEW = _render_phrases("pending")
_COMPLETED = {lang: set(REFUND_PHRASES["completed"][lang.value]) for lang in SupportedLanguage}
_REFUND_ACTIONS = {
    action: _render_phrases(action)
    for action in REFUND_PHRASES
    if action not in {"completed", "pending"}
}
_MANUAL_REVIEW = "原文包含未能核实或保留的事实，请人工复核"


@dataclass(frozen=True)
class _TranslationFacts:
    safety: bool
    forbid_disassembly: bool
    pending: bool
    completed: bool
    action: str | None
    allow_completion: bool
    warnings: frozenset[str]
    verified: bool


def _translation_facts(
    source: str,
    anchor: MultilingualFactAnchor,
    safety_required: bool,
    order_status: str,
    has_refund_receipt: bool,
) -> _TranslationFacts:
    raw = " ".join(source.casefold().split())
    forbid_disassembly = any(term in raw for term in _NO_DISASSEMBLY.values())
    safety = requires_safety_notice(source) or safety_required or forbid_disassembly
    shown, detected = redact_outbound_text(source)
    for name in detected:
        shown = shown.replace(f"[{name}]", " ")
    # 脱敏后只剩件数时，须与结构化数量完全一致。
    if "phone" in detected and re.fullmatch(
        rf"/?\s*{anchor.quantity}\s*(?:件|pcs)\s*/?", normalize_width(shown).strip(), re.I
    ):
        shown = ""
    rest, bound = _consume_slots(shown, anchor, required=False)
    amount_claim = has_refund_amount(rest) or (bool(detected) and has_refund_amount(source))
    phrases = _phrases(rest)
    pending = bool(phrases & refund_terms("pending"))
    completed = any(phrases & terms for terms in _COMPLETED.values())
    actions = {key for key in _REFUND_ACTIONS if phrases & refund_terms(key)}
    action = next(iter(actions)) if len(actions) == 1 else None
    action_verified = not actions or (
        action is not None
        and not pending
        and not completed
        and check_commitment_boundary(
            _REFUND_ACTIONS[action][SupportedLanguage.ZH],
            order_status=order_status,
            has_refund_receipt=has_refund_receipt,
            applicable_rules=(),
        ).compliant
    )
    allow_completion = (
        (completed or source == "")
        and not pending
        and is_refund_completion_confirmed(
            order_status=order_status, has_refund_receipt=has_refund_receipt
        )
    )
    warnings = frozenset(p for p in phrases if matches_template_warning(p))
    known = {"please check your brand name", *refund_terms("pending"), *warnings}
    for lang in SupportedLanguage:
        known.update(_NEUTRAL[lang], _COMPLETED[lang])
    if action:
        known.update(refund_terms(action))
    unknown = phrases - known
    if safety:
        unknown = {p for p in unknown if not _source_safety_phrase(p)}
    verified = (
        not amount_claim
        and action_verified
        and bound
        and not unknown
        and (not completed or allow_completion)
    )
    return _TranslationFacts(
        safety,
        forbid_disassembly,
        pending,
        completed,
        action,
        allow_completion,
        warnings,
        verified,
    )


_PHRASE_BREAKS = str.maketrans(dict.fromkeys(".。!！?？;；/,，:：|", "\n"))


def _phrase_parts(text: str) -> list[str]:
    parts: list[str] = []
    for segment in text.translate(_PHRASE_BREAKS).split("\n"):
        phrase = " ".join(segment.split())
        # 仅完整匹配警示时，顿号才是字段连接符。
        if "、" in phrase and matches_template_warning(phrase.casefold()):
            parts.append(phrase)
        else:
            parts.extend(part.strip() for part in phrase.split("、") if part.strip())
    return parts


def _phrases(text: str) -> set[str]:
    return {part.casefold() for part in _phrase_parts(text)}


def requires_safety_notice(source: str, configured: Sequence[str] = ()) -> bool:
    text = " ".join(source.casefold().split())
    return any(cue in text for cue in (*_SAFETY_CUES, *effective_safety_signals(configured)))


def _source_safety_phrase(phrase: str) -> bool:
    if (
        phrase in _SAFETY_CUES
        or phrase
        in {
            "das gerät raucht",
            "das gerät steht in brand",
            "das gerät brennt",
            "発煙しています",
            "the device is smoking",
            "the device is overheating",
        }
        or re.fullmatch(
            r"(?:的)?(?:设备|产品)?(?:正在|异常)?(?:冒烟|发热|过热|起火|爆炸|烧焦)", phrase
        )
    ):
        return True
    return any(
        phrase == _NO_DISASSEMBLY[lang]
        or re.fullmatch(_STOP_USE[lang], phrase)
        or re.fullmatch(_ESCALATE[lang], phrase)
        for lang in SupportedLanguage
    )


def _preserves_safety(
    phrases: set[str], language: SupportedLanguage, *, require_prohibition: bool
) -> bool:
    stop = {p for p in phrases if re.fullmatch(_STOP_USE[language], p)}
    lead = {p for p in phrases if re.fullmatch(_ESCALATE[language], p)}
    prohibition = _NO_DISASSEMBLY[language]
    return bool(
        stop
        and lead
        and (not require_prohibition or prohibition in phrases)
        and not phrases - stop - lead - {prohibition}
    )


def _amount(money: Money) -> str:
    return f"{money.cents // 100}.{money.cents % 100:02d}"


def _translation_data_allowed(text: str) -> bool:
    decision = analyze_privacy(text)
    return decision.original_export_allowed and not decision.requires_human_review


def render_deterministic_multilingual_reply(
    *,
    source_reply: str,
    anchor: MultilingualFactAnchor,
    target_language: SupportedLanguage,
    safety_required: bool = False,
    order_status: str = "",
    has_refund_receipt: bool = False,
) -> MultilingualReplyResult:
    facts = _translation_facts(
        source_reply, anchor, safety_required, order_status, has_refund_receipt
    )
    greeting, quantity, amount, day, order = _LABELS[target_language]
    fields = [("SKU", anchor.sku), (quantity, str(anchor.quantity))]
    if anchor.amount is not None:
        fields.append((amount, f"{_amount(anchor.amount)} {anchor.amount.currency}"))
    if anchor.event_date:
        fields.append((day, anchor.event_date.isoformat()))
    if anchor.order_no:
        fields.append((order, anchor.order_no))
    text = "\n".join([greeting, *(f"{label}: {value}" for label, value in fields)])
    separator = "。\n" if target_language in (SupportedLanguage.ZH, SupportedLanguage.JA) else ".\n"
    if facts.safety:
        text += "\n" + _SAFETY_NOTICES[target_language]
    original = {p.casefold(): p for p in sorted(_phrase_parts(source_reply))}
    for warning in sorted(facts.warnings):
        if matches_template_warning(warning, target_language.value):
            text += "\n" + original.get(warning, warning)
    if facts.action and facts.verified:
        text = _REFUND_ACTIONS[facts.action][target_language] + separator + text
    elif facts.pending:
        text = _PENDING_REVIEW[target_language] + separator + text
    elif facts.completed and facts.allow_completion and facts.verified:
        text = _REFUNDED[target_language] + separator + text
    valid, reason = _verify_translation(
        text, anchor, facts, target_language, order_status, has_refund_receipt, ()
    )
    if not _translation_data_allowed(text):
        raise ValueError("模板包含敏感信息")
    return MultilingualReplyResult(
        target_language,
        redact_outbound_text(source_reply)[0],
        text,
        tuple(value for _, value in fields),
        valid,
        valid,
        used_fallback=not valid,
        fallback_reason=reason,
    )


def verify_multilingual_fact_preservation(
    candidate_text: str,
    *,
    anchor: MultilingualFactAnchor,
    source_reply: str = "",
    safety_required: bool = False,
    target_language: SupportedLanguage | None = None,
    order_status: str = "",
    has_refund_receipt: bool = False,
    applicable_rules: Sequence[KnowledgeRule] = (),
) -> tuple[bool, str | None]:
    facts = _translation_facts(
        source_reply, anchor, safety_required, order_status, has_refund_receipt
    )
    return _verify_translation(
        candidate_text,
        anchor,
        facts,
        target_language,
        order_status,
        has_refund_receipt,
        applicable_rules,
    )


def _verify_translation(
    candidate_text: str,
    anchor: MultilingualFactAnchor,
    facts: _TranslationFacts,
    target_language: SupportedLanguage | None,
    order_status: str,
    has_refund_receipt: bool,
    applicable_rules: Sequence[KnowledgeRule],
) -> tuple[bool, str | None]:
    if not facts.verified:
        return False, _MANUAL_REVIEW
    if not candidate_text.strip():
        return False, "答复为空"
    # 先检查整份原文的个人数据和含糊号码，再绑定槽。剩余文案逐句核对来源。
    if not _translation_data_allowed(candidate_text):
        return False, "译文包含未脱敏敏感信息"
    rest, bound = _consume_slots(candidate_text, anchor, required=True, language=target_language)
    if not bound:
        return False, "字段与业务对象不匹配"
    phrases = _phrases(rest)
    if any(not audit_service_privacy(p, is_outbound_reply=True).compliant for p in phrases):
        return False, "译文不得索要无关个人信息"
    boundary_text = rest
    if facts.safety:
        boundary_text = "\n".join(" ".join(line.casefold().split()) for line in rest.splitlines())
        for prohibition in _NO_DISASSEMBLY.values():
            boundary_text = boundary_text.replace(prohibition, " ")
    boundary = check_commitment_boundary(
        boundary_text,
        order_status=order_status,
        has_refund_receipt=has_refund_receipt,
        applicable_rules=applicable_rules,
    )
    if not boundary.compliant:
        return False, "；".join(boundary.violations)
    languages = (target_language,) if target_language else tuple(SupportedLanguage)
    neutral = {p for lang in languages for p in _NEUTRAL[lang]}
    pending = {p for lang in languages for p in REFUND_PHRASES["pending"][lang.value]}
    completed = {p for lang in languages for p in _COMPLETED[lang]}
    warnings = {
        p
        for p in phrases
        if matches_template_warning(p, target_language.value if target_language else None)
    }
    extra = phrases - neutral - warnings
    if facts.action:
        expected = {p for lang in languages for p in REFUND_PHRASES[facts.action][lang.value]}
        if not extra & expected:
            return False, _MANUAL_REVIEW
        extra -= expected
    if facts.pending:
        extra -= pending
    if facts.allow_completion:
        extra -= completed
    if facts.safety:
        if not any(
            _preserves_safety(
                extra,
                lang,
                require_prohibition=facts.forbid_disassembly
                or facts.pending
                or facts.completed
                or facts.action is not None,
            )
            for lang in languages
        ):
            return False, "安全停用与升级要求未保留"
    elif extra:
        return False, "包含未经核实的附加承诺或说明"
    if (
        not facts.warnings.issubset(warnings)
        or (facts.pending and not phrases & pending)
        or (facts.completed and not phrases & completed)
    ):
        return False, _MANUAL_REVIEW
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
