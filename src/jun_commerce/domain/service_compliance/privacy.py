from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

from jun_commerce.domain.shared.phone import InternationalNumberCheck
from jun_commerce.domain.shared.sensitive_spans import project_sensitive_text
from jun_commerce.domain.shared.text import normalize_width


@dataclass(frozen=True)
class PrivacyDecision:
    """输出只持有投影。原文授权、脱敏副本授权与人工复核分别判定。"""

    redacted_text: str
    detected_types: tuple[str, ...]
    has_ambiguity: bool
    original_export_allowed: bool
    sanitized_export_allowed: bool
    requires_human_review: bool


@dataclass(frozen=True)
class PrivacyAuditResult:
    redacted_text: str
    detected_pii_types: tuple[str, ...]
    prohibited_collection_requests: tuple[str, ...]
    compliant: bool
    shared_export_allowed: bool
    notes: tuple[str, ...]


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
    "护照",
    "驾照",
    "驾驶证",
    "社保号",
    "SSN",
    "credit card",
    "bank card",
    "passport number",
    "passport",
    "driver license",
    "driver's license",
    "home address",
    "住址",
    "地址",
    "账号密码",
    "密码",
    "password",
    "id card",
    "identity card",
    "bank account",
    "verification code",
    "验证码",
)


_FIELD_LIST = "|".join(re.escape(field.casefold()) for field in _PRIVATE_FIELDS)
_PRIVATE_FIELD = re.compile(_FIELD_LIST)
UNSUPPORTED_PAYMENT_POLICIES = frozenset(
    f"{channel}不支持{method}支付"
    for channel in ("我们的门店", "本店", "本平台")
    for method in ("信用卡", "银行卡")
)
# 中性说明只供隐私审计使用，不扩大业务草稿允许陈述的范围。
_PAYMENT_POLICIES = (
    UNSUPPORTED_PAYMENT_POLICIES
    | {f"{channel}支持信用卡支付" for channel in ("", "我们", "门店", "我们的门店", "本店")}
    | {f"{channel}不支持信用卡支付" for channel in ("", "我们", "门店")}
)
_CJK_SPACE = re.compile(r"(?<=[\u4e00-\u9fff])[^\S\n]+(?=[\u4e00-\u9fff])")
_SAFETY_INTRO = re.compile(r"为了?(?:您|你)的安全|for your safety")
_SKU_QUANTITY = re.compile(r"^[a-z]+-\d+ \d+ ")
_ZH_OWNER = r"(?:(?:您的|你的|任何)\s*)?"
_EN_OWNER = r"(?:(?:your|the|any|my)\s+)?"
_PROHIBITION = re.compile(
    r"(?:无需|不必|请勿|不要|禁止|请别)\s*(?:提供|发送|提交|透露|分享|告知|填写|上传)?\s*"
    rf"(?:{_ZH_OWNER}(?:{_FIELD_LIST})号?\s*(?:以及|并且|[和或、及与])\s*)*{_ZH_OWNER}$"
    r"|\b(?:do not|don't|never|no need to)\s+"
    r"(?:share|send|provide|submit|give|disclose|enter|upload|tell)\s+"
    rf"(?:{_EN_OWNER}(?:{_FIELD_LIST}|passwords|pin)(?: number)?\s+(?:and|or)\s+)*{_EN_OWNER}$"
)


_EN_ITEM = (
    r"(?:your |the )?(?:ssn|credit card|bank card|passport number|"
    r"home address|passwords?|pin)(?: number)?"
)
_ZH_ITEM = (
    r"(?:您的|你的)?(?:" + "|".join(f for f in _PRIVATE_FIELDS if not f.isascii()) + r")(?:号)?"
)
_WARNING = {
    "en": re.compile(
        rf"(?:do not|don't|never) (?:share|send|provide) {_EN_ITEM}(?:(?: and | or ){_EN_ITEM})*"
    ),
    "zh": re.compile(rf"(?:请勿|不要)(?:提供|发送|分享){_ZH_ITEM}(?:[和或、]{_ZH_ITEM})*"),
    "de": re.compile(r"teilen sie (?:ihr passwort|ihre kreditkartennummer) nicht mit"),
    "ja": re.compile(r"(?:パスワード|クレジットカード番号)を共有しないでください"),
}


def matches_template_warning(phrase: str, language: str | None = None) -> bool:
    """按完整短语匹配受控模板，调用方传入已规范化的文本。"""
    if language is not None:
        return bool(_WARNING[language].fullmatch(phrase))
    return any(pattern.fullmatch(phrase) for pattern in _WARNING.values())


def _unwrap_clause(clause: str) -> str:
    if clause.startswith("(") and clause.endswith(")"):
        clause = clause[1:-1].strip()
    return clause


def _closed_clause(clause: str) -> bool:
    if _SAFETY_INTRO.fullmatch(clause) or clause in _PAYMENT_POLICIES:
        return True
    # 兼容含商品编号和数量的警示诊断，不授予共享权限。
    clause = _unwrap_clause(clause)
    return is_privacy_warning(_SKU_QUANTITY.sub("", clause))


def _field_key(text: str) -> str:
    # 仅用于发现风险。投影丢失的边界不能用于证明警示或业务授权。
    return "".join(c for c in normalize_width(text).casefold() if c.isalnum())


_FIELD_KEYS = tuple((_field_key(field), field.casefold()) for field in _PRIVATE_FIELDS)


def _pin_positions(text: str) -> Iterator[int]:
    # PIN 仅按完整单词诊断，保留位置以核对禁止前缀。
    start = 0
    for end, char in enumerate(text + " "):
        if char.isalnum() or char == "_":
            continue
        if text[start:end] == "pin":
            yield start
        start = end + 1


def _collection_requests(normalized: str, clauses: list[str]) -> tuple[str, ...]:
    projected = _field_key(normalized)
    fields = {field for key, field in _FIELD_KEYS if key in projected}
    has_pin = next(_pin_positions(normalized), None) is not None
    if not fields and not has_pin:
        return ()
    unverified = [part for part in clauses if not _closed_clause(part)]
    if not unverified:
        return ()

    # 整条回复已被拦截。禁止前缀只用于优先报告未受警示覆盖的字段。
    direct = {
        m[0]
        for part in unverified
        for m in _PRIVATE_FIELD.finditer(part)
        if not _PROHIBITION.search(part, 0, m.start())
    }
    # 直接匹配保留字段边界和否定范围。投影独有的字段按最长名称报告。
    literal = {m[0] for m in _PRIVATE_FIELD.finditer(normalized)}
    if has_pin:
        literal.add("pin")
        if any(
            not _PROHIBITION.search(part, 0, pos)
            for part in unverified
            for pos in _pin_positions(part)
        ):
            direct.add("pin")
    additional = {
        field
        for key, field in _FIELD_KEYS
        if field in fields
        and field not in literal
        and not any(key in other and key != other and name in fields for other, name in _FIELD_KEYS)
    }
    reported = direct | additional or literal
    return tuple(field for field in (*_PRIVATE_FIELDS, "PIN") if field.casefold() in reported)


def _reply_policy(text: str) -> tuple[tuple[str, ...], bool]:
    normalized = _CJK_SPACE.sub("", normalize_width(text).casefold())
    normalized = re.sub(r"[^\S\n]+", " ", normalized)
    clauses = [part.strip() for part in re.split(r"[。.!?！？\n,;；]", normalized) if part.strip()]
    requests = _collection_requests(normalized, clauses)
    return requests, _authorized_reply(clauses)


def _authorized_reply(clauses: list[str]) -> bool:
    if not clauses:
        return False
    # 订单查询的请求槽只能是订单标识，说明槽只能陈述无法确认的物流事实。
    if _order_inquiry(clauses):
        return True
    # 仅完整警示或支付政策可以独立共享。引导语和未绑定的 SKU 都不是凭据。
    substantive = False
    for clause in clauses:
        if _SAFETY_INTRO.fullmatch(clause):
            continue
        if clause not in _PAYMENT_POLICIES and not is_privacy_warning(_unwrap_clause(clause)):
            return False
        substantive = True
    return substantive


def _order_inquiry(clauses: list[str]) -> bool:
    *context, request = clauses
    action, marker, identifier = request.partition("订单")
    if not marker or action not in ("请提供", "请核对") or identifier not in ("号", "编号"):
        return False
    return not context or context == ["无法确认发货时间"]


def redact_sensitive_text(
    text: str, *, international_check: InternationalNumberCheck | None = None
) -> tuple[str, tuple[str, ...]]:
    """仅提供格式识别结果。外发权限由 analyze_privacy 单独判定。"""
    shown, detected, _ = project_sensitive_text(
        text, international_check=international_check, recognition_only=True
    )
    return shown, detected


def analyze_privacy(
    text: str, *, international_check: InternationalNumberCheck | None = None
) -> PrivacyDecision:
    """已确认的隐私字段可以只发投影。未定界数字须阻止自动外发并转人工。"""
    projected, detected, ambiguous = project_sensitive_text(
        text, international_check=international_check
    )
    return PrivacyDecision(
        redacted_text=projected,
        detected_types=detected,
        has_ambiguity=ambiguous,
        original_export_allowed=not detected,
        sanitized_export_allowed=not ambiguous,
        requires_human_review=ambiguous,
    )


def redact_outbound_text(
    text: str, *, international_check: InternationalNumberCheck | None = None
) -> tuple[str, tuple[str, ...]]:
    """兼容展示投影。调用外部服务前通过 analyze_privacy 核对发送权限。"""
    decision = analyze_privacy(text, international_check=international_check)
    return decision.redacted_text, decision.detected_types


def audit_service_privacy(
    text: str,
    *,
    is_outbound_reply: bool = False,
    contains_private_agent_notes: bool = False,
    international_check: InternationalNumberCheck | None = None,
) -> PrivacyAuditResult:
    decision = analyze_privacy(text, international_check=international_check)
    requests, authorized = _reply_policy(text) if is_outbound_reply else ((), True)
    notes = []
    if not decision.original_export_allowed:
        notes.append("已脱敏，原文禁止共享")
    if decision.requires_human_review:
        notes.append("含未明确归类的号码，请人工复核")
    if contains_private_agent_notes:
        notes.append("客服私有笔记禁止共享")
    if requests:
        notes.append("不得索要无关个人信息")
    elif not authorized:
        notes.append("外发回复缺少共享依据，请人工复核")
    return PrivacyAuditResult(
        decision.redacted_text,
        decision.detected_types,
        requests,
        not requests,
        not notes,
        tuple(notes),
    )


def is_privacy_warning(text: str) -> bool:
    """警示必须从句首开始，覆盖全部字段，末尾不允许追加指令。"""
    segment = " ".join(normalize_width(text).casefold().split()).rstrip(".")
    return matches_template_warning(segment) or any(
        _PROHIBITION.fullmatch(segment, 0, m.start())
        and (
            segment[m.end() :] in ("", "号", " number")
            or (m[0] == "password" and segment[m.end() :] == "s")
        )
        for m in _PRIVATE_FIELD.finditer(segment)
    )
