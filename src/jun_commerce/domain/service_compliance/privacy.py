from __future__ import annotations

import re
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
    "社保号",
    "SSN",
    "credit card",
    "bank card",
    "passport number",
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
_COLLECTION_BREAK = re.compile(r"[，,。.！？!?\n;；:：()（）]|但|(?<!并)且")
_ZH_OWNER = r"(?:(?:您的|你的|任何)\s*)?"
_EN_OWNER = r"(?:(?:your|the|any|my)\s+)?"
_PROHIBITION = re.compile(
    r"(?:无需|不必|请勿|不要|禁止|请别)\s*(?:提供|发送|提交|透露|分享|告知|填写|上传)?\s*"
    rf"(?:{_ZH_OWNER}(?:{_FIELD_LIST})号?\s*(?:以及|并且|[和或、及与])\s*)*{_ZH_OWNER}$"
    r"|\b(?:do not|don't|never|no need to)\s+"
    r"(?:share|send|provide|submit|give|disclose|enter|upload|tell)\s+"
    rf"(?:{_EN_OWNER}(?:{_FIELD_LIST}|passwords|pin)(?: number)?\s+(?:and|or)\s+)*{_EN_OWNER}$"
)


_REQUEST = re.compile(
    r"提供|发送|提交|透露|分享|告知|填写|上传|确认|出示|输入|索要|报上|留下|需要|请给"
    r"|\b(?:share|send|provide|submit|give|disclose|enter|upload|tell|confirm|need|supply|show)\b"
)


def _collection_requests(text: str) -> tuple[str, ...]:
    uncovered = set()
    normalized = normalize_width(text).casefold()
    for segment in _COLLECTION_BREAK.split(normalized.replace(":", " ")):
        segment = " ".join(segment.split())
        if not _REQUEST.search(segment):
            continue
        for occurrence in _PRIVATE_FIELD.finditer(segment):
            if not _PROHIBITION.search(segment, 0, occurrence.start()):
                uncovered.add(occurrence[0])
    return tuple(field for field in _PRIVATE_FIELDS if field.casefold() in uncovered)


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
    requests = _collection_requests(text) if is_outbound_reply else ()
    notes = []
    if not decision.original_export_allowed:
        notes.append("已脱敏，原文禁止共享")
    if decision.requires_human_review:
        notes.append("含未明确归类的号码，请人工复核")
    if contains_private_agent_notes:
        notes.append("客服私有笔记禁止共享")
    if requests:
        notes.append("不得索要无关个人信息")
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
    return any(
        _PROHIBITION.fullmatch(segment, 0, m.start())
        and segment[m.end() :] in ("", "号", " number")
        for m in _PRIVATE_FIELD.finditer(segment)
    )
