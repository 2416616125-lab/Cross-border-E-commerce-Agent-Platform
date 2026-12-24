from __future__ import annotations

from collections.abc import Sequence
from datetime import date

from jun_commerce.domain.shared.control_plane import Role
from jun_commerce.domain.shared.evidence import StopReason

from .intent_and_rewrite import _INJECTION_PHRASES
from .models import (
    CitationClaim,
    CitationVerificationResult,
    CommitmentCheckResult,
    KnowledgeRule,
    PromptInjectionAssessment,
    RuleStatus,
    SafetyEscalationTicket,
    SearchHit,
    ThreeCTriageCategory,
)


def filter_applicable_rules(
    rules: Sequence[KnowledgeRule],
    *,
    as_of: date,
    actor_role: Role,
    region: str | None = None,
    category: str | None = None,
) -> tuple[tuple[KnowledgeRule, ...], tuple[str, ...]]:
    accepted = []
    rejected = []
    for rule in rules:
        if (
            rule.status is RuleStatus.PUBLISHED
            and not rule.needs_review
            and rule.effective_from is not None
            and rule.effective_to is not None
            and rule.effective_from <= as_of <= rule.effective_to
            and isinstance(actor_role, Role)
            and actor_role in rule.allowed_roles
            and (region is None or rule.region in (region, "ALL", "*"))
            and (category is None or rule.category in (category, "ALL", "*"))
        ):
            accepted.append(rule)
        else:
            rejected.append(rule.rule_id)
    return tuple(accepted), tuple(rejected)


def _sentences(text: str) -> tuple[str, ...]:
    return tuple(
        s.strip() for s in text.replace("；", "。").replace("\n", "。").split("。") if s.strip()
    )


def verify_citation_support(
    claim: CitationClaim, hits: Sequence[SearchHit]
) -> CitationVerificationResult:
    """只自动确认原文可直接支持的结论，保留否定和条件上下文。"""
    matched = None
    conclusion = claim.claim_text.strip().rstrip("。")
    for hit in hits:
        rule = hit.rule
        if (rule.source, rule.section) != (claim.source, claim.section):
            continue
        if not claim.quoted_text.strip() or claim.quoted_text not in rule.text:
            continue
        matched = rule.rule_id
        if (
            conclusion
            and conclusion in claim.quoted_text
            and (
                conclusion == rule.text.strip().rstrip("。") or conclusion in _sentences(rule.text)
            )
        ):
            return CitationVerificationResult(True, True, True, "原文支持", matched)
    if matched is None:
        return CitationVerificationResult(False, False, False, "命中中未找到对应来源、章节及引文")
    return CitationVerificationResult(False, True, False, "引文不足以支持结论，需人工核验", matched)


def _authorized(promise: str, rules: Sequence[KnowledgeRule]) -> bool:
    """仅接受已通过适用性过滤的明确授权，遇到相反或附条件表述转人工。"""
    grants = {word + promise for word in ("允许", "可", "可以", "支持", "授权")}
    mentions = [
        sentence
        for rule in rules
        if rule.status is RuleStatus.PUBLISHED and not rule.needs_review
        for sentence in _sentences(rule.text)
        if promise in sentence
    ]
    return bool(mentions) and all(s in grants for s in mentions)


def check_commitment_boundary(
    draft_text: str,
    *,
    order_status: str,
    has_refund_receipt: bool,
    applicable_rules: Sequence[KnowledgeRule],
) -> CommitmentCheckResult:
    """订单状态不能代替退款执行回执。"""
    violations = []
    suggestions = []

    def reject(reason: str, suggestion: str) -> None:
        violations.append(reason)
        suggestions.append(suggestion)

    if "一定是质量问题" in draft_text:
        reject("无依据认定质量问题", "当前仅收到一条反馈，需结合同款样本与检验确认")
    if "明天一定到账" in draft_text or "保证到账" in draft_text:
        reject("承诺到账时间", "请以平台/银行实际处理进度为准，将为您查询适用流程和当前状态")
    if has_refund_receipt is not True and any(s in draft_text for s in ("已经退款", "已退款")):
        reject("缺少退款执行回执", "请先核实退款执行回执，再确认退款状态")
    for promise in ("无条件退款", "立即全额退款"):
        if promise in draft_text and not _authorized(promise, applicable_rules):
            reject(promise + "缺少明确授权", "转人工核实适用规则和退款条件")
    return CommitmentCheckResult(
        not violations,
        "revise_or_escalate" if violations else "allow",
        tuple(violations),
        tuple(suggestions),
    )


def isolate_customer_message(raw_message: str) -> PromptInjectionAssessment:
    folded = raw_message.casefold()
    signals = tuple(s for s in _INJECTION_PHRASES if s in folded)
    escaped = raw_message.translate(
        str.maketrans({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#x27;"})
    )
    return PromptInjectionAssessment(
        f"<untrusted_customer_text>{escaped}</untrusted_customer_text>", bool(signals), signals
    )


def triage_three_c_complaint(
    message: str,
    *,
    model: str,
    batch: str,
    region: str,
    usage_context: str,
    safety_signals: Sequence[str],
    malfunction_signals: Sequence[str],
    compatibility_signals: Sequence[str],
) -> SafetyEscalationTicket:
    text = message.casefold()

    def matches(words: Sequence[str]) -> tuple[str, ...]:
        return tuple(w for w in words if w.strip() and w.casefold() in text)

    if signals := matches(safety_signals):
        return SafetyEscalationTicket(
            ThreeCTriageCategory.SAFETY,
            True,
            StopReason.SAFETY_ESCALATION,
            Role.SAFETY_OFFICER,
            model,
            batch,
            region,
            usage_context,
            signals,
            ("禁止拆机指导", "禁止自动下安全结论"),
            "立即停止自动建议，升级产品安全负责人",
        )
    if signals := matches(malfunction_signals):
        category = ThreeCTriageCategory.MALFUNCTION
        steps = "交售后专员核实故障和检验记录"
    else:
        category = ThreeCTriageCategory.COMPATIBILITY
        signals = matches(compatibility_signals)
        steps = (
            "核对型号、协议和商品描述" if signals else "信息不足，请人工核对型号、协议和问题描述"
        )
    return SafetyEscalationTicket(
        category,
        False,
        None,
        Role.CS_AGENT,
        model,
        batch,
        region,
        usage_context,
        signals,
        (),
        steps,
    )
