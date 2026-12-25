from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import date
from itertools import combinations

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


def _matches_scope(scope: str, requested: str | None) -> bool:
    value = scope.strip().upper()
    return value in {"ALL", "*"} or (bool(value) and value == (requested or "").strip().upper())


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
            and _matches_scope(rule.region, region)
            and _matches_scope(rule.category, category)
        ):
            accepted.append(rule)
        else:
            rejected.append(rule.rule_id)
    return tuple(accepted), tuple(rejected)


_OPPOSITES = (
    (
        (
            "无需审核",
            "免审核",
            "不需审核",
            "不需要审核",
            "无需审批",
            "免审批",
            "不需审批",
            "不需要审批",
            "no review required",
            "without approval",
        ),
        (
            "必须审核",
            "需审核",
            "需要审核",
            "须审核",
            "必须审批",
            "需审批",
            "需要审批",
            "must be reviewed",
            "requires approval",
        ),
    ),
    (
        (
            "允许退货",
            "支持退货",
            "可以退货",
            "可退货",
            "允许退款",
            "支持退款",
            "允许无条件退款",
            "无条件退货",
            "return allowed",
        ),
        (
            "不可退货",
            "不允许退货",
            "不支持退货",
            "禁止退货",
            "不可退款",
            "不允许退款",
            "不支持退款",
            "禁止退款",
            "禁止无条件退款",
            "不允许无条件退款",
            "禁止无条件退货",
            "no returns",
            "non-refundable",
        ),
    ),
    (
        ("允许换货", "支持换货"),
        ("不可换货", "不支持换货", "不允许换货"),
    ),
    (
        ("提供保修", "支持保修"),
        ("不提供保修", "不支持保修", "不保修"),
    ),
)


def _polarities(text: str) -> set[tuple[int, int]]:
    # 优先消费长词，避免将“不支持退货”同时识别为“支持退货”。
    signs = set()
    for group, pair in enumerate(_OPPOSITES):
        remaining = text.casefold()
        terms = [(term, side) for side, words in enumerate(pair) for term in words]
        for term, side in sorted(terms, key=lambda item: -len(item[0])):
            if term in remaining:
                signs.add((group, side))
                remaining = remaining.replace(term, " ")
    return signs


def _same_topic_and_scope(a: KnowledgeRule, b: KnowledgeRule) -> bool:
    return (
        a.title.strip().casefold() == b.title.strip().casefold()
        and (_matches_scope(a.region, b.region) or _matches_scope(b.region, a.region))
        and (_matches_scope(a.category, b.category) or _matches_scope(b.category, a.category))
    )


def detect_unresolved_rule_conflicts(rules: Sequence[KnowledgeRule]) -> tuple[str, ...]:
    """只比较适用范围及生效期重叠的规则，不以召回排序裁决冲突。"""
    conflicts = []
    candidates = [
        (rule, _polarities(rule.text)) for rule in rules if rule.status is RuleStatus.PUBLISHED
    ]
    for (a, left), (b, right) in combinations(candidates, 2):
        if (
            a.rule_id == b.rule_id
            or not _same_topic_and_scope(a, b)
            or not a.effective_from
            or not a.effective_to
            or not b.effective_from
            or not b.effective_to
            or a.effective_to < b.effective_from
            or b.effective_to < a.effective_from
            or not any((group, 1 - side) in right for group, side in left)
        ):
            continue
        conflicts.append(f"{a.source} ({a.rule_id}) 与 {b.source} ({b.rule_id}) 规则要求相反")
    return tuple(conflicts)


_RESTRICTION = re.compile(
    r"仅限|仅适用|仅支持|限于|前提|条件|除外|例外|但|不过|除非|不得|不可|不能|禁止|须|需|未拆封|凭"
    r"|only|except|unless|must|provided|subject to|not valid|cannot|excluding",
    re.IGNORECASE,
)


def _sentences(text: str) -> tuple[str, ...]:
    return tuple(s.strip() for s in re.split(r"[。；;\n]|(?<!\d)\.(?=\s|$)", text) if s.strip())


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
        sentences = _sentences(rule.text)
        if len(sentences) > 1:
            retained = set(_sentences(conclusion)) & set(_sentences(claim.quoted_text))
            if any(s not in retained and _RESTRICTION.search(s) for s in sentences):
                return CitationVerificationResult(
                    False, True, False, "引文遗漏原文限制条件，需人工核验", matched
                )
        if (
            conclusion
            and conclusion in claim.quoted_text
            and (conclusion == rule.text.strip().rstrip("。") or conclusion in sentences)
        ):
            return CitationVerificationResult(True, True, True, "原文支持", matched)
    if matched is None:
        return CitationVerificationResult(False, False, False, "命中中未找到对应来源、章节及引文")
    return CitationVerificationResult(False, True, False, "引文不足以支持结论，需人工核验", matched)


def draft_matches_claims(draft_text: str, claims: Sequence[CitationClaim]) -> bool:
    """逐句比对已核验的结论，禁止截掉条件或追加未引用的断言。"""
    expected = tuple(sentence for claim in claims for sentence in _sentences(claim.claim_text))
    return bool(expected) and _sentences(draft_text) == expected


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


_DISASSEMBLY = (
    "拆机",
    "拆卸",
    "拆开外壳",
    "打开外壳",
    "打开主板",
    "自行拆",
    "内部维修",
    "维修内部",
    "拆开机壳",
    "disassemble",
    "open the casing",
    "take apart",
    "unscrew",
    "remove the battery",
    "pry open",
    "open the back cover",
)
_HARDWARE_ACTION = re.compile(
    r"(?:拧下|拧开|拆下|拆开|撬开|打开|卸下)[^。；\n]{0,12}(?:螺丝|背板|后盖|外壳|机壳|主板|电池|电芯)"
    r"|(?:取出|拆出|拆卸|更换)[^。；\n]{0,8}(?:电池|电芯|主板|内部)"
)
_UNSAFE_ASSURANCES = (
    "百分之百安全",
    "百分百安全",
    "100%安全",
    "没有安全风险",
    "没有安全隐患",
    "无安全隐患",
    "无安全风险",
    "不会起火",
    "不会爆炸",
    "可以继续使用",
    "放心继续使用",
    "放心使用",
    "100 percent safe",
    "safe to use",
    "safe to continue",
    "绝对安全",
    "完全安全",
    "没有任何安全风险",
    "肯定不会起火",
    "安全无隐患",
    "completely safe",
    "100% safe",
    "safe to keep using",
    "no safety risk",
)
_PENDING = (
    "待审核",
    "审核中",
    "处理中",
    "未完成",
    "未批准",
    "待批准",
    "待审批",
    "审批中",
    "未通过",
    "未审核",
    "未退款",
    "已拒绝",
    "pending",
    "reviewing",
    "open",
    "processing",
    "not approved",
    "rejected",
)
_COMPLETED = (
    "已到账",
    "已经到账",
    "资金到账",
    "款项到账",
    "到账成功",
    "已退回",
    "funds arrived",
    "already arrived",
    "退款成功",
    "退款已成功",
    "退款已执行",
    "已退款",
    "已经退款",
    "退款已完成",
    "退款完成",
    "refunded",
    "refund completed",
)
_APPROVALS = (
    "已批准",
    "批准退款",
    "同意退款",
    "立即全额退款",
    "全额退款",
    "无条件退款",
    "approved",
    "unconditional refund",
)
_ARRIVAL = re.compile(
    r"(?:\d{4}[-年/]\d{1,2}[-月/]\d{1,2}|明天|今日|今天|保证|\d+\s*(?:天|日|小时)).*到账"
    r"|arrive by|guaranteed"
)
_AMOUNT = re.compile(
    r"(?:\d+(?:\.\d+)?\s*(?:元|美元|usd|cny|rmb|\$)|\$\s*\d+).*(?:退|到账)"
    r"|(?:退还|退款|赔偿)\s*[:：]?\s*(?:usd|cny|rmb|\$)?\s*\d+"
)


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

    text = " ".join(draft_text.casefold().split())
    pending = any(word in order_status.casefold() for word in _PENDING)
    unconfirmed = has_refund_receipt is not True or pending

    if any(word in text for word in _DISASSEMBLY) or _HARDWARE_ACTION.search(text):
        reject("禁止拆机或内部维修指导", "请联系专业售后人员")
    if any(word in text for word in _UNSAFE_ASSURANCES):
        reject("禁止自动作出安全结论", "请转产品安全负责人核验")
    if any(
        word in text
        for word in (
            "一定是质量问题",
            "确认为质量问题",
            "确定是质量问题",
            "属于质量问题",
            "definitely a quality defect",
        )
    ):
        reject("无依据认定质量问题", "当前仅收到一条反馈，需结合同款样本与检验确认")
    if unconfirmed and any(word in text for word in _COMPLETED):
        reject("缺少退款执行回执或订单状态冲突", "请先核实退款执行回执，再确认退款状态")
    for promise in _APPROVALS:
        if promise == "全额退款" and "立即全额退款" in text:
            continue
        if promise in text and (
            pending or (unconfirmed and not _authorized(promise, applicable_rules))
        ):
            reject(promise + "缺少明确授权或状态冲突", "转人工核实适用规则和退款条件")
    # 执行回执与知识库均不能证明具体金额或银行到账时间。
    for sentence in _sentences(text):
        if _ARRIVAL.search(sentence):
            reject("承诺到账时间", "请以平台/银行实际处理进度为准，将为您查询适用流程和当前状态")
        if _AMOUNT.search(sentence):
            reject("承诺具体退款金额", "请先核实退款金额与适用规则")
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


DEFAULT_SAFETY_SIGNALS = (
    "发热",
    "过热",
    "冒烟",
    "起火",
    "烧焦",
    "爆炸",
    "overheating",
    "smoke",
    "fire",
)


def effective_safety_signals(configured: Sequence[str] = ()) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            word.strip().casefold()
            for word in (*DEFAULT_SAFETY_SIGNALS, *configured)
            if word.strip()
        )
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

    if signals := matches(effective_safety_signals(safety_signals)):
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
