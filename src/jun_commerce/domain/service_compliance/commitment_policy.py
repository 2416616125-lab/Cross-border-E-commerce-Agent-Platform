"""退款事实与授权策略。识别风险和允许作出承诺是两项独立判断。"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from .models import KnowledgeRule, RuleStatus
from .refund_amounts import StatementPurpose, amount_purpose, normalize_claim


class ClaimKind(StrEnum):
    STATUS_FIELD = "status_field"
    SETTLEMENT = "settlement"
    EXECUTION = "execution"
    APPROVAL = "approval"
    CONDITIONS = "conditions"
    DEADLINE = "deadline"
    AMOUNT = "amount"


@dataclass(frozen=True)
class CommitmentFinding:
    kind: ClaimKind
    reason: str
    suggestion: str


@dataclass(frozen=True)
class CommitmentAssessment:
    purpose: StatementPurpose
    findings: tuple[CommitmentFinding, ...]


def sentences(text: str) -> tuple[str, ...]:
    return tuple(s.strip() for s in re.split(r"[。；;\n]|(?<!\d)\.(?=\s|$)", text) if s.strip())


def _authorized(promise: str, rules: Sequence[KnowledgeRule]) -> bool:
    """仅接受已通过适用性过滤的明确授权，遇到相反或附条件表述转人工。"""
    grants = {word + promise for word in ("允许", "可", "可以", "支持", "授权")}
    mentions = [
        sentence
        for rule in rules
        if rule.status is RuleStatus.PUBLISHED and not rule.needs_review
        for sentence in sentences(rule.text)
        if promise in sentence
    ]
    return bool(mentions) and all(s in grants for s in mentions)


# 每组首项用于生成答复，其余为同义表述。
REFUND_PHRASES: dict[str, dict[str, tuple[str, ...]]] = {
    "completed": {
        "zh": (
            "已退款",
            "已经退款",
            "退款已完成",
            "退款完成",
            "已完成退款",
            "退款成功",
            "退款已成功",
            "退款已执行",
            "已退回",
        ),
        "en": ("refund completed", "refunded", "refund_completed"),
        "de": ("wurde erstattet",),
        "ja": ("返金済み", "返金しました"),
    },
    "pending": {
        "zh": ("退款待审核",),
        "en": ("refund pending review",),
        "de": ("erstattung wird geprüft",),
        "ja": ("返金審査中",),
    },
    "apply": {
        "zh": ("可按退货流程申请退款",),
        "en": ("you can request a refund through the return process",),
        "ja": ("返品手続きで返金を申請できます",),
        "de": ("sie können im rückgabeverfahren eine erstattung beantragen",),
    },
    "approved": {
        "zh": ("退款已批准", "已批准", "批准退款", "同意退款"),
        "en": ("refund approved", "approved"),
        "ja": ("返金が承認されました",),
        "de": ("die rückerstattung wurde genehmigt",),
    },
    "settled": {
        "zh": (
            "退款已到账",
            "已到账",
            "已经到账",
            "资金到账",
            "资金已到账",
            "款项到账",
            "到账成功",
        ),
        "en": ("funds arrived", "already arrived", "settled"),
        "ja": ("返金が入金されました",),
        "de": ("die erstattung ist eingegangen",),
    },
    "full": {
        "zh": ("已全额退款", "全额退款已完成"),
        "en": ("full refund completed", "fully refunded"),
        "ja": ("全額返金済み",),
        "de": ("der volle betrag wurde erstattet",),
    },
}


def refund_terms(action: str) -> frozenset[str]:
    return frozenset(term for terms in REFUND_PHRASES[action].values() for term in terms)


_ARRIVED = re.compile(
    "|".join(
        rf"(?<![a-z]){re.escape(term)}(?![a-z])" if term.isascii() else re.escape(term)
        for term in sorted(refund_terms("settled"))
    )
)
_COMPLETED = refund_terms("completed") | refund_terms("full")
_APPROVALS = sorted(refund_terms("approved"), key=lambda term: (-len(term), term))
_REFUND_TERMS = (
    "立即全额退款",
    "全额退款",
    "无条件退款",
    "unconditional refund",
)
_ARRIVAL = re.compile(
    r"(?:\d{4}[-年/]\d{1,2}[-月/]\d{1,2}|明天|今日|今天|保证|\d+\s*(?:天|日|小时)).*到账"
    r"|arrive by|guaranteed"
)


def classify_refund_order_status(order_status: str) -> str:
    if order_status == "":
        return "omitted"
    status = order_status.strip().casefold().replace("_", " ")
    if status in {"approved", "refund approved", "已批准", "退款已批准", "同意退款"}:
        return "approved"
    if status in {"refunded", "已退款", "refund completed", "退款完成", "已完成退款"}:
        return "completed"
    if status in {"funds arrived", "settled", "已到账", "资金已到账", "退款已到账"}:
        return "settled"
    return "conflicting"


def is_refund_completion_confirmed(*, order_status: str, has_refund_receipt: bool) -> bool:
    return has_refund_receipt is True and classify_refund_order_status(order_status) in {
        "omitted",
        "completed",
        "settled",
    }


def is_refund_approval_confirmed(
    *,
    order_status: str,
    has_refund_receipt: bool,
    promise: str,
    applicable_rules: Sequence[KnowledgeRule],
) -> bool:
    state = classify_refund_order_status(order_status)
    if state == "omitted":
        return has_refund_receipt is True or any(
            _authorized(term, applicable_rules) for term in _APPROVALS if term in promise
        )
    return state in {"approved", "completed", "settled"}


def is_refund_arrival_confirmed(*, order_status: str, has_refund_receipt: bool) -> bool:
    return has_refund_receipt is True and classify_refund_order_status(order_status) == "settled"


def _refund_claims(draft: str) -> str:
    claims = []
    for sentence in sentences(draft):
        text = " ".join(sentence.casefold().split())
        text = re.sub(r"\bnot[ _](?:fully[ _])?(?:refunded|approved|settled)\b", "", text)
        text = re.sub(r"\bunapproved\b", "", text)
        text = re.sub(r"(?<=[a-z])_(?=[a-z])", " ", text)
        claims.append(text.replace("未批准退款", "").replace("未同意退款", ""))
    return "\n".join(claims)


def assess_commitments(
    draft_text: str,
    *,
    order_status: str,
    has_refund_receipt: bool,
    applicable_rules: Sequence[KnowledgeRule],
    customer_request: str = "",
) -> CommitmentAssessment:
    """按动作逐项核验证据。自由文本不可借状态或引用获得具体金额授权。"""
    findings = []

    def reject(kind: ClaimKind, reason: str, suggestion: str) -> None:
        findings.append(CommitmentFinding(kind, reason, suggestion))

    text = normalize_claim(draft_text)
    purpose = amount_purpose(draft_text, customer_request=customer_request)
    claims = _refund_claims(text)
    # 普通正文无权填充系统状态字段，即使其内容碰巧与订单一致。
    if any(
        _ARRIVED.search(field) or any(term in field for term in (*_APPROVALS, *_COMPLETED))
        for field in re.findall(r"(?:订单状态|当前状态)\s*[:：]([^\n]+)", claims)
    ):
        reject(ClaimKind.STATUS_FIELD, "正文包含未经授权的订单状态字段", "请通过订单事实展示状态")
    if _ARRIVED.search(claims) and not is_refund_arrival_confirmed(
        order_status=order_status, has_refund_receipt=has_refund_receipt
    ):
        reject(ClaimKind.SETTLEMENT, "缺少到账确认或执行回执", "请核实银行到账状态")
    if any(word in claims for word in _COMPLETED) and not is_refund_completion_confirmed(
        order_status=order_status, has_refund_receipt=has_refund_receipt
    ):
        reject(
            ClaimKind.EXECUTION,
            "缺少退款执行回执或订单状态冲突",
            "请先核实退款执行回执，再确认退款状态",
        )
    approvals = claims
    for promise in _APPROVALS:
        if promise in approvals and not is_refund_approval_confirmed(
            order_status=order_status,
            has_refund_receipt=has_refund_receipt,
            promise=promise,
            applicable_rules=applicable_rules,
        ):
            reject(
                ClaimKind.APPROVAL,
                promise + "缺少明确授权或状态冲突",
                "转人工核实适用规则和退款条件",
            )
        approvals = approvals.replace(promise, "")
    # 批准本身不证明全额、立即或无条件等额外条款。
    terms = claims
    for full in refund_terms("full"):
        terms = terms.replace(full, "")
    for promise in _REFUND_TERMS:
        if promise in terms and (
            classify_refund_order_status(order_status) == "conflicting"
            or (has_refund_receipt is not True and not _authorized(promise, applicable_rules))
        ):
            reject(
                ClaimKind.CONDITIONS,
                promise + "缺少明确授权或状态冲突",
                "转人工核实适用规则和退款条件",
            )
        terms = terms.replace(promise, "")
    # 执行回执与知识库均不能证明具体金额或银行到账时间。
    for sentence in sentences(text):
        if _ARRIVAL.search(sentence):
            reject(
                ClaimKind.DEADLINE,
                "承诺到账时间",
                "请以平台/银行实际处理进度为准，将为您查询适用流程和当前状态",
            )
    if purpose is StatementPurpose.UNVERIFIED_AMOUNT:
        reject(ClaimKind.AMOUNT, "承诺具体退款金额", "请转人工核实订单、退款金额与币种")
    return CommitmentAssessment(purpose, tuple(findings))
