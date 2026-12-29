"""可发送文本的封闭模板。来源、引文及订单快照本身只提供证据。"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .commitment_policy import REFUND_PHRASES, classify_refund_order_status, refund_terms
from .knowledge_and_guards import check_commitment_boundary
from .models import CitationClaim, CommitmentCheckResult, KnowledgeRule
from .privacy import (
    UNSUPPORTED_PAYMENT_POLICIES,
    audit_service_privacy,
    is_privacy_warning,
    redact_outbound_text,
)
from .refund_amounts import POLICY_VALUE, StatementPurpose, amount_purpose

_STATUS = frozenset(term for action in REFUND_PHRASES for term in refund_terms(action))
# 仅允许完整的申请条件、限制及字段释义。数值槽使用已核验条款中的原值和单位。
_RETURN_TERMS = {
    "允许退货",
    "支持退货",
    "支持换货",
    "支持退换货",
    "质量问题支持退换",
    "质量问题支持退换货",
    "保修期内可联系售后处理",
    "质保期内可联系售后处理",
    "物流信息以承运商更新为准",
    "配送时间以物流信息为准",
    "接口不兼容时请核对型号与协议",
    "无法开机可联系售后",
    "接口不兼容时请核对型号与协议，无法开机可联系售后",
    "禁止退货",
    "退货需审核",
    "退货无需审核",
    "退货必须审核",
    "可免审核退货",
    "仅限未拆封商品",
    "服装退货需核实吊牌",
}
_APPLICATION = {
    f"{permission}申请{action}，{condition}"
    for permission in ("允许", "可")
    for action in ("退货", "退款", "退货退款", "换货", "退换货", "保修", "质保")
    for condition in ("需审核", "需审核后处理", "需人工审核", "仅限未拆封商品")
}
_PAYMENT = UNSUPPORTED_PAYMENT_POLICIES | {
    "paid_cents 表示实付金额",
    "paid_cents 表示订单实付金额（分），不代表已执行退款",
}
_CODE = re.compile(r"[A-Z0-9][A-Z0-9._-]{0,63}")
_PRODUCT = re.compile(
    r"(?:无线|蓝牙|有线|快充|USB-C |智能|便携|机械|运动|防水|男士|女士|双肩|手机){0,3}"
    r"(?:耳机|充电器|手机|数据线|电源|适配器|衣服|衬衫|连衣裙|T恤|音箱|键盘|鼠标|手表|"
    r"灯具|台灯|包包|背包|鞋|外套|裤子|支架|保护壳|配件|充电宝|平板电脑|笔记本电脑)"
)
_TOPIC = "支付|交易|退货|退款|换货|保修|质保|物流|配送|尺码|售后|合规|隐私|兼容性"
_SOURCE = re.compile(
    rf"(?:平台|客服|商品|产品|跨境电商)?(?:{_TOPIC})?"
    r"(?:手册|细则|政策|规则|指南|规范|标准|条款|公告|说明|FAQ|SOP)|manual|policy|[A-Z]\d+"
)
_SECTION = re.compile(rf"§?\d+(?:\.\d+)*|第[一二三四五六七八九十\d]+[章节条款]|{_TOPIC}")


def order_field_allowed(key: str, value: str) -> bool:
    if not value or key == "purchased_on":
        return True
    if key == "order_status":
        # 可以展示未退款或未知状态，批准、完成及到账仍须分别核实证据。
        return classify_refund_order_status(value) != "conflicting" or value.casefold() in {
            "签收",
            "已签收",
            "已付款",
            "已发货",
            "待审核",
            "处理中",
            "已取消",
            "待发货",
            "paid",
            "pending",
            "shipped",
            "delivered",
            "refund_denied",
            "not_refunded",
            "unknown",
            "退款已失败",
            "未退款",
            "已拒绝",
        }
    if key == "item_summary" and _PRODUCT.fullmatch(value):
        return True
    return bool(_CODE.fullmatch(value) and (len(value) == 1 or any(c.isdigit() for c in value)))


def _label(value: str) -> str:
    return redact_outbound_text(value)[0].strip().removesuffix(" [email]")


def _approved(sentence: str) -> bool:
    if sentence.casefold() in _STATUS or is_privacy_warning(sentence):
        return True
    if amount_purpose(sentence) is StatementPurpose.REFUSAL:
        return True
    if sentence in _RETURN_TERMS or sentence in _APPLICATION or sentence in _PAYMENT:
        return True
    return all(POLICY_VALUE.fullmatch(part.strip()) for part in re.split("[，,]", sentence))


def outbound_rejection(
    body: str,
    claims: Sequence[CitationClaim],
    rules: Sequence[KnowledgeRule],
    fields: Sequence[tuple[str, str]] = (),
) -> str | None:
    """引用与承诺通过后，逐字段检查；部分引文不能替代完整条件。"""
    values = [body, *(value for _, value in fields)]
    for claim in claims:
        values.extend((claim.source, claim.section))
    if any(not audit_service_privacy(v, is_outbound_reply=True).compliant for v in values):
        return "privacy_violation"
    if any(not order_field_allowed(k, v) for k, v in fields):
        return "unsupported_draft"
    for claim in claims:
        if not _SOURCE.fullmatch(_label(claim.source)) or not _SECTION.fullmatch(
            _label(claim.section)
        ):
            return "unsupported_draft"
        if not any(
            (r.source, r.section) == (claim.source, claim.section)
            and r.text.strip().rstrip("。") == claim.claim_text.strip().rstrip("。")
            for r in rules
        ):
            return "unsupported_draft"
    for sentence in re.split(r"[。；;\n]", _label(body)):
        if sentence.strip() and not _approved(sentence.strip()):
            return "unsupported_draft"
    return None


@dataclass(frozen=True)
class CustomerDraftPlan:
    """先审可变字段和正文，只有通过核验后才把订单、来源和固定提示拼入回复。"""

    summary: str
    topic: str
    body: str
    claims: tuple[CitationClaim, ...]
    path: str
    review_fields: tuple[str, ...]

    def check(
        self,
        *,
        order_status: str,
        has_refund_receipt: bool,
        rules: Sequence[KnowledgeRule],
        customer_request: str,
    ) -> CommitmentCheckResult:
        # 订单字段、引文和来源各自接受核验，不能串联成虚构的“退款 + 订单数字”。
        sources = (value for claim in self.claims for value in (claim.source, claim.section))
        checks = [
            check_commitment_boundary(
                part,
                order_status=order_status,
                has_refund_receipt=has_refund_receipt,
                applicable_rules=rules,
                customer_request=customer_request if idx == 0 else "",
            )
            for idx, part in enumerate((self.body, *self.review_fields, *sources))
        ]
        for check in checks:
            if not check.compliant:
                return check
        return checks[0]

    def render(self) -> str:
        sources = "；".join(dict.fromkeys(f"{c.source}/{c.section}" for c in self.claims))
        statement = self.body
        if statement and not statement.endswith(("。", "！", "？")):
            statement += "。"
        fields = (self.summary, self.topic, statement, f"来源：{sources}", self.path)
        return redact_outbound_text("\n".join(part for part in fields if part))[0]
