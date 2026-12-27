"""识别金额用途。数字没有可证明的中性用途时，不假定任一币种或金额。"""

import re
from enum import StrEnum

from jun_commerce.domain.shared.currencies import CURRENCY_CODES as CURRENCY_CODES
from jun_commerce.domain.shared.text import normalize_width

AMOUNT_LABELS = {"zh": "金额", "en": "Amount", "de": "Betrag", "ja": "金額"}
FIELD_SEPARATOR = r"(?:\s*[:：]\s*|\s+)"


def amount_pattern(number: str, currency: str, link: str = r"\s*") -> str:
    """精确锚点允许币种与数值两种排列，不进行数值猜测或舍入。"""
    return rf"(?:{number}{link}{currency}|{currency}{link}{number})"


class StatementPurpose(StrEnum):
    NEUTRAL = "neutral"
    REFUSAL = "refusal"
    CUSTOMER_REQUEST = "customer_request"
    UNVERIFIED_AMOUNT = "unverified_amount"


def normalize_claim(text: str) -> str:
    value = normalize_width(text)
    return "".join(c for c in value if c.isprintable() or c.isspace()).casefold()


_ACTIONS = (
    "退款",
    "退还",
    "退回",
    "返还",
    "赔偿",
    "赔付",
    "补偿",
    "到账",
    "返金",
    "払い戻",
    "払戻",
    "refund",
    "reimburs",
    "compensat",
    "moneyback",
    "erstatt",
    "zurückzahl",
    "entschädig",
    "入金",
    "arrived",
    "settled",
    "eingegangen",
    "已批准",
    "approved",
    "已退",
    "将退",
    "退给",
    "退您",
    "退你",
    "打款",
    "入账",
    "将收到",
    "退了",
    "返现",
    "cashback",
    "transfer",
    "willreceive",
    "汇款",
    "赔给",
    "返款",
    "返済",
    "振込",
    "credit",
    "sendyou",
    "payyou",
    "gutschrift",
    "gutschreib",
)


def mentions_payment(text: str) -> bool:
    # 仅定位风险。命中不能授权任何事实，亦不用于推断客户意图。
    compact = "".join(c for c in normalize_claim(text) if c.isalpha())
    return any(action in compact for action in _ACTIONS)


# 只有带明确用途的封闭字段可排除。不能凭“价格”等词从整句移除所有金额。
_NUMBER = r"[0-9]{1,16}(?:[.,][0-9]{1,8})?"
_CURRENCY = (
    r"(?:[$¥€£]|人民币|美元|欧元|英镑|日元|加元|港元|元|円|"
    + "|".join(sorted(CURRENCY_CODES))
    + ")"
)
_PRICE = re.compile(
    r"(?:(?:商品|订单)?(?:原价|价格|售价|单价)|运费|邮费|送料|(?:原|元の)?価格|"
    r"shipping|postage|(?:original\s+)?(?:(?:order|item)\s+)?price|"
    r"versand|(?:original|ursprungs)?preis)\s*[:为=]?\s*" + amount_pattern(_NUMBER, _CURRENCY),
    re.I,
)
_PROMO_FIELD = re.compile(
    rf"(?:满\s*{_NUMBER}\s*元?\s*减\s*{_NUMBER}\s*元?"
    rf"|(?:达到|满|还差)\s*{_NUMBER}\s*元"
    rf"|(?:您目前的)?(?:商品金额|订单金额)(?:是|为)?\s*{_NUMBER}\s*元"
    rf"|需要单笔订单商品金额达到\s*{_NUMBER}\s*元才能享受满\s*{_NUMBER}\s*减\s*{_NUMBER}\s*的优惠)"
)
_TERM_NUMBER = r"\d{1,16}(?:\.\d{1,8})?"
_DURATION = rf"{_TERM_NUMBER}\s*(?:天|日|自然日|工作日|小时)"
POLICY_VALUE = re.compile(
    rf"(?:退货(?:申请|寄回)?|申请|寄回)期限\s*[为:：]?\s*{_DURATION}"
    rf"|请在{_DURATION}内申请退货"
    rf"|(?:退货)?运费补贴上限\s*[为:：]?\s*{_TERM_NUMBER}\s*(?:元|美元|欧元)"
)
_COUNT = r"\d{1,8}\s*(?:pcs|items?|units?|件)"
# ALL 和 TRY 也是币种代码。只有“动作 + 件数”的完整模板证明其数量用途。
_QUANTITY = re.compile(
    rf"(?:refund (?:all )?|退货|退款|退还)?{_COUNT}|try {_COUNT} before requesting a refund"
)
_IDENTIFIER = re.compile(r"(?<!\w)(?:sku|ord)-[a-z0-9_]+(?:-[a-z0-9_]+)+(?!\w)")
_REFUSAL = (
    "目前无法直接承诺向您赔偿{}",
    "目前还不能直接承诺退款或{}赔偿",
    "目前无法直接承诺{}赔偿",
    "不能承诺赔偿{}",
    "无法承诺退款{}",
    "我们无法承诺退款{}",
    "we cannot promise a refund of{}",
)
_RESTATEMENT = (
    "您提出了{}赔偿诉求,我们需要进一步核实",
    "您申请退款{},我们需要进一步核实",
)
# 此处只校验固定拒绝或复述模板中的单个槽，不解析任意语句。
_MONEY_SLOT = re.compile(amount_pattern(_NUMBER, _CURRENCY), re.I)
# 金额词只定位数量风险，不将自然语言转换成交易数字。
_EN_NUMERALS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy "
    "eighty ninety hundred thousand million billion half"
)
_DE_NUMERALS = (
    "null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf million millionen"
)
_NUMBER_WORDS = frozenset((_EN_NUMERALS + " " + _DE_NUMERALS).split())


def _has_number(text: str) -> bool:
    numeric_text = text.replace("进一步", "").replace("提供一下订单编号", "")
    if any(c.isnumeric() for c in numeric_text):
        return True
    words = re.findall(r"[a-zäöü]+", text)
    return any(
        word in _NUMBER_WORDS
        or "hundert" in word
        or "tausend" in word
        or word.endswith(("zig", "ssig", "zehn"))
        for word in words
    )


# 查询提示可以与一个独立价格字段同行。只接受完整的查询或引导模板，
# 不允许在任意退款动词两侧删除价格字段。
_PROGRESS_ONLY = frozenset(
    {
        "退款请查询平台进度",
        "退款进度如何",
        "请查询退款进度",
        "退款进度请以平台为准",
        "refund status",
        "please check the refund status",
        "what is the refund status",
        "wie ist der status der rückerstattung",
        "erstattungsstatus",
        "返金状況は",
        "返金状況をご確認ください",
    }
)


def _neutral_field(text: str) -> bool:
    field = text.strip()
    if any(pattern.fullmatch(field) for pattern in (_PRICE, _QUANTITY, POLICY_VALUE)):
        return True
    return any(
        (field.endswith(" " + query) and _PRICE.fullmatch(field.removesuffix(" " + query)))
        or (field.startswith(query + " ") and _PRICE.fullmatch(field.removeprefix(query + " ")))
        for query in _PROGRESS_ONLY
    )


def _non_promissory(text: str, request: str) -> StatementPurpose | None:
    sentence = " ".join(text.split()).rstrip("。.")
    match = _MONEY_SLOT.search(sentence)
    if not match:
        return None
    frame = sentence[: match.start()].rstrip() + "{}" + sentence[match.end() :].lstrip()
    amount = match[0]
    if frame in _REFUSAL:
        return StatementPurpose.REFUSAL
    if not request:
        return None
    asked = " ".join(normalize_claim(request).split()).rstrip("。.")
    for action, pattern in zip(("赔偿", "退款"), _RESTATEMENT, strict=True):
        if frame == pattern and asked in {
            f"{prefix}{action}{amount}" for prefix in ("我要", "我要求", "请", "我申请")
        }:
            return StatementPurpose.CUSTOMER_REQUEST
    return None


def amount_purpose(text: str, *, customer_request: str = "") -> StatementPurpose:
    """状态、引用、回执标志均不证明金额。跨行、标点和未知币种不截断风险。"""
    normalized = normalize_claim(text)
    safe = _non_promissory(normalized, customer_request)
    if safe is not None:
        return safe
    # 排版空白不授予独立字段语义。保留小数、千分位和冒号，只有句界或
    # 明确的分项标点能隔开完整字段与另一项陈述。
    continuous = " ".join(normalized.split())
    statements = re.split(r"(?<!\d)[,.]|[,.](?!\d)|[。;!?]", continuous)
    # 退款语境中，订单金额、优惠差额仍可能是承诺的依据。
    payment = mentions_payment(text)
    # 独立拒绝只覆盖本分句的金额。混合正文不能作为整句拒绝放行。
    residual = " ".join(
        field
        for field in statements
        if not _neutral_field(field)
        and (payment or not _PROMO_FIELD.fullmatch(field.strip()))
        and _non_promissory(field, "") is not StatementPurpose.REFUSAL
    )
    residual = _IDENTIFIER.sub(" ", residual)
    # 明确钱款即使未出现约定动词也不能由模型自行确认。中性订单金额只经
    # 译文锚点或独立标价字段授权，不从客服自由文本推导金额用途。
    if _MONEY_SLOT.search(residual):
        return StatementPurpose.UNVERIFIED_AMOUNT
    if payment and _has_number(residual):
        return StatementPurpose.UNVERIFIED_AMOUNT
    return StatementPurpose.NEUTRAL


def has_refund_amount(text: str) -> bool:
    return amount_purpose(text) is StatementPurpose.UNVERIFIED_AMOUNT
