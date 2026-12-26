"""数字串在原文中的半开区间。候选成对保留，字段解析不改动原文。"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable
from typing import NamedTuple

from .currencies import CURRENCY_CODES
from .numbering_plan import MAX_DIAL_DIGITS, MIN_DIAL_DIGITS, possible_number
from .text import LONG_NUMBER, normalize_width


class NumericSpan(NamedTuple):
    start: int
    end: int


# 拨号视图保留原文长度。兼容复制到消息中的破折号、日文长音线、
# 减号、分数斜线和括号。所有号码判定和未定界区间共用该视图。
_DIAL_SYMBOLS = str.maketrans(
    {
        **dict.fromkeys("‐‑‒–—―−﹘﹣ーｰ─━‾⁃⁻₋⸺⸻֊﹏⁓∼～〜~〰", "-"),
        **dict.fromkeys("［[【〔〈「", "("),
        **dict.fromkeys("］]】〕〉」", ")"),
        **dict.fromkeys("・･·•、‧∙⋅", "."),
        **dict.fromkeys("⁄∕╱⧸\\", "/"),
    }
)


def _digit_char(c: str) -> str:
    if c.isascii() and c.isprintable():
        return c
    if c.isdecimal():
        return str(int(c))
    # 包括排版软连字符、方向控制符和零宽字符。
    if not c.isprintable() or c.isspace():
        return " "
    return c


def _number_view(text: str) -> str:
    view = normalize_width(text).translate(_DIAL_SYMBOLS)
    if not view.isascii() or not view.isprintable():
        view = "".join(map(_digit_char, view))
    # 仅在数字之间解释分隔符，保留标签如 order_id。
    return re.sub(r"(?<=\d)[_*|](?=\d)", "-", view)


# 日期与字段划界要看到每个数字组，不能因为前一组以数字或括号结尾
# 就漏掉后方的真实区号。是否能独立选为一部电话由选择阶段判断。
_START = re.compile(r"[+(]\d|(?<![\d+(])\d")
_NEXT = re.compile(r"[)\s./(-]*(\d{1,19})(?!\d)")
# 先隔离无歧义的标识、日期与受其他脱敏规则保护的数字。
# 编号白名单只接受完整的、有限的原始标记。禁止用标准化后的连接符
# 扩张业务字段，尤其不能把编号之后的电话和分机归入编号。
_BUSINESS_ID = re.compile(
    r"(?<![a-z0-9_.+])(?:po-(?:19|20)[0-9]{2}-[0-9]{4}"
    r"|(?:sku|ord)[/-](?P<value>[0-9]{3,5}-[0-9]{7,8}|[0-9]{4,19}|[a-z][a-z0-9]{0,15}))"
    r"(?![a-z0-9])",
    re.I | re.ASCII,
)
_LONG_FIELD = re.compile(rf"{LONG_NUMBER.pattern}|(?<![A-Za-z0-9_.+-])(?!00|86)\d{{13,19}}(?!\d)")
_GROUPED_CARD = re.compile(r"(?<![A-Za-z0-9_.+-])\d{4}(?:[ -]\d{4}){3}(?!\d|[ -]\d{4}(?!\d))")
_DATE = re.compile(r"(?<![A-Za-z0-9_.+-])(?:19|20)\d{2}[-/.]\d{2}[-/.]\d{2}(?!\d)")
# 分机是拨号字段。把转接前缀、分机标记和编号限定词分开，
# 相同的组合用于完整号码、未定界数字以及分机后的其他联系号码。
_TRANSFER = r"[转轉](?:接)?(?:至|到)?"
_EXTENSION_LABEL = (
    r"分\s*[机機]|(?:電話)?[内內][線线]|"
    r"e?xt(?:n|ensi[oó]\u0301?n?)?|int|durchwahl|nebenstelle|dw|доб|anexo|x|#"
)
_EXTENSION_QUALIFIER = r"(?:[号號][码碼]?|番号|no\.?|nr\.?|number)"
_EXTENSION = re.compile(
    rf"[\s,;./-]*(?P<bracket>\(\s*)?"
    rf"(?:{_TRANSFER}(?:[\s:.(#-]{{0,16}}(?:{_EXTENSION_LABEL}))?|{_EXTENSION_LABEL})"
    rf"[\s.:=#,()/\-]{{0,16}}(?:{_EXTENSION_QUALIFIER}[\s.:=#,()/\-]{{0,16}})?"
    rf"(?P<digits>\d+)",
    re.I,
)
_EXTENSION_PART = re.compile(r"[\s./-]+(\d+)")
# 拨号暂停后的一组短数字仅在已有号码后成立，不能把金额千分位
# 或后面独立的联系方式当分机。
_DIAL_PAUSE = re.compile(r"\s*(?:[,;]\s*)+(?P<digits>\d+)")
_SEPARATE_ID = re.compile(r"\d{3}-\d{2}-\d{4}(?!\d)")
_NORTH_AMERICAN_NUMBER = re.compile(
    r"(?:(?:\+|00)1[ ./-]*\(?[2-9]\d{2}\)?[ ./-]*[2-9]\d{2}[ ./-]+"
    r"|\([2-9]\d{2}\)[ .-]*[2-9]\d{2}[ .-]+"
    r"|[2-9]\d{2}([ .-])[2-9]\d{2}\1)\d{4}"
)
_CURRENCY = rf"(?:[$¥€£]|(?<![a-z])(?:{'|'.join(sorted(CURRENCY_CODES))})(?![a-z]))"
_VALUE = r"(?P<value>\d{1,12}(?:\.\d{1,4})?)(?!\d|\.\d)"
_LABEL = (
    r"(?:数量|個数|价格|金额|金額|(?:订单|单)(?:编号|号)|注文番号|"
    r"(?<![a-z])(?:qty|quantity|menge|price|betrag|bestellnummer|"
    r"order(?:[ _-]?(?:id|number|no\.?))?)(?![a-z]))"
)
_TOKEN = re.compile(rf"{_LABEL}|{_CURRENCY}", re.I)
_PREFIX_FIELD = re.compile(rf"(?:{_LABEL}\s*[:=#]?|{_CURRENCY})\s*{_VALUE}", re.I)
_SUFFIX_FIELD = re.compile(
    rf"(?<![A-Za-z0-9_.+-]){_VALUE}\s*(?P<unit>{_CURRENCY}|[件个個台套盒箱支只瓶条双份块米克元円年月日]|"
    r"(?:kg|g|ml|pcs|units?|items?|stück)(?![a-z]))",
    re.I,
)
_SEPARATOR = re.compile(r"[\s/]*")
_ID_SEPARATOR = re.compile(r"[\s/.-]*")


def standalone_number(view: str, start: int, end: int) -> bool:
    """紧接前一数字字段时，须有独立拨号前缀、括号、完整数字组或明确分组。"""
    return (
        view[start] in "01+("
        or view[start:end].isdecimal()
        or _NORTH_AMERICAN_NUMBER.fullmatch(view, start, end) is not None
    )


def _extension(view: str, end: int, *, dial: bool) -> re.Match[str] | None:
    marker = _EXTENSION.match(view, end)
    if marker or not dial:
        return marker
    pause = _DIAL_PAUSE.match(view, end)
    if not pause:
        return None
    start = pause.start("digits")
    if any(
        pattern.match(view, start)
        for pattern in (_SUFFIX_FIELD, _GROUPED_CARD, _DATE, _SEPARATE_ID)
    ):
        return None
    return pause


def extension_end(view: str, end: int, starts: set[int] | None = None) -> int:
    extension = _extension(view, end, dial=starts is not None)
    if extension is None:
        return end
    if extension.re is _DIAL_PAUSE and starts and extension.start("digits") in starts:
        return end
    cursor = extension.end()
    # 分机也可能分组书写。后接的独立日期或带单位的数量不属于分机。
    while part := _EXTENSION_PART.match(view, cursor):
        pos = part.start(1)
        if (starts and pos in starts) or _DATE.match(view, pos) or _SUFFIX_FIELD.match(view, pos):
            break
        cursor = part.end()
    if extension.groupdict().get("bracket") and view.startswith(")", cursor):
        cursor += 1
    return cursor


def _candidates(view: str, possible: Callable[[str], bool], raw: str) -> list[NumericSpan]:
    # 在完整的数字组边界校验，不在长数字中间截断。限定每个起点扫描的组数。
    found: list[NumericSpan] = []
    regional: list[NumericSpan] = []
    occupied = bytearray(len(view))
    for match in _START.finditer(view):
        start = match.start()
        pos = start + int(view[start] == "+")
        digits = 0
        while group := _NEXT.match(view, pos):
            digits += len(group[1])
            if digits > MAX_DIAL_DIGITS:
                break
            pos = group.end()
            if digits < MIN_DIAL_DIGITS:
                continue
            if possible(view[start:pos]):
                found.append(NumericSpan(start, pos))
                occupied[start:pos] = b"\x01" * (pos - start)
            elif possible_number(view[start:pos], regional=True):
                regional.append(NumericSpan(start, pos))
    # 地区特有的长短号可补充未占用区间，不能切断原有的完整号码。
    # 交叠部分由后续的整段覆盖校验裁决。
    if regional:
        for s in regional:
            gap = _SEPARATOR.match(view, s.end)
            if gap and view.startswith("!", gap.end()):
                # 短号可能只是一段与分组卡号重叠的长号，留给整段保护。
                continue
            independent_unit = gap and _SUFFIX_FIELD.match(raw, gap.end())
            # 前导零也可能是用户号的一部分，不能把它单独切作价格。
            # 显式国家码后面的用户号也可能被单独认成另一地区的号码。
            international = view.startswith(("+", "00"), s.start) and not occupied[s.start]
            if (
                international
                or not any(occupied[s.start : s.end])
                or (independent_unit and not independent_unit["value"].startswith("0"))
            ):
                found.append(s)
        found.sort()
    return found


def _barrier(match: re.Match[str]) -> str:
    return "|" * len(match[0])


_DECIMAL_PRICE = re.compile(r"(?:0|[1-9]\d{0,5})\.\d{2}")
_UNIT = re.compile(_CURRENCY, re.I)


def _continues_number(view: str, start: int, end: int, *, separate_fields: bool = False) -> bool:
    """只核对跨过字段边界的号码。后方多出的数字不能撤销已有候选。"""
    pos = end
    digits = end - start
    while group := _NEXT.match(view, pos):
        pos = group.end()
        digits += len(group[1])
        if digits > MAX_DIAL_DIGITS:
            break
        if digits >= MIN_DIAL_DIGITS and (
            possible_number(view[start:pos], infer_country_code=not separate_fields)
            or possible_number(view[start:pos], regional=True)
        ):
            return True
    return False


def _independent_contact(view: str, end: int) -> bool:
    """标识后面存在独立的完整号码，不能仅凭余下位数推断。"""
    gap = _ID_SEPARATOR.match(view, end)
    if not gap:
        return False
    start = gap.end()
    pos = start
    digits = 0
    while group := _NEXT.match(view, pos):
        digits += len(group[1])
        if digits > MAX_DIAL_DIGITS:
            break
        pos = group.end()
        if (
            digits >= MIN_DIAL_DIGITS
            and standalone_number(view, start, pos)
            and (
                possible_number(view[start:pos]) or possible_number(view[start:pos], regional=True)
            )
        ):
            return True
    return False


def _identifier_view(text: str, *, cards: bool = False) -> str:
    """先检查标识符与电话的竞争边界，再在等长号码视图中保留业务字段。"""
    view = _number_view(text)
    chars = list(view)
    for marker in _BUSINESS_ID.finditer(text):
        start, end = marker.span()
        value = marker["value"] or ""
        if cards and re.search(r"\d{13,}", value):
            continue
        if _extension(view, end, dial=possible_number(value)) or _CONTACT_HINT.search(
            view, max(0, start - 32), start
        ):
            continue
        if value and value[0].isalpha() and re.search(r"\d{7,}", value):
            continue
        tail_match = re.search(r"\d+$", marker[0])
        if tail_match and "-" not in value:
            suffix = tail_match[0]
            # 纯数字编号、采购单的末组、字母编码后的数字也可能只是电话前段。
            if len(suffix) >= 3 and _continues_number(view, end - len(suffix), end):
                continue
        # 所有复合编号也要检查末组。若第二段可能是电话的第一组，
        # 只能保留前段，再把前段当成普通短编号重新验证。
        if "-" in value:
            first, last = value.split("-")
            # 两个独立完整的字段相邻时，不借用编号末组的首位数字
            # 作为隐含国家码。若不借用国家码也能跨界拨号，仍须保护。
            separate = possible_number(value) and _independent_contact(view, end)
            if possible_number(last, regional=True) or _continues_number(
                view, end - len(last), end, separate_fields=separate
            ):
                end -= len(last) + 1
                value = first
        if not value or (value.isdecimal() and len(value) < 9):
            tail = value or marker[0].rsplit("-", 1)[1]
            gap = _ID_SEPARATOR.match(view, end)
            following = _UNRESOLVED.match(view, gap.end()) if gap else None
            if following:
                digits = sum(c.isdecimal() for c in following[0])
                next_field = _SUFFIX_FIELD.match(view, following.start())
                date = _DATE.match(view, following.start())
                independent = (
                    (date and not tail.startswith("0"))
                    or (next_field and digits < 7)
                    or (not value and tail.startswith("000"))
                )
                if not independent and (
                    tail.startswith("0") or (digits < 9 and not _independent_contact(view, end))
                ):
                    continue
        chars[start:end] = "|" * (end - start)
    return "".join(chars)


def card_view(text: str) -> str:
    return _identifier_view(text, cards=True)


def _reserved_fields(text: str, *, reserve_cards: bool = True) -> str:
    """给显式标识及成对标价划界。单独一个币种标签不能抢占号码。"""
    source = _identifier_view(text)

    # 长用户号本身可与卡号等长。若前方有对应拨号前缀，保留整体
    # 供号码判断，避免先遮去尾号后独立泄露国家码和区号。
    def long_field(match: re.Match[str]) -> str:
        if len(match[0]) <= MAX_DIAL_DIGITS:
            left = max(0, match.start() - 32)
            for start in _START.finditer(source, left, match.start()):
                segment = source[start.start() : match.end()]
                if _UNRESOLVED.fullmatch(segment) and possible_number(segment, regional=True):
                    return match[0]
        return _barrier(match)

    view = _LONG_FIELD.sub(long_field, source)
    if reserve_cards:
        view = _GROUPED_CARD.sub(lambda m: "!" * len(m[0]), view)
    if "." not in view:
        return view
    chars = list(view)
    for left in _PREFIX_FIELD.finditer(view):
        if not _DECIMAL_PRICE.fullmatch(left["value"]) or not _UNIT.match(view, left.start()):
            continue
        gap = _SEPARATOR.match(view, left.end())
        if not gap or gap.end() == left.end():
            continue
        right = _SUFFIX_FIELD.match(view, gap.end())
        if right and _DECIMAL_PRICE.fullmatch(right["value"]) and _UNIT.fullmatch(right["unit"]):
            start, end = left.start("value"), right.end("value")
            chars[start:end] = "|" * (end - start)
    return "".join(chars)


def field_boundaries(
    text: str, possible: Callable[[str], bool], *, recognition_only: bool = False
) -> tuple[str, list[NumericSpan]]:
    """确定字段边界。只有保留完整电话候选才允许从交叠处切出短字段。"""
    raw = _reserved_fields(text)
    view = _TOKEN.sub(_barrier, raw)
    spans = _candidates(view, possible, raw)
    if not spans:
        return view, spans
    by_start: dict[int, list[NumericSpan]] = defaultdict(list)
    by_end: dict[int, list[NumericSpan]] = defaultdict(list)
    for span in spans:
        by_start[span.start].append(span)
        by_end[span.end].append(span)
    # 同一个货币符号可位于金额任意一侧，不能同时占用区号和尾号。
    suffixes = list(_SUFFIX_FIELD.finditer(raw))
    left_prices = {m.start("unit") for m in suffixes if m.end("value") not in by_end}
    claimed: set[int] = set()
    chars = list(view)
    labelled_starts = set()
    prefixes: list[tuple[int, int, int]] = []
    for field in _PREFIX_FIELD.finditer(raw):
        left, right = field.span("value")
        labelled_starts.add(left)
        # 业务字段只能整体切出。小数部分可能是另一号码的国际前缀，
        # 短编号也可能还有下一组。未证实其后的完整号码时不拆走前半段。
        decimal = view.find(".", left, right)
        if (
            decimal >= 0
            and not _DECIMAL_PRICE.fullmatch(field["value"])
            and any(s.end > right for s in by_start.get(decimal + 1, ()))
        ):
            continue
        after = _SEPARATOR.match(view, right)
        if not after:
            continue
        following = after.end()
        # 明确币种与小数位的价格后接完整日期时，不能把小数部分
        # 当作国际前缀。分机仍优先按联系信息处理。
        date_field = _DATE.match(view, following)
        price_date = (
            date_field
            and extension_end(view, date_field.end()) == date_field.end()
            and _UNIT.match(raw, field.start())
            and _DECIMAL_PRICE.fullmatch(field["value"])
        )
        if following not in by_start and _NEXT.match(view, right) and not price_date:
            continue
        if left in by_start:
            # 本字段自身若构成完整号码，不得只凭外部标签豁免。
            if any(span.end == right for span in by_start[left]):
                continue
            # 带标签的数量允许前置零。观察右边是否存在独立、完整的号码，
            # 不能把短数量后的区号当作本字段号码的一部分。
            if following not in by_start or field.start() in left_prices:
                continue
            # 能组成独立号码的国内区号或完整国际拨号前缀不能拆给前方标签。
            # 001 与两位国家码的前缀同样有效，002 等补零计数仍按字段判定。
            value = view[left:right]
            is_prefix = (
                value.startswith("0")
                and len(value) >= 3
                and (not value.startswith("00") or value == "001" or len(value) >= 4)
            )
            if is_prefix:
                if any(a.end == b.end for a in by_start[left] for b in by_start[following]):
                    continue
                # 第二个号码可能和第一个号码的后半段交叠。
                if any(
                    (gap := _SEPARATOR.match(view, part.end)) and gap.end() in by_start
                    for part in by_start[left]
                ):
                    continue
        if following in by_start:
            prefixes.append((left, right, following))
        claimed.add(field.start())
        chars[left:right] = "|" * (right - left)
    # 先确定显式业务字段，再看日期是否位于另一完整号码内部。已经与
    # 业务字段重叠的早期候选，不能再为另一号码的尾段提供日期豁免。
    # 已闭合的分机也可以在日期前结束。只有分机内部的非独立碎片
    # 与日期相交时才允许按完整分机划界。
    extension_stops = {stop for end in by_end if (stop := extension_end(view, end)) > end}
    for date in _DATE.finditer(raw):
        left, right = date.span()
        before = left
        while before and view[before - 1] in " \t/":
            before -= 1
        leading = [s for s in by_end.get(before, ()) if "|" not in chars[s.start : before]]
        covering = [
            s for s in by_end.get(right, ()) if s.start < left and "|" not in chars[s.start : right]
        ]
        # 只有明确的独立号码才能优先保留随后的日期。北美标准用户号的
        # 四位末组可能看似另一个区号。其余交叠交给投影阶段核对覆盖范围。
        # 分机证明前方数字仍可能属于号码。业务标签之后的短编号也不能
        # 与后方区号拼成另一条独立号码来为日期形尾号提供豁免。
        if extension_end(view, right) > right:
            continue
        separate = any(
            s.start not in labelled_starts
            # 无区号括号和国家码的 3-3-4 分组仅可用于格式识别。真正的出站
            # 判定需要排除另一种同样成立的解释，不能放出可能的尾号。
            and (recognition_only or view.startswith(("+", "00", "("), s.start))
            and _NORTH_AMERICAN_NUMBER.fullmatch(view, s.start, before)
            for s in leading
        )
        if (
            not covering
            or separate
            or (
                before in extension_stops
                and all(
                    s.start > 0
                    and view[s.start - 1] in ".-"
                    and not standalone_number(view, s.start, s.end)
                    for s in covering
                )
            )
            or (leading and all(view[s.start] not in "0+(" for s in covering))
        ):
            chars[left:right] = "|" * (right - left)
    for field in suffixes:
        if field.start("unit") in claimed:
            continue
        left, right = field.span("value")
        if extension_end(view, right) > right:
            continue
        before = left
        while before and view[before - 1] in " \t\u00a0\u202f/":
            before -= 1
        # 切出尾部字段须保留同一起点或更早起点的完整候选，避免尾号被部分截断。
        covering = [s for s in by_end.get(right, ()) if "|" not in chars[s.start : right]]
        if covering and not any(
            p.start <= s.start and "|" not in chars[p.start : before]
            for s in covering
            for p in by_end.get(before, ())
        ):
            continue
        chars[left : field.end()] = "|" * (field.end() - left)
    # 所有尾部业务字段都已划界。若右侧号码只能覆盖相邻数字的一部分，
    # 撤销前缀豁免，交由整段覆盖检查决定。完整的多个连续号码可分开保护。
    for left, right, following in prefixes:
        last = by_start[following][-1].end
        gap = _SEPARATOR.match(view, last)
        if gap and gap.end() in by_start:
            continue
        if any(
            other.end > last and "|" not in chars[other.start : other.end]
            for pos in range(following + 1, last)
            for other in by_start.get(pos, ())
        ):
            chars[left:right] = view[left:right]
    view = "".join(chars)
    return view, [s for s in spans if "|" not in view[s.start : s.end]]


# 出站阶段不把未分类的可疑数字认定为电话。对边界不清的整段保守遮盖，
# 避免只遮掉一个有效子串就将前缀或尾号带出。分隔符和数字组互斥。
_UNRESOLVED = re.compile(r"[+(]?\d+(?:[\s/().—–-]+\d+)*")
_CONTACT_HINT = re.compile(
    r"(?:电话|联系|手机|連絡先?|電話|tel(?:ephone|efon)?|phone|mobile|kontakt|call)[\s.:=-]*$",
    re.I,
)


def _dates_only(view: str, start: int, end: int) -> bool:
    """日期仅能独立占据字段，不能在未知号码的中间挖掉日期形状的子串。"""
    if not _DATE.search(view, start, end):
        return False
    # 仅剥离有完整单位的金额和数量，不能只因为前面有标签就剥离区号。
    residual = list(view[start:end])
    for date in _DATE.finditer(view, start, end):
        left, right = date.span()
        residual[left - start : right - start] = " " * (right - left)
    for pattern in (_PREFIX_FIELD, _SUFFIX_FIELD):
        for field in pattern.finditer(view, max(0, start - 24), min(len(view), end + 24)):
            left, right = field.span("value")
            if not start <= left < right <= end:
                continue
            if pattern is _PREFIX_FIELD and not _UNIT.match(view, field.start()):
                continue
            if field["value"].startswith("0") and not _DECIMAL_PRICE.fullmatch(field["value"]):
                continue
            residual[left - start : right - start] = " " * (right - left)
    return not any(c.isdecimal() for c in residual)


def numeric_runs(view: str) -> list[NumericSpan]:
    """不依赖候选起点或国家码的连续数字范围，用于核对投影的完整性。"""
    cursor = 0
    runs = []
    while match := _UNRESOLVED.search(view, cursor):
        cursor = match.end()
        # 覆盖检查不采用分机解析器的终点。每遇到分机标记，从它的
        # 第一位数字重新扫描整个相邻数字串，后面还可能有另一部电话。
        # 暂停拨号与主号使用相同的扫描下限。进入分机后不再
        # 依据首部的位数裁掉后续分机，重叠候选也必须覆盖到末尾。
        dial = sum(c.isdecimal() for c in match[0]) >= MIN_DIAL_DIGITS and not _DATE.fullmatch(
            match[0]
        )
        while extension := _extension(view, cursor, dial=dial):
            dial = True
            rest = _UNRESOLVED.match(view, extension.start("digits"))
            if rest is None:
                break
            cursor = rest.end()
            if extension.groupdict().get("bracket") and view.startswith(")", cursor):
                cursor += 1
        runs.append(NumericSpan(match.start(), cursor))
    return runs


def isolated_identifier(text: str, start: int, end: int, *, other_matches: bool) -> bool:
    """日志保留单个未归类编号及带加号、超出国际号码长度的连续编号。"""
    if _CONTACT_HINT.search(text, max(0, start - 32), start):
        return False
    value = text[start:end]
    if possible_number(value, regional=True) or possible_number(re.sub(r"[ -]", "", value)):
        return False
    if re.fullmatch(r"\+\d{16,19}", value):
        return True
    if other_matches or start or end != len(text):
        return False
    return (
        re.fullmatch(r"\+?\d+(?:[ -]\d+)*", value) is not None
        and sum(c.isdecimal() for c in value) <= 15
        and _DATE.search(value) is None
    )


def uncertain_spans(text: str) -> list[NumericSpan]:
    """所有投影按同一份规则识别未定界的数字，不能只留下其中一段。"""
    # 疑似卡号不能作为截断不明数字串的依据，待合并时再区分精确命中与交叠。
    view = _reserved_fields(text, reserve_cards=False)
    spans = []
    for start, end in numeric_runs(view):
        first = _UNRESOLVED.match(view, start)
        if first is not None and end > first.end():
            spans.append(NumericSpan(start, end))
            continue
        count = sum(c.isdecimal() for c in view[start:end])
        if count < MIN_DIAL_DIGITS:
            continue
        if count < 9 and any(
            possible_number(view[m.start() : end], regional=True)
            for m in _START.finditer(view, start, end)
        ):
            spans.append(NumericSpan(start, end))
            continue
        labelled = _CONTACT_HINT.search(view, max(0, start - 32), start)
        has_date = _DATE.search(view, start, end) is not None
        if has_date and not labelled and _dates_only(view, start, end):
            continue
        if not labelled and count < 9:
            continue
        spans.append(NumericSpan(start, end))
    return spans
