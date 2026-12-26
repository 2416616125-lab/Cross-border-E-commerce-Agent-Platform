"""供业务编号划界与电话选择共用的离线号码计划。"""

from __future__ import annotations

import re
from collections.abc import Callable

InternationalNumberCheck = Callable[[str], bool]

# 国家码与国内有效位数。段号尚未分配也可能是客户提交的联系方式。
_PLAN = {
    "44": re.compile(r"[1-9]\d{9}"),
    "49": re.compile(r"[1-9]\d{8,10}"),
    "81": re.compile(r"(?!10)[1-9]\d{8}|[5789]0\d{8}"),
    "86": re.compile(r"1[3-9]\d{9}|(?:10|2\d)\d{8}|[3-9]\d{9,10}"),
    "1": re.compile(r"[2-9]\d{9}"),
}


# 下限按包含国内长途前缀的最短座机计算。德国两位区号可以
# 接三位用户号。上限保留国际前缀、区号所在国家码及国内有效数字。
MIN_DIAL_DIGITS = 6
MAX_DIAL_DIGITS = 19
_REGIONAL = {
    "49": re.compile(r"(?:30|40|69|89)\d{3,13}|(?!900)[2-9]\d{5,14}"),
    "86": re.compile(r"(?:10|2\d)(?:1(?:00|23)\d\d|95\d{3,4})|[3-9]\d{6,8}"),
    "44": re.compile(r"[18]\d{8}"),
}


def possible_number(
    raw: str,
    international_check: InternationalNumberCheck | None = None,
    *,
    infer_country_code: bool = True,
    regional: bool = False,
) -> bool:
    groups = re.findall(r"\d+", raw)
    digits = "".join(groups)
    international = raw.startswith("+") or digits.startswith("00")
    if international or (digits.startswith("86") and len(digits) == 13):
        digits = digits.removeprefix("00")
        candidates = [
            (code, digits[len(code) :].removeprefix("0"))
            for code in _PLAN
            if digits.startswith(code)
        ]
        # 站点内保留未分配的合成号段。其他显式国际号交给离线适配器。
        if not regional and not candidates and not digits.startswith("0"):
            if international_check is not None:
                try:
                    return international_check("+" + digits)
                except Exception:
                    pass
            # 纯领域调用无法查询号码元数据，保守遮盖带国际前缀的疑似号码。
            return 9 <= len(digits) <= 15
    elif digits.startswith("0"):
        regions = ("86",) if digits.startswith("010") else ("86", "81", "49")
        candidates = [(code, digits[1:]) for code in regions]
    elif len(digits) == 11 and digits.startswith("1"):
        # 无国家码时保留业务编号的歧义约束，不能借用北美国家码重新解释。
        if len(groups[0]) == 3 and len(groups[-1]) == 5:
            return False
        candidates = [("86", digits)]
        if infer_country_code and len(groups[0]) != 3:
            candidates.append(("1", digits[1:]))
    else:
        candidates = [("1", digits)]
    if regional:
        return any(
            code in _REGIONAL and _REGIONAL[code].fullmatch(national)
            for code, national in candidates
        )
    return any(_PLAN[code].fullmatch(national) for code, national in candidates)
