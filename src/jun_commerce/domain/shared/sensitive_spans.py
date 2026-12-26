"""在原始偏移上归并敏感区间。不同识别器之间不传递已替换的字符串。"""

from __future__ import annotations

import re
from typing import NamedTuple

from .numeric_spans import card_view, isolated_identifier, uncertain_spans
from .phone import InternationalNumberCheck, phone_spans
from .text import LONG_NUMBER

_PII: tuple[tuple[str, re.Pattern[str] | None], ...] = (
    ("email", re.compile(r"(?<![\w.+%-])[\w.+%-]+@[\w-]+(?:\.[\w-]+)+", re.ASCII)),
    ("phone", None),
    ("id_card", re.compile(r"(?<!\d)\d{6}(?:19|20)\d{9}[\dXx](?!\d)|(?<!\d)\d{15}(?!\d)")),
    (
        "bank_card",
        re.compile(
            r"(?<!\d)(?:\d{13,19}|"
            r"\d{4}(?:[ -]\d{4}){2}[ -]\d{1,4}(?:[ -]\d{3})?"
            r"|\d{4}[ -]\d{6}[ -]\d{5})(?!\d)"
        ),
    ),
    ("ssn", re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")),
    (
        "address",
        re.compile(
            r"[\u4e00-\u9fff]{1,40}(?:路|街|道|巷|弄|小区|村)\s*\d+\s*(?:号|栋|幢|室)"
            r"(?:\s*\d+\s*(?:单元|栋|幢|楼|层|室|号))*"
            r"|\b\d+\s+(?:[A-Za-z]+\s+){1,5}(?:Street|St|Road|Rd|Ave|Avenue|Lane|Ln|Blvd)\b"
            r"(?:[ ,]+(?:Apt\.?|Unit|#)\s*\w+)?",
            re.I,
        ),
    ),
)


class _Region(NamedTuple):
    start: int
    end: int
    kind: str


_PRIORITY = {name: index for index, (name, _) in enumerate(_PII)}
_PRIORITY["private_number"] = len(_PRIORITY)


def _merge(regions: list[_Region]) -> tuple[list[_Region], bool]:
    merged: list[_Region] = []
    ambiguous = False
    for current in sorted(regions, key=lambda r: (r.start, -r.end, _PRIORITY[r.kind])):
        if not merged or current.start >= merged[-1].end:
            merged.append(current)
            continue
        previous = merged[-1]
        if previous.end >= current.end:
            continue
        # 部分相交时，单个分类不足以授权余下的字符。并集只产生一个遮罩。
        merged[-1] = _Region(previous.start, current.end, "private_number")
        ambiguous = True
    return merged, ambiguous


def project_sensitive_text(
    text: str,
    *,
    international_check: InternationalNumberCheck | None = None,
    recognition_only: bool = False,
    log_mask: str | None = None,
    address_pattern: re.Pattern[str] | None = None,
) -> tuple[str, tuple[str, ...], bool]:
    phones, overlap = phone_spans(
        text, international_check=international_check, recognition_only=recognition_only
    )
    regions = [_Region(start, end, "phone") for start, end in phones]
    # 确认的电话在等长视图上占位，身份证号、卡号和 SSN 不得截断它。
    # 歧义号码与其他模式仍按相同原文偏移独立识别，最终统一投影。
    view = list(text)
    for start, end in phones:
        view[start:end] = "|" * (end - start)
    unclaimed = "".join(view)
    numbers = card_view(unclaimed)
    if address_pattern is not None:
        regions.extend(_Region(*m.span(), "address") for m in address_pattern.finditer(text))
    for name, pattern in _PII:
        if pattern is None:
            continue
        source = text if name in ("email", "address", "ssn") else numbers
        for match in pattern.finditer(source):
            regions.append(_Region(*match.span(), name))
    if not recognition_only:
        regions.extend(
            _Region(*m.span(), "private_number") for m in LONG_NUMBER.finditer(unclaimed)
        )
    # 兼容识别接口不单独标记未识别数字，但已识别的片段也不可拆开输出。
    ordered = sorted(regions) if recognition_only else []
    i = 0
    for start, end in uncertain_spans(unclaimed):
        if recognition_only:
            while i < len(ordered) and ordered[i].end <= start:
                i += 1
            if i == len(ordered) or ordered[i].start >= end:
                continue
        regions.append(_Region(start, end, "private_number"))
    resolved, partial = _merge(regions)
    # 所有出口先做完整区间合并。只在日志中保留孤立、无关联的无效编号。
    # 多个区间、交叉覆盖和已识别的联系方式均不允许使用该兼容规则。
    if log_mask and not partial and not overlap and len(resolved) == 1:
        region = resolved[0]
        if region.kind == "private_number" and isolated_identifier(
            text, region.start, region.end, other_matches=len(regions) > 1
        ):
            return text, (), False
    parts: list[str] = []
    detected = set()
    cursor = 0
    for start, end, name in resolved:
        detected.add(name)
        parts.extend((text[cursor:start], log_mask or f"[{name}]"))
        cursor = end
    projected = "".join((*parts, text[cursor:]))
    uncertain = (
        partial
        or overlap
        or any(
            r.kind == "private_number" and not LONG_NUMBER.fullmatch(text, r.start, r.end)
            for r in resolved
        )
    )
    return projected, tuple(sorted(detected, key=_PRIORITY.__getitem__)), uncertain


def protect_log_text(
    text: str,
    mask: str,
    *,
    international_check: InternationalNumberCheck,
    address_pattern: re.Pattern[str] | None = None,
) -> str:
    return project_sensitive_text(
        text,
        international_check=international_check,
        log_mask=mask,
        address_pattern=address_pattern,
    )[0]
