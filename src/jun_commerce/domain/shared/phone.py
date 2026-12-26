"""离线电话识别。在等长视图中判断边界，按原文位置替换。"""

from __future__ import annotations

import re

from .numbering_plan import InternationalNumberCheck as InternationalNumberCheck
from .numbering_plan import possible_number
from .numeric_spans import (
    NumericSpan,
    extension_end,
    field_boundaries,
    numeric_runs,
    standalone_number,
)

_INDEPENDENT = re.compile(r"(?<![\d+()])(?<!\d[.-])")
_END = re.compile(r"(?![A-Za-z0-9_]|[.-]\d|\s*/\s*\d)")
_CONTINUATION = re.compile(r"\d\s*/\s*$|(?<!\d)(?:\+|00)\d{1,3}(?:[ .-]\d{1,4})?\s+$")
_GAP = re.compile(r"[ \t\u00a0\u202f/]+")


def _select_phones(view: str, spans: list[NumericSpan]) -> list[NumericSpan]:
    """从右向左解析相邻号码。同起点优先保留更多完整号码，其次覆盖最远尾组。"""
    best: dict[int, tuple[int, int]] = {}
    for start, end in reversed(spans):
        if not _INDEPENDENT.match(view, start) and not standalone_number(view, start, end):
            continue
        gap = _GAP.match(view, end)
        following = best.get(gap.end()) if gap else None
        if not following and not _END.match(view, end):
            continue
        score = (1 + following[0] if following else 1, end)
        if start not in best or best[start] < score:
            best[start] = score
    chosen: list[NumericSpan] = []
    cursor = 0
    for start in reversed(best):
        if start < cursor:
            continue
        # 未标注的数字与斜线可能属于同一标识，不能局部截取。
        if view[start].isdigit() and _CONTINUATION.search(view, max(cursor, start - 32), start):
            continue
        cursor = best[start][1]
        chosen.append(NumericSpan(start, cursor))
    return chosen


def phone_spans(
    text: str,
    *,
    international_check: InternationalNumberCheck | None = None,
    recognition_only: bool = False,
) -> tuple[list[NumericSpan], bool]:
    """先选出独立号码，再检查交叠候选是否只被部分覆盖。不能遗留局部号码。"""
    view, spans = field_boundaries(
        text,
        lambda value: possible_number(value, international_check),
        recognition_only=recognition_only,
    )
    # 所有候选都必须带上自己的分机，包括后面因交叠未能单独选中的号码。
    # 先保留全部候选起点，分机不得占用下一部电话的区号。
    starts = {s.start for s in spans}
    spans = [NumericSpan(s.start, extension_end(view, s.end, starts)) for s in spans]
    chosen = _select_phones(view, spans)
    if not chosen:
        return [], False
    # 只使用已经独立划界的业务字段作为分隔。每个数字串都要核对
    # 选中号码是否覆盖其全部数字，即使另一个候选从未被识别出来。
    protected: list[NumericSpan] = []
    uncertain = False
    index = 0
    for left, right in numeric_runs(view):
        first = index
        while index < len(chosen) and chosen[index].start < right:
            right = max(right, chosen[index].end)
            index += 1
        if first == index:
            continue
        hits = chosen[first:index]
        covered = sum(sum(c.isdecimal() for c in view[start:end]) for start, end in hits)
        if covered < sum(c.isdecimal() for c in view[left:right]):
            protected.append(NumericSpan(min(left, hits[0].start), right))
            uncertain = True
        else:
            protected.extend(hits)
    return protected, uncertain
