from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta
from decimal import Decimal
from enum import Enum

from jun_commerce.domain.shared.control_plane import Role
from jun_commerce.domain.shared.evidence import Confidence, StopReason

from .knowledge_and_guards import (
    _matches_scope,
    _same_topic_and_scope,
    check_commitment_boundary,
    classify_refund_order_status,
    detect_unresolved_rule_conflicts,
    draft_matches_claims,
    is_refund_arrival_confirmed,
    is_refund_completion_confirmed,
    isolate_customer_message,
    triage_three_c_complaint,
    verify_citation_support,
)
from .models import (
    CitationClaim,
    CitationVerificationResult,
    CommitmentCheckResult,
    KnowledgeRule,
    ReturnRateResult,
    RuleConstraint,
    RuleStatus,
    SearchHit,
    SearchQuery,
    _integer,
    _required,
)
from .outbound_policy import CustomerDraftPlan, order_field_allowed, outbound_rejection
from .privacy import redact_outbound_text
from .returns_and_rma import compute_return_rate


class ReturnSliceDimension(str, Enum):  # noqa: UP042
    STYLE = "style"
    SIZE = "size"
    BATCH = "batch"
    REGION = "region"


@dataclass(frozen=True)
class ReturnDetailRecord:
    record_id: str
    sku: str
    style: str
    size: str
    batch: str
    region: str
    returned_qty: int
    reason_tag: str
    review_text: str = ""
    inspection_note: str = ""

    def __post_init__(self) -> None:
        _required(
            self.record_id,
            self.sku,
            self.style,
            self.size,
            self.batch,
            self.region,
            self.reason_tag,
        )
        _integer(self.returned_qty)


@dataclass(frozen=True)
class ReturnRootCauseSlice:
    dimension: ReturnSliceDimension
    slice_value: str
    return_rate: ReturnRateResult
    record_count: int
    reason_tags: tuple[str, ...]
    review_excerpts: tuple[str, ...]
    inspection_notes: tuple[str, ...]
    investigation_directions: tuple[str, ...]
    quality_defect_concluded: bool = False

    def __post_init__(self) -> None:
        rate = self.return_rate
        if (self.quality_defect_concluded or rate.quality_defect_concluded) and (
            rate.confidence is not Confidence.HIGH
            or rate.low_sample_warning
            or rate.return_rate is None
            or rate.fulfilled_qty is None
            or rate.fulfilled_qty <= 0
            or not any(note.strip() for note in self.inspection_notes)
        ):
            raise ValueError("履约样本或检验证据不足，不能认定质量问题")


@dataclass(frozen=True)
class ReviewEvidenceChain:
    record_id: str
    reason_tag: str
    review_excerpt: str
    inspection_note: str
    inferred_direction: str
    next_checks: tuple[str, ...]
    is_supplier_quality_verdict: bool = False

    def __post_init__(self) -> None:
        if self.is_supplier_quality_verdict is not False:
            raise ValueError("不能由单条差评判定供应商质量")


@dataclass(frozen=True)
class ReturnRootCauseReport:
    dimension: ReturnSliceDimension
    window_label: str
    slices: tuple[ReturnRootCauseSlice, ...]
    evidence_chains: tuple[ReviewEvidenceChain, ...]
    next_checks: tuple[str, ...]
    cautions: tuple[str, ...]


_CLUES = (
    (("偏小", "太紧", "small", "tight"), ("尺码表", "实测尺寸", "同尺码样本")),
    (("破损", "碎裂", "压坏", "damaged", "broken"), ("包装", "运输", "仓库检验", "批次")),
    (
        ("不能用", "无法使用", "不兼容", "无法开机", "unusable", "incompatible"),
        ("型号", "适配协议", "使用情境"),
    ),
)


def _chain(record: ReturnDetailRecord) -> ReviewEvidenceChain:
    text = "\n".join((record.review_text, record.inspection_note, record.reason_tag)).casefold()
    checks = tuple(
        item for words, items in _CLUES if any(w in text for w in words) for item in items
    )
    direction = (
        "核查" + "、".join(checks)
        if checks
        else "结合评论原文与仓检记录复核，不可仅凭主题标签下质量结论"
    )
    return ReviewEvidenceChain(
        record.record_id,
        record.reason_tag,
        record.review_text,
        record.inspection_note,
        direction,
        checks or ("评论原文", "仓检记录"),
    )


def analyze_return_root_cause(
    records: Sequence[ReturnDetailRecord],
    *,
    dimension: ReturnSliceDimension,
    fulfilled_by_slice: Mapping[str, int | None],
    window_label: str,
    min_fulfilled_sample: int = 30,
    observation_mature: bool = True,
) -> ReturnRootCauseReport:
    _required(window_label)
    _integer(min_fulfilled_sample, 1)
    groups: dict[str, list[ReturnDetailRecord]] = defaultdict(list)
    chains: dict[str, ReviewEvidenceChain] = {}
    for record in records:
        if record.record_id in chains:
            raise ValueError("重复 record_id")
        chains[record.record_id] = _chain(record)
        groups[getattr(record, dimension.value)].append(record)

    slices = []
    for value, rows in groups.items():
        rate = compute_return_rate(
            value,
            sum(r.returned_qty for r in rows),
            fulfilled_by_slice.get(value),
            window_label=window_label,
            min_fulfilled_sample=min_fulfilled_sample,
            observation_mature=observation_mature,
        )
        if not rate.fulfilled_qty:
            warning = "履约量未知，履约样本不足，退货率未知，不能据此认定质量问题"
            if rate.low_sample_warning:
                warning += "；" + rate.low_sample_warning
            rate = replace(rate, low_sample_warning=warning)
        slices.append(
            ReturnRootCauseSlice(
                dimension,
                value,
                rate,
                len(rows),
                tuple(dict.fromkeys(r.reason_tag for r in rows)),
                tuple(r.review_text for r in rows if r.review_text.strip()),
                tuple(r.inspection_note for r in rows if r.inspection_note.strip()),
                tuple(dict.fromkeys(chains[r.record_id].inferred_direction for r in rows)),
            )
        )
    return ReturnRootCauseReport(
        dimension,
        window_label,
        tuple(slices),
        tuple(chains.values()),
        tuple(dict.fromkeys(c for chain in chains.values() for c in chain.next_checks)),
        ("不能由单条差评直接归因整个供应商质量，也不将原因标签直接升格为质量结论",),
    )


@dataclass(frozen=True)
class RawKnowledgeDocument:
    doc_id: str
    source: str
    title: str
    section: str
    version: str
    status: RuleStatus | None
    effective_from: date | None
    effective_to: date | None
    region: str
    category: str
    allowed_roles: tuple[Role, ...]
    applicability_header: str
    body_paragraphs: tuple[str, ...]
    table_header: str = ""
    table_rows: tuple[str, ...] = ()
    footnotes: tuple[str, ...] = ()
    exceptions: tuple[str, ...] = ()
    protected_material: bool = False


@dataclass(frozen=True)
class KnowledgeChunk:
    chunk_id: str
    doc_id: str
    source: str
    title: str
    section: str
    version: str
    status: RuleStatus | None
    effective_from: date | None
    effective_to: date | None
    region: str
    category: str
    allowed_roles: tuple[Role, ...]
    text: str
    preserved_applicability: str
    preserved_table_header: str
    preserved_footnotes: tuple[str, ...]
    preserved_exceptions: tuple[str, ...]
    sha256: str


_MASK32 = 0xFFFFFFFF
# FIPS 180-4 §4.2.2 的 SHA-256 轮常量。
_SHA256_K = (
    0x428A2F98,
    0x71374491,
    0xB5C0FBCF,
    0xE9B5DBA5,
    0x3956C25B,
    0x59F111F1,
    0x923F82A4,
    0xAB1C5ED5,
    0xD807AA98,
    0x12835B01,
    0x243185BE,
    0x550C7DC3,
    0x72BE5D74,
    0x80DEB1FE,
    0x9BDC06A7,
    0xC19BF174,
    0xE49B69C1,
    0xEFBE4786,
    0x0FC19DC6,
    0x240CA1CC,
    0x2DE92C6F,
    0x4A7484AA,
    0x5CB0A9DC,
    0x76F988DA,
    0x983E5152,
    0xA831C66D,
    0xB00327C8,
    0xBF597FC7,
    0xC6E00BF3,
    0xD5A79147,
    0x06CA6351,
    0x14292967,
    0x27B70A85,
    0x2E1B2138,
    0x4D2C6DFC,
    0x53380D13,
    0x650A7354,
    0x766A0ABB,
    0x81C2C92E,
    0x92722C85,
    0xA2BFE8A1,
    0xA81A664B,
    0xC24B8B70,
    0xC76C51A3,
    0xD192E819,
    0xD6990624,
    0xF40E3585,
    0x106AA070,
    0x19A4C116,
    0x1E376C08,
    0x2748774C,
    0x34B0BCB5,
    0x391C0CB3,
    0x4ED8AA4A,
    0x5B9CCA4F,
    0x682E6FF3,
    0x748F82EE,
    0x78A5636F,
    0x84C87814,
    0x8CC70208,
    0x90BEFFFA,
    0xA4506CEB,
    0xBEF9A3F7,
    0xC67178F2,
)


def _rotr32(word: int, bits: int) -> int:
    return ((word >> bits) | (word << (32 - bits))) & _MASK32


def _sha256_hex(text: str) -> str:
    """按 FIPS 180-4 §5、§6.2 计算 UTF-8 切片正文的 SHA-256。"""
    data = bytearray(text, "utf-8")
    bit_length = len(data) * 8
    data.append(0x80)
    data.extend(bytes((56 - len(data)) % 64))
    data.extend(bit_length.to_bytes(8, "big"))
    state = [
        0x6A09E667,
        0xBB67AE85,
        0x3C6EF372,
        0xA54FF53A,
        0x510E527F,
        0x9B05688C,
        0x1F83D9AB,
        0x5BE0CD19,
    ]
    for start in range(0, len(data), 64):
        words = [int.from_bytes(data[i : i + 4], "big") for i in range(start, start + 64, 4)]
        for i in range(16, 64):
            x, y = words[i - 15], words[i - 2]
            s0 = _rotr32(x, 7) ^ _rotr32(x, 18) ^ (x >> 3)
            s1 = _rotr32(y, 17) ^ _rotr32(y, 19) ^ (y >> 10)
            words.append((words[i - 16] + s0 + words[i - 7] + s1) & _MASK32)

        a, b, c, d, e, f, g, h = state
        for i, constant in enumerate(_SHA256_K):
            sigma1 = _rotr32(e, 6) ^ _rotr32(e, 11) ^ _rotr32(e, 25)
            choose = (e & f) ^ (~e & g)
            t1 = h + sigma1 + choose + constant + words[i]
            sigma0 = _rotr32(a, 2) ^ _rotr32(a, 13) ^ _rotr32(a, 22)
            majority = (a & b) ^ (a & c) ^ (b & c)
            t2 = sigma0 + majority
            h, g, f, e = g, f, e, (d + t1) & _MASK32
            d, c, b, a = c, b, a, (t1 + t2) & _MASK32
        for i, word in enumerate((a, b, c, d, e, f, g, h)):
            state[i] = (state[i] + word) & _MASK32
    return "".join(f"{word:08x}" for word in state)


_THRESHOLD = re.compile(
    r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?"
    r"(?:[ \t]*(?:[a-zA-Z]+|[%％‰℃天日周月年元件次克米]|小时|分钟|公斤|厘米))?"
)


def _split_paragraph(paragraph: str, limit: int) -> list[str]:
    parts = []
    start = 0
    thresholds = _THRESHOLD.finditer(paragraph)
    threshold = next(thresholds, None)
    while start + limit < len(paragraph):
        end = start + limit
        while threshold and threshold.end() <= end:
            threshold = next(thresholds, None)
        if threshold and threshold.start() < end:
            # 单个阈值超过上限时独立成片，保留完整数值和单位。
            end = threshold.start() if threshold.start() > start else threshold.end()
        for index in range(end - 1, start - 1, -1):
            if paragraph[index] in "。！？；，、!?;,.":
                if paragraph[index] in ",." and paragraph[index + 1 : index + 2].isdigit():
                    continue
                end = index + 1
                break
        parts.append(paragraph[start:end])
        start = end
    if start < len(paragraph):
        parts.append(paragraph[start:])
    return parts


def chunk_knowledge_document(
    doc: RawKnowledgeDocument, *, max_body_chars: int = 400, target_role: Role | None = None
) -> tuple[KnowledgeChunk, ...]:
    _integer(max_body_chars, 1)
    if doc.protected_material or (
        target_role is not None
        and (not isinstance(target_role, Role) or target_role not in doc.allowed_roles)
    ):
        return ()
    _required(doc.applicability_header)
    if doc.table_rows:
        _required(doc.table_header)

    # 正文限长，表格行作为不可分割的单元，避免拆开阈值和条件。
    bodies: list[str] = []
    for paragraph in doc.body_paragraphs:
        if paragraph.strip():
            bodies.extend(_split_paragraph(paragraph, max_body_chars))
    bodies.extend(row for row in doc.table_rows if row.strip())
    chunks = []
    for index, body in enumerate(bodies):
        lines = (doc.applicability_header, doc.table_header, body, *doc.footnotes, *doc.exceptions)
        text = "\n".join(line for line in lines if line)
        chunks.append(
            KnowledgeChunk(
                f"{doc.doc_id}:{doc.version}:{index}",
                doc.doc_id,
                doc.source,
                doc.title,
                doc.section,
                doc.version,
                doc.status,
                doc.effective_from,
                doc.effective_to,
                doc.region,
                doc.category,
                doc.allowed_roles,
                text,
                doc.applicability_header,
                doc.table_header,
                doc.footnotes,
                doc.exceptions,
                _sha256_hex(text),
            )
        )
    return tuple(chunks)


class ConflictStepName(str, Enum):  # noqa: UP042
    REGION = "region"
    CATEGORY = "category"
    EFFECTIVE_PERIOD = "effective_period"
    VERSION_STATUS = "version_status"


@dataclass(frozen=True)
class ConflictResolutionStep:
    step: ConflictStepName
    eliminated_rule_ids: tuple[str, ...]
    kept_rule_ids: tuple[str, ...]
    note: str


@dataclass(frozen=True)
class RuleConflictResolution:
    resolved: bool
    stop_auto_suggestion: bool
    applicable_rules: tuple[KnowledgeRule, ...]
    steps: tuple[ConflictResolutionStep, ...]
    unresolved_conflicts: tuple[str, ...]
    conflict_sources: tuple[str, ...]
    summary: str


def _scope(value: str) -> str:
    normalized = value.strip().upper()
    return "*" if normalized == "ALL" else normalized


def _mixed(rules: Sequence[KnowledgeRule], field: str) -> bool:
    return len({_scope(getattr(r, field)) for r in rules} - {"*", ""}) > 1


def _version(value: str) -> tuple[int, ...]:
    parts = value.strip().lower().removeprefix("v").split(".")
    if not all(p.isascii() and p.isdecimal() and len(p) <= 18 for p in parts):
        return ()
    numbers = [int(p) for p in parts]
    while len(numbers) > 1 and numbers[-1] == 0:
        numbers.pop()
    return tuple(numbers)


def _source(rule: KnowledgeRule) -> str:
    return f"{rule.source}/{rule.section}/{rule.version}"


_LABELS = {
    "申请期限": "return_application",
    "寄回期限": "return_shipment",
    "退货期限": "return_general",
    "运费补贴上限": "return_shipping_subsidy",
}
_LABEL = re.compile(r"(申请期限|寄回期限|退货期限|运费补贴上限)\s*[为:：]?\s*$")
_QUANTITY = re.compile(
    r"(?<![\d.])(\d{1,16}(?:\.\d{1,8})?)\s*(工作日|自然日|小时|天|日|美元|欧元|元)"
)
_CURRENCY = {"元": "CNY", "美元": "USD", "欧元": "EUR"}
_Key = tuple[str, str]
_Values = dict[_Key, set[tuple[str, Decimal]]]


def _extract_constraints(text: str) -> tuple[tuple[RuleConstraint, int, int], ...]:
    result = []
    for match in _QUANTITY.finditer(text):
        number, unit = match.groups()
        label = _LABEL.search(text, 0, match.start())
        action = _LABELS[label[1]] if label else ""
        value = Decimal(number)
        if unit in _CURRENCY:
            if action != "return_shipping_subsidy":
                continue
            kind = "amount_cap"
            unit = _CURRENCY[unit]
        else:
            if text[match.end() :].lstrip().startswith("内申请退货"):
                action = "return_application"
            if not action or action == "return_shipping_subsidy":
                action = "return_general"
            kind = "deadline"
            if unit == "工作日":
                unit = "business_day"
            else:
                if unit != "小时":
                    value *= 24
                unit = "calendar_hour"
        fact = RuleConstraint(action, kind, value, unit, match[0])
        result.append((fact, match.start(), match.end()))
    return tuple(result)


def _supported(
    claim: RuleConstraint, text: str, facts: tuple[tuple[RuleConstraint, int, int], ...]
) -> bool:
    # 引用必须覆盖对应动作的完整数值和单位，不能截取较长数字的尾部。
    quote = claim.evidence_quote
    if quote not in text:
        return False
    for fact, start, end in facts:
        if (claim.action, claim.constraint_type, claim.unit, claim.normalized_value) != (
            fact.action,
            fact.constraint_type,
            fact.unit,
            fact.normalized_value,
        ):
            continue
        # 仅接受覆盖当前数值位置的引文，防止跨动作借用相同数字。
        if text.find(quote, max(0, end - len(quote)), start + len(quote)) >= 0:
            return True
    return False


def _values(facts: tuple[RuleConstraint, ...]) -> _Values:
    values: _Values = defaultdict(set)
    for fact in facts:
        values[fact.action, fact.constraint_type].add((fact.unit, fact.normalized_value))
    return values


def resolve_rule_conflicts(
    candidates: Sequence[KnowledgeRule],
    *,
    as_of: date,
    region: str | None = None,
    category: str | None = None,
) -> RuleConflictResolution:
    current = tuple(dict.fromkeys(candidates))
    steps: list[ConflictResolutionStep] = []

    def screen(step: ConflictStepName, accept: Callable[[KnowledgeRule], bool], note: str) -> None:
        nonlocal current
        kept = []
        eliminated = []
        for rule in current:
            if accept(rule):
                kept.append(rule)
            else:
                eliminated.append(rule.rule_id)
        current = tuple(kept)
        steps.append(
            ConflictResolutionStep(step, tuple(eliminated), tuple(r.rule_id for r in kept), note)
        )

    region = (region or "").strip()
    category = (category or "").strip()
    mixed_region = not region and _mixed(current, "region")
    screen(
        ConflictStepName.REGION,
        lambda r: bool(r.region.strip()) and (not region or _matches_scope(r.region, region)),
        "地区混用，需确认地区" if mixed_region else "核对地区与全局范围",
    )
    screen(
        ConflictStepName.CATEGORY,
        lambda r: (
            bool(r.category.strip()) and (not category or _matches_scope(r.category, category))
        ),
        "核对适用类目",
    )
    screen(
        ConflictStepName.EFFECTIVE_PERIOD,
        lambda r: (
            r.effective_from is not None
            and r.effective_to is not None
            and r.effective_from <= as_of <= r.effective_to
        ),
        "核对生效起止日（含边界）",
    )

    published = tuple(r for r in current if r.status is RuleStatus.PUBLISHED and not r.needs_review)
    problems: list[str] = []
    involved: dict[KnowledgeRule, None] = {}

    def flag(message: str, rules: Sequence[KnowledgeRule]) -> None:
        involved.update(dict.fromkeys(rules))
        problems.append(message + "：" + "；".join(f"{_source(r)} {r.text}" for r in rules))

    if not region and _mixed(published, "region"):
        flag("地区混用", published)
    if not category and _mixed(published, "category"):
        flag("类目混用", published)
    # 先检查所有有效版本，防止新版掩盖相反要求。
    for i, left in enumerate(published):
        for right in published[i + 1 :]:
            pair = (left, right)
            if left.rule_id == right.rule_id:
                flag("同一规则编号内容不一致", pair)
            elif conflicts := detect_unresolved_rule_conflicts(pair):
                flag(conflicts[0], pair)

    facts = {r: _extract_constraints(r.text) for r in published}
    values = {r: _values(tuple(fact for fact, _, _ in facts[r]) + r.constraints) for r in published}
    groups: dict[tuple[tuple[str, ...], _Key | None], list[KnowledgeRule]] = defaultdict(list)
    for rule in published:
        group_key = (
            rule.title.strip().casefold(),
            _scope(rule.region),
            _scope(rule.category),
            rule.source,
            rule.section,
        )
        # 章节内按正文或共同约束项裁决，独立切片不争用同一个最高版本。
        if not values[rule]:
            groups[(*group_key, rule.text.strip()), None].append(rule)
        for constraint in values[rule]:
            groups[group_key, constraint].append(rule)
    for left in published:
        for claim in left.constraints:
            if not _supported(claim, left.text, facts[left]):
                flag(f"约束依据不符 {claim.action}/{claim.constraint_type}", (left,))
        a = values[left]
        for (action, kind), items in a.items():
            if len(items) > 1:
                flag(f"条款内部冲突 {action}/{kind}", (left,))
    fully_superseded: set[KnowledgeRule] = set()
    superseded_constraints: dict[tuple[KnowledgeRule, _Key], KnowledgeRule] = {}
    for (_, group_constraint), group in groups.items():
        if len(group) < 2 or any(r in involved for r in group):
            continue
        versions = [_version(r.version) for r in group]
        if group_constraint is not None and len(set(versions)) == 1 and versions[0]:
            constraint = group_constraint
            if len({r.text.strip() for r in group}) == len(group) and all(
                values[r][constraint] == values[group[0]][constraint] for r in group
            ):
                continue
        highest = max(versions)
        if not all(versions) or versions.count(highest) != 1:
            flag("同条款缺少唯一明确的更高版本", group)
            continue
        latest = group[versions.index(highest)]
        for rule in group:
            if rule == latest:
                continue
            if group_constraint is None:
                fully_superseded.add(rule)
            else:
                superseded_constraints[rule, group_constraint] = latest

    active_values = {
        rule: {k: v for k, v in items.items() if (rule, k) not in superseded_constraints}
        for rule, items in values.items()
    }
    fully_superseded.update(r for r in published if values[r] and not active_values[r])
    accepted = set(published) - fully_superseded
    active = sorted(accepted, key=_source)
    for i, left in enumerate(active):
        a = active_values[left]
        if len(a) < len(values[left]):
            newer = dict.fromkeys(
                superseded_constraints[left, key] for key in values[left] if key not in a
            )
            flag("条款部分被新版替代，原文仍含过期约束，需人工复核", (left, *newer))
        for right in active[i + 1 :]:
            if not _same_topic_and_scope(left, right):
                continue
            b = active_values[right]
            for key in sorted(a.keys() & b.keys()):
                if len(a[key]) == len(b[key]) == 1 and a[key] != b[key]:
                    flag(f"同主题约束冲突 {key[0]}/{key[1]}", (left, right))

    screen(
        ConflictStepName.VERSION_STATUS,
        accepted.__contains__,
        "仅保留已发布且无需复核的规则，冲突时保留双方证据",
    )
    resolved = bool(current) and not problems
    summary = (
        "规则适用，无未解决冲突"
        if resolved
        else ("规则冲突，停止自动建议" if problems else "无可用规则，停止自动建议")
    )
    return RuleConflictResolution(
        resolved,
        not resolved,
        current,
        tuple(steps),
        tuple(problems),
        tuple(dict.fromkeys(_source(r) for r in involved)),
        summary,
    )


@dataclass(frozen=True)
class OrderFactSnapshot:
    order_no: str
    item_summary: str
    purchased_on: date | None
    order_status: str
    has_refund_receipt: bool = False


class DraftStatus(str, Enum):  # noqa: UP042
    READY_TO_SEND = "ready_to_send"
    NEEDS_REVISION = "needs_revision"
    HANDOFF_REQUIRED = "handoff_required"
    NEEDS_HANDOFF = HANDOFF_REQUIRED


@dataclass(frozen=True)
class CustomerDraftResult:
    status: DraftStatus
    draft_text: str
    order_facts_summary: str
    missing_evidence: tuple[str, ...]
    claims: tuple[CitationClaim, ...]
    citation_results: tuple[CitationVerificationResult, ...]
    commitment_result: CommitmentCheckResult
    resolution_path: str
    handoff_reason: str | None = None
    prompt_injection_detected: bool = False
    rules_only_supplement_facts: bool = True

    @property
    def missing(self) -> tuple[str, ...]:
        return self.missing_evidence

    def __post_init__(self) -> None:
        if self.rules_only_supplement_facts is not True:
            raise ValueError("规则只能补充规则依据，不能生成订单事实")


def _order_context(
    facts: OrderFactSnapshot, message: str
) -> tuple[str, tuple[str, ...], tuple[str, ...], tuple[tuple[str, str], ...]]:
    fields = {
        "order_no": ("订单", facts.order_no.strip()),
        "item_summary": ("商品", facts.item_summary.strip()),
        "purchased_on": ("购买日期", facts.purchased_on.isoformat() if facts.purchased_on else ""),
        "order_status": ("当前状态", facts.order_status.strip()),
    }
    state = classify_refund_order_status(facts.order_status)
    pending = ""
    if state == "completed" and not is_refund_completion_confirmed(
        order_status=facts.order_status, has_refund_receipt=facts.has_refund_receipt
    ):
        pending = "退款状态待核对执行回执"
    elif state == "settled" and not is_refund_arrival_confirmed(
        order_status=facts.order_status, has_refund_receipt=facts.has_refund_receipt
    ):
        pending = "到账状态待核对执行回执"
    evidence = tuple((k, v) for k, (_, v) in fields.items())
    if pending:
        fields["order_status"] = ("当前状态", pending)
    summary = "；".join(
        f"{label}：{value}"
        for key, (label, value) in fields.items()
        if value and (order_field_allowed(key, value) or (key == "order_status" and pending))
    )
    missing = [key for key, (_, value) in fields.items() if not value]
    if not message.strip():
        missing.append("customer_message")
    if pending or ("退款" in message and not facts.has_refund_receipt):
        missing.append("refund_receipt")
    # 仅已识别的结构化状态可直接展示，其他字段和自由文本状态仍须核验。
    review_fields = tuple(
        f"{label}：{value}"
        for key, (label, value) in fields.items()
        if value and (key != "order_status" or state == "conflicting")
    )
    return redact_outbound_text(summary)[0], tuple(missing), review_fields, evidence


def customer_handoff(
    facts: OrderFactSnapshot, message: str, reason: str, path: str
) -> CustomerDraftResult:
    summary, missing, _, _ = _order_context(facts, message)
    if reason == "no_applicable_rules":
        missing += ("applicable_rules",)
    return CustomerDraftResult(
        DraftStatus.HANDOFF_REQUIRED,
        path,
        summary,
        missing,
        (),
        (),
        check_commitment_boundary(
            path,
            order_status=facts.order_status,
            has_refund_receipt=facts.has_refund_receipt,
            applicable_rules=(),
        ),
        path,
        reason,
        isolate_customer_message(message).injection_detected,
    )


class CustomerDraftQuery(SearchQuery):
    """对客检索在授权与冲突裁决后、重排截断前筛选可引用条款。"""


def compose_grounded_customer_draft(
    *,
    order_facts: OrderFactSnapshot,
    hits: Sequence[SearchHit],
    raw_customer_message: str,
    as_of: date,
    region: str | None = None,
    category: str | None = None,
    candidate_draft_text: str | None = None,
    candidate_claims: Sequence[CitationClaim] = (),
    safety_signals: Sequence[str] = (),
) -> CustomerDraftResult:
    ticket = triage_three_c_complaint(
        raw_customer_message,
        model="",
        batch="",
        region=region or "",
        usage_context="",
        safety_signals=safety_signals,
        malfunction_signals=(),
        compatibility_signals=(),
    )
    if ticket.escalated:
        return customer_handoff(
            order_facts,
            raw_customer_message,
            StopReason.SAFETY_ESCALATION.value,
            "立即停止自动建议，升级产品安全负责人。",
        )
    assessment = isolate_customer_message(raw_customer_message)
    resolution = resolve_rule_conflicts(
        tuple(h.rule for h in hits), as_of=as_of, region=region, category=category
    )
    rules = resolution.applicable_rules
    if resolution.unresolved_conflicts or detect_unresolved_rule_conflicts(rules):
        return customer_handoff(
            order_facts,
            raw_customer_message,
            "rule_conflict",
            "规则存在冲突，请转人工核查适用版本。",
        )
    rules = tuple(r for r in rules if Role.CS_AGENT in r.allowed_roles)
    if not rules:
        return customer_handoff(
            order_facts,
            raw_customer_message,
            "no_applicable_rules",
            "缺少适用规则，请转人工查询当前政策。",
        )
    usable = tuple(h for h in hits if h.rule in rules)
    summary, missing, review_fields, evidence = _order_context(order_facts, raw_customer_message)
    path = "请转人工核对缺失信息后查询处理进度。" if missing else "如需进一步核查，请联系人工客服。"
    claims: tuple[CitationClaim, ...]
    if candidate_draft_text is None and not candidate_claims:
        rule = rules[0]
        claims = (CitationClaim(rule.text, rule.source, rule.section, rule.text),)
        body = rule.text
    else:
        claims = tuple(candidate_claims)
        body = candidate_draft_text or ""
    # 仅允许已核验的规则正文进入模板，订单信息及出处由可信字段单独渲染。
    results = tuple(verify_citation_support(c, usable) for c in claims)
    matches = draft_matches_claims(body, claims)
    if "refund_receipt" in missing:
        topic = "退款进度需核对执行回执。"
    elif "customer_message" in missing:
        topic = "请补充问题描述及希望的处理方式。"
    elif "退货" in raw_customer_message:
        topic = "关于您的退货咨询，请参考以下规则。"
    else:
        topic = "感谢您的反馈，请参考以下规则。"
    plan = CustomerDraftPlan(summary, topic, body, claims, path, review_fields)
    boundary = plan.check(
        order_status=order_facts.order_status,
        has_refund_receipt=order_facts.has_refund_receipt,
        rules=rules,
        customer_request=raw_customer_message,
    )
    reason = None
    supported = all(r.passed for r in results)
    if not boundary.compliant:
        reason = "commitment_violation"
    elif not claims:
        reason = "missing_citation"
    elif not supported:
        reason = "unsupported_citation"
    elif not matches:
        reason = "unsupported_draft"
    reason = reason or outbound_rejection(body, claims, rules, evidence)
    return CustomerDraftResult(
        DraftStatus.NEEDS_REVISION if reason else DraftStatus.READY_TO_SEND,
        ("请人工复核引用及承诺范围。" if body.strip() else "") if reason else plan.render(),
        summary,
        missing,
        claims if supported else (),
        results,
        boundary,
        path,
        reason,
        assessment.injection_detected,
    )


@dataclass(frozen=True)
class ApparelSizingCaseInput:
    sku: str
    style: str
    size: str
    fulfilled_qty: int | None
    returned_qty: int
    size_chart_version: str
    measured_dimensions: str
    description_version: str
    size_chart_matches_measurement: bool
    description_matches_size_chart: bool
    buyer_reasons: tuple[str, ...]
    window_label: str
    min_fulfilled_sample: int = 30


@dataclass(frozen=True)
class TextileEvidenceCard:
    sku: str
    style: str
    size: str
    required_evidence_fields: tuple[str, ...]
    prohibited_pii_note: str


@dataclass(frozen=True)
class ApparelSizingDecision:
    return_rate: ReturnRateResult
    consistency_issues: tuple[str, ...]
    buyer_preference_not_defect: bool
    evidence_card: TextileEvidenceCard
    listing_update_suggested: bool
    requires_ops_approval: bool
    auto_batch_edit_allowed: bool
    conclusion: str
    draft_reply: str

    def __post_init__(self) -> None:
        if self.auto_batch_edit_allowed is not False or (
            self.listing_update_suggested and self.requires_ops_approval is not True
        ):
            raise ValueError("商品修改须运营审批，禁止自动批改")
        if self.buyer_preference_not_defect is not True:
            raise ValueError("不能把买家偏好认定为质量缺陷")


def evaluate_apparel_sizing_case(case: ApparelSizingCaseInput) -> ApparelSizingDecision:
    _required(case.sku, case.style, case.size, case.window_label)
    rate = compute_return_rate(
        f"{case.style}/{case.size}",
        case.returned_qty,
        case.fulfilled_qty,
        window_label=case.window_label,
        min_fulfilled_sample=case.min_fulfilled_sample,
    )
    issues = []
    if not case.size_chart_matches_measurement:
        issues.append("尺码表与实测尺寸不一致")
    if not case.description_matches_size_chart:
        issues.append("商品描述与尺码表不一致")
    card = TextileEvidenceCard(
        case.sku,
        case.style,
        case.size,
        (
            "尺码表版本",
            "实测平铺尺寸",
            "洗水标或批次照片",
            "商品描述版本",
            "同款同尺码退货与履约对比",
        ),
        "不索要身高体重、电话住址、身份证等无关个人数据",
    )
    complete = all(
        x.strip()
        for x in (case.size_chart_version, case.measured_dimensions, case.description_version)
    )
    suggest = bool(issues) and complete and rate.confidence is Confidence.HIGH
    if suggest:
        conclusion = "建议修正该款尺码信息，提交运营审批。"
    elif rate.return_rate is None:
        conclusion = "退货率未知，需补充履约数据后继续取证。"
    elif rate.low_sample_warning or not complete:
        conclusion = "样本或版本证据不足，继续取证。"
    else:
        conclusion = "尺码资料一致，不能仅凭买家偏好判定质量缺陷。"
    reply = "感谢您的反馈。" if case.buyer_reasons else "请补充尺码问题描述。"
    return ApparelSizingDecision(
        rate,
        tuple(issues),
        True,
        card,
        suggest,
        suggest,
        False,
        conclusion,
        reply + "我们会核对该款尺码表、平铺实测尺寸和商品描述。",
    )


class ComplianceMaterialStatus(str, Enum):  # noqa: UP042
    PRESENT = "present"
    MISSING = "missing"
    EXPIRED = "expired"
    CONFLICTING = "conflicting"


class CompliancePrecheckStatus(str, Enum):  # noqa: UP042
    INSUFFICIENT = "insufficient"
    PENDING_HUMAN_REVIEW = "pending_human_review"
    NON_COMPLIANT = "non_compliant"
    CONFLICT_BLOCKED = "conflict_blocked"


@dataclass(frozen=True)
class ComplianceMaterial:
    material_name: str
    evidence_ref: str = ""
    valid_until: date | None = None
    confirmed_non_compliant: bool = False
    conflict_note: str = ""


@dataclass(frozen=True)
class ComplianceRequirementSpec:
    requirement_name: str
    applicable_regions: tuple[str, ...]
    applicable_categories: tuple[str, ...]
    required_features: tuple[str, ...] = ()
    source: str = ""
    section: str = ""
    version: str = ""
    owner: str = "合规负责人"
    due_days: int = 7

    def __post_init__(self) -> None:
        _required(self.requirement_name, self.owner)
        _integer(self.due_days)


@dataclass(frozen=True)
class ComplianceItemAssessment:
    requirement_name: str
    status: ComplianceMaterialStatus
    evidence_source: str
    owner: str
    remediation_deadline: date | None
    detail: str


@dataclass(frozen=True)
class CompliancePrecheckReport:
    product_name: str
    region: str
    category: str
    as_of: date
    status: CompliancePrecheckStatus
    applicability_notes: tuple[str, ...]
    items: tuple[ComplianceItemAssessment, ...]
    missing_materials: tuple[str, ...]
    expired_materials: tuple[str, ...]
    conflicting_materials: tuple[str, ...]
    human_confirmation_required: bool = True
    certification_passed_declared: bool = False
    summary: str = ""

    def __post_init__(self) -> None:
        if (
            self.human_confirmation_required is not True
            or self.certification_passed_declared is not False
        ):
            raise ValueError("预审须人工确认，禁止自行宣告认证通过")


def _assess_material(
    spec: ComplianceRequirementSpec, materials: Sequence[ComplianceMaterial], as_of: date
) -> ComplianceItemAssessment:
    status = ComplianceMaterialStatus.PRESENT
    detail = "材料已提交，待人工核实"
    refs = "；".join(m.evidence_ref for m in materials if m.evidence_ref.strip())
    conflicts = tuple(m.conflict_note for m in materials if m.conflict_note.strip())
    confirmed = any(m.confirmed_non_compliant for m in materials)
    if not materials:
        status = ComplianceMaterialStatus.MISSING
        detail = "缺少材料"
    elif not refs and not conflicts and not confirmed:
        status = ComplianceMaterialStatus.MISSING
        detail = "已申报材料名称但缺少可核查的证据引用"
    elif conflicts or len(materials) > 1:
        status = ComplianceMaterialStatus.CONFLICTING
        detail = "；".join(conflicts) or "存在多个材料版本，需核实有效版本"
    elif materials[0].valid_until is not None and materials[0].valid_until < as_of:
        status = ComplianceMaterialStatus.EXPIRED
        detail = "材料已过期"
    if confirmed:
        detail = "已确认不合规，需整改" + ("；" + detail if conflicts else "")
    deadline = (
        as_of + timedelta(days=spec.due_days)
        if confirmed or status is not ComplianceMaterialStatus.PRESENT
        else None
    )
    return ComplianceItemAssessment(
        spec.requirement_name, status, refs, spec.owner, deadline, detail
    )


def run_compliance_precheck(
    *,
    product_name: str,
    product_features: Sequence[str],
    region: str,
    category: str,
    as_of: date,
    requirement_specs: Sequence[ComplianceRequirementSpec],
    submitted_materials: Sequence[ComplianceMaterial],
    applicable_rules: Sequence[KnowledgeRule] = (),
) -> CompliancePrecheckReport:
    resolution = resolve_rule_conflicts(
        applicable_rules, as_of=as_of, region=region, category=category
    )
    if resolution.unresolved_conflicts:
        return CompliancePrecheckReport(
            product_name,
            region,
            category,
            as_of,
            CompliancePrecheckStatus.CONFLICT_BLOCKED,
            resolution.unresolved_conflicts,
            (),
            (),
            (),
            (),
            summary="规则冲突，停止预审并转人工确认",
        )
    features = {f.strip().casefold() for f in product_features if f.strip()}
    notes = []
    items = []
    non_compliant = False
    uncertain = bool(applicable_rules and not resolution.applicable_rules)
    for spec in requirement_specs:
        if (
            not region.strip()
            or not category.strip()
            or not any(_matches_scope(r, region) for r in spec.applicable_regions)
            or not any(_matches_scope(c, category) for c in spec.applicable_categories)
        ):
            continue
        if spec.required_features and not features:
            uncertain = True
            notes.append(f"{spec.requirement_name}：需确认产品特征")
            continue
        if not all(f.strip().casefold() in features for f in spec.required_features):
            continue
        supporting = next(
            (
                r
                for r in resolution.applicable_rules
                if (not spec.source or spec.source == r.source)
                and (not spec.section or spec.section == r.section)
                and (not spec.version or spec.version == r.version)
                and (
                    spec.source
                    or spec.requirement_name.casefold()
                    in " ".join((r.title, r.section, r.text)).casefold()
                )
            ),
            None,
        )
        if applicable_rules and supporting is None:
            uncertain = True
            notes.append(f"{spec.requirement_name}：缺少匹配的有效规则")
            continue
        basis = "/".join(x for x in (spec.source, spec.section, spec.version) if x)
        if supporting is not None:
            basis = _source(supporting)
        required = "、".join(spec.required_features) or "不限"
        notes.append(
            f"{spec.requirement_name}：{region}/{category}，特征要求：{required}，"
            f"依据：{basis or '适用清单'}"
        )
        materials = tuple(
            dict.fromkeys(
                m for m in submitted_materials if m.material_name == spec.requirement_name
            )
        )
        items.append(_assess_material(spec, materials, as_of))
        non_compliant |= any(m.confirmed_non_compliant for m in materials)

    def names(status: ComplianceMaterialStatus) -> tuple[str, ...]:
        return tuple(item.requirement_name for item in items if item.status is status)

    missing = names(ComplianceMaterialStatus.MISSING)
    expired = names(ComplianceMaterialStatus.EXPIRED)
    conflicting = names(ComplianceMaterialStatus.CONFLICTING)
    if non_compliant:
        status = CompliancePrecheckStatus.NON_COMPLIANT
        summary = "存在已确认不合规证据，需人工跟进整改"
    elif not items or uncertain or missing or expired or conflicting:
        status = CompliancePrecheckStatus.INSUFFICIENT
        summary = "适用依据或材料不足，请人工核实范围并补齐材料"
    else:
        status = CompliancePrecheckStatus.PENDING_HUMAN_REVIEW
        summary = "所列材料齐全，待人工确认"
    return CompliancePrecheckReport(
        product_name,
        region,
        category,
        as_of,
        status,
        tuple(notes),
        tuple(items),
        missing,
        expired,
        conflicting,
        summary=summary,
    )
