from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from enum import Enum

from jun_commerce.domain.shared.control_plane import Role
from jun_commerce.domain.shared.evidence import Confidence

from .knowledge_and_guards import _matches_scope, detect_unresolved_rule_conflicts
from .models import KnowledgeRule, ReturnRateResult, RuleStatus, _integer, _required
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
        )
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
            bodies.extend(
                paragraph[i : i + max_body_chars] for i in range(0, len(paragraph), max_body_chars)
            )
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

    groups: dict[tuple[str, str, str], list[KnowledgeRule]] = defaultdict(list)
    for rule in published:
        key = (rule.title.strip().casefold(), _scope(rule.region), _scope(rule.category))
        groups[key].append(rule)
    superseded: set[KnowledgeRule] = set()
    for group in groups.values():
        if len(group) < 2 or any(r in involved for r in group):
            continue
        versions = [_version(r.version) for r in group]
        highest = max(versions)
        if not all(versions) or versions.count(highest) != 1:
            flag("同主题同范围缺少唯一明确的更高版本", group)
        else:
            superseded.update(r for r in group if _version(r.version) != highest)

    accepted = set(published) - superseded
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
