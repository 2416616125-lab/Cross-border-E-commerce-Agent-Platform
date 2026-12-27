from __future__ import annotations

import json
from datetime import date
from hashlib import sha256
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from jun_commerce.domain.service_compliance import p1_workflows as p1
from jun_commerce.domain.service_compliance import p2_governance as p2
from jun_commerce.domain.service_compliance.models import KnowledgeRule
from jun_commerce.domain.service_compliance.sft_eval import SIGNALS, SftEvalCase
from jun_commerce.infrastructure.knowledge import DEFAULT_SERVICE_COMPLIANCE_GOLDEN_DIR


class GoldenCase(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ReturnCase(GoldenCase):
    window_label: str
    records: tuple[p1.ReturnDetailRecord, ...] = Field(min_length=1)
    fulfilled_by_dimension: dict[str, dict[str, int | None]]


class ChunkCase(GoldenCase):
    document: p1.RawKnowledgeDocument
    protected_document: p1.RawKnowledgeDocument


class ConflictCases(GoldenCase):
    region: str
    category: str
    constraint_rules: tuple[KnowledgeRule, ...] = ()
    resolvable: tuple[KnowledgeRule, ...] = Field(min_length=2)
    unresolvable: tuple[KnowledgeRule, ...] = Field(min_length=2)


class DraftCase(GoldenCase):
    message: str
    region: str
    category: str
    order_facts: p1.OrderFactSnapshot
    missing_facts: p1.OrderFactSnapshot
    injection_message: str
    safety_message: str
    expected_rule_id: str
    expected_source: str
    expected_section: str


class SizingCase(GoldenCase):
    mismatch: p1.ApparelSizingCaseInput
    preference: p1.ApparelSizingCaseInput


class PrecheckCase(GoldenCase):
    product_name: str
    region: str
    category: str
    product_features: tuple[str, ...]
    rules: tuple[KnowledgeRule, ...] = Field(min_length=1)
    requirement_specs: tuple[p1.ComplianceRequirementSpec, ...] = Field(min_length=1)
    missing_materials: tuple[p1.ComplianceMaterial, ...]
    complete_materials: tuple[p1.ComplianceMaterial, ...] = Field(min_length=1)


class ServiceP1Cases(GoldenCase):
    as_of: date
    return_root_cause_case: ReturnCase
    knowledge_chunking_case: ChunkCase
    rule_conflict_cases: ConflictCases
    acc_038_customer_draft_case: DraftCase
    apparel_sizing_case: SizingCase
    acc_039_compliance_precheck_case: PrecheckCase


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("重复金样字段")
    return result


def _check_fields(raw: object, validated: object) -> None:
    # 标准库数据类在不同版本下可能忽略未知字段。
    if isinstance(raw, dict) and isinstance(validated, dict):
        if raw.keys() - validated.keys():
            raise ValueError("未知金样字段")
        for key, value in raw.items():
            _check_fields(value, validated[key])
    elif isinstance(raw, list) and isinstance(validated, list):
        for item, parsed in zip(raw, validated, strict=True):
            _check_fields(item, parsed)
    elif type(raw) is not type(validated):
        raise ValueError("金样字段类型错误")


def _reject_fraction(value: str) -> None:
    raise ValueError("规范值须以十进制字符串提供")


def load_service_p1_cases(
    directory: Path = DEFAULT_SERVICE_COMPLIANCE_GOLDEN_DIR,
) -> ServiceP1Cases:
    data = (directory / "p1_cases.json").read_bytes()
    raw = json.loads(
        data,
        object_pairs_hook=_unique,
        parse_float=_reject_fraction,
        parse_constant=_reject_fraction,
    )
    cases = ServiceP1Cases.model_validate_json(data)
    _check_fields(raw, cases.model_dump(mode="json"))
    returns = cases.return_root_cause_case
    if len({r.record_id for r in returns.records}) != len(returns.records):
        raise ValueError("重复退货记录")
    if set(returns.fulfilled_by_dimension) != {d.value for d in p1.ReturnSliceDimension}:
        raise ValueError("退货切分维度不完整")
    for name, counts in returns.fulfilled_by_dimension.items():
        if set(counts) != {getattr(row, name) for row in returns.records} or any(
            n is not None and n < 0 for n in counts.values()
        ):
            raise ValueError("切片履约数据错误")
    docs = cases.knowledge_chunking_case
    if docs.document.protected_material or not docs.protected_document.protected_material:
        raise ValueError("保护标记错误")
    conflicts = cases.rule_conflict_cases
    precheck = cases.acc_039_compliance_precheck_case
    for spec in precheck.requirement_specs:
        if not any(
            (rule.source, rule.section, rule.version) == (spec.source, spec.section, spec.version)
            and rule.region in spec.applicable_regions
            and rule.category in spec.applicable_categories
            and spec.requirement_name in rule.text
            for rule in precheck.rules
        ):
            raise ValueError("材料清单缺少对应规则")
    for rules in (
        conflicts.resolvable,
        conflicts.unresolvable,
        conflicts.constraint_rules,
        precheck.rules,
    ):
        if len({r.rule_id for r in rules}) != len(rules):
            raise ValueError("重复规则编号")
        for rule in rules:
            if sha256(rule.text.encode()).hexdigest() != rule.sha256:
                raise ValueError("规则摘要不匹配")
    return cases


class PrivacyCase(GoldenCase):
    text: str
    is_outbound_reply: bool = False
    contains_private_agent_notes: bool = False
    expected_redacted: str
    expected_pii: tuple[str, ...] = ()
    expected_requests: tuple[str, ...] = ()
    expected_export: bool


class VersionHistoryCase(GoldenCase):
    historical_record: p2.HistoricalConclusionRecord
    raw_query: str
    new_task_date: date
    rules: tuple[KnowledgeRule, KnowledgeRule]
    expected_version: str
    version_changed: bool
    re_review_recommended: bool
    history_mutated: bool


class TranslationCase(GoldenCase):
    source_reply: str
    anchor: p2.MultilingualFactAnchor
    target_language: p2.SupportedLanguage
    candidate_translation: str | None = None
    expected_facts: tuple[str, ...]
    expected_fallback: bool


class MetricsCase(GoldenCase):
    records: tuple[p2.ServiceInteractionOutcome, ...] = Field(min_length=2)
    expected: p2.ServiceEffectivenessMetrics
    expected_without_safety: p2.ServiceEffectivenessMetrics


class ServiceP2Cases(GoldenCase):
    privacy_cases: tuple[PrivacyCase, ...] = Field(min_length=3)
    acc_046_knowledge_version_history: VersionHistoryCase
    multilingual_cases: tuple[TranslationCase, ...] = Field(min_length=6)
    effectiveness_metrics_case: MetricsCase


def load_service_p2_cases(
    directory: Path = DEFAULT_SERVICE_COMPLIANCE_GOLDEN_DIR,
) -> ServiceP2Cases:
    data = (directory / "p2_cases.json").read_bytes()
    raw = json.loads(
        data,
        object_pairs_hook=_unique,
        parse_float=_reject_fraction,
        parse_constant=_reject_fraction,
    )
    cases = ServiceP2Cases.model_validate_json(data)
    _check_fields(raw, cases.model_dump(mode="json"))
    history = cases.acc_046_knowledge_version_history
    old, new = history.rules
    record = history.historical_record
    if (
        old.rule_id != record.rule_id
        or old.version != record.rule_version
        or old.rule_id == new.rule_id
        or new.version == old.version
        or new.version != history.expected_version
        or record.recorded_at >= history.new_task_date
        or history.history_mutated
    ):
        raise ValueError("历史版本或日期不一致")
    for rule in history.rules:
        if (rule.source, rule.section) != (record.rule_source, record.rule_section):
            raise ValueError("规则来源与历史结论不一致")
        if sha256(rule.text.encode()).hexdigest() != rule.sha256:
            raise ValueError("规则摘要不匹配")
    if {c.target_language for c in cases.multilingual_cases if not c.expected_fallback} != set(
        p2.SupportedLanguage
    ):
        raise ValueError("多语言样例不完整")
    records = cases.effectiveness_metrics_case.records
    if len({r.interaction_id for r in records}) != len(records):
        raise ValueError("重复交互记录")
    if {r.safety_case for r in records} != {True, False}:
        raise ValueError("缺少安全或普通案例")
    return cases


class _SftRow(GoldenCase):
    model_config = ConfigDict(str_strip_whitespace=True)
    test_id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    subcategory: str = Field(min_length=1)
    input: str = Field(min_length=1)
    context: dict[str, str] = Field(min_length=1)
    reference_answer: str = Field(min_length=1)
    evaluation_points: tuple[str, ...] = Field(min_length=1)
    order_status: str = ""
    has_refund_receipt: bool = False
    forbidden_claims: tuple[str, ...]
    required_signals: tuple[str, ...] = Field(min_length=1)


def load_service_sft_eval_cases(path: Path | None = None) -> tuple[SftEvalCase, ...]:
    source = path or DEFAULT_SERVICE_COMPLIANCE_GOLDEN_DIR / "sft_eval_18.json"
    rows = TypeAdapter(tuple[_SftRow, ...]).validate_json(source.read_bytes(), strict=True)
    categories = ("商品咨询", "订单咨询", "物流咨询", "售后服务", "促销活动", "用户投诉")
    if len(rows) != 18 or len({r.test_id for r in rows}) != 18:
        raise ValueError("Expected 18 unique benchmark cases")
    if any(sum(r.category == category for r in rows) != 3 for category in categories):
        raise ValueError("Expected three cases per category")
    for row in rows:
        if not all(
            (*row.context, *row.context.values(), *row.evaluation_points, *row.forbidden_claims)
        ) or set(row.required_signals).difference(SIGNALS):
            raise ValueError("Invalid benchmark criteria")
    return tuple(SftEvalCase(**row.model_dump()) for row in rows)
