from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path
from typing import NoReturn

from jun_commerce.application.service_compliance_service import ServiceComplianceService
from jun_commerce.domain.service_compliance import (
    CitationClaim,
    KnowledgeRule,
    RMARecord,
    RMAStage,
    RuleStatus,
)
from jun_commerce.domain.service_compliance.models import RuleConstraint
from jun_commerce.domain.shared.control_plane import Role
from jun_commerce.domain.shared.evidence import Confidence
from jun_commerce.domain.shared.money import Money
from jun_commerce.domain.shared.ports import LLMPort
from jun_commerce.infrastructure.phone_numbers import is_possible_international

from .local_hybrid_store import (
    DeterministicReranker,
    InMemoryApiKeyRoleResolver,
    InMemoryRMARepository,
    LLMQueryRewriter,
    LocalHybridKnowledgeStore,
    StaticSafetyKeywordCatalog,
)

DEFAULT_SERVICE_COMPLIANCE_GOLDEN_DIR = (
    Path(__file__).resolve().parents[4] / "data/golden/service_compliance"
)
Row = dict[str, object]


@dataclass(frozen=True)
class GoldenReturnRateCase:
    label: str
    returned_qty: int
    fulfilled_qty: int | None
    expected_display: str
    confidence: Confidence


@dataclass(frozen=True)
class GoldenInquiry:
    message: str
    draft_text: str
    claims: tuple[CitationClaim, ...]


@dataclass(frozen=True)
class GoldenServiceCases:
    as_of: date
    region: str
    category: str
    safety_keywords: StaticSafetyKeywordCatalog
    api_keys: dict[str, Role]
    return_rate_cases: tuple[GoldenReturnRateCase, ...]
    rma_records: tuple[RMARecord, ...]
    inquiry_cases: dict[str, GoldenInquiry]


def _reject(raw: str) -> NoReturn:
    raise ValueError("Unsupported JSON number")


def _unique(pairs: list[tuple[str, object]]) -> Row:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def _load(path: Path) -> object:
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_float=_reject,
        parse_constant=_reject,
        object_pairs_hook=_unique,
    )


def _row(value: object, fields: str = "") -> Row:
    if not isinstance(value, dict) or not value or (fields and set(value) != set(fields.split())):
        raise ValueError(f"Expected object with fields {fields}")
    return value


def _array(value: object) -> list[object]:
    if not isinstance(value, list) or not value:
        raise ValueError("Expected nonempty array")
    return value


def _text(value: object, *, blank: bool = False) -> str:
    if not isinstance(value, str) or (not blank and not value.strip()):
        raise ValueError("Expected string")
    return value


def _integer(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("Expected nonnegative integer")
    return value


def _flag(value: object) -> bool:
    if type(value) is not bool:
        raise ValueError("Expected boolean")
    return value


def _date(value: object) -> date:
    result = date.fromisoformat(_text(value))
    if result.isoformat() != value:
        raise ValueError("Expected YYYY-MM-DD")
    return result


def _constraint(raw: object) -> RuleConstraint:
    row = _row(raw, "action constraint_type normalized_value unit evidence_quote")
    try:
        value = Decimal(_text(row["normalized_value"]))
    except InvalidOperation as exc:
        raise ValueError("Invalid normalized value") from exc
    return RuleConstraint(
        _text(row["action"]),
        _text(row["constraint_type"]),
        value,
        _text(row["unit"]),
        _text(row["evidence_quote"]),
    )


def _rule(raw: object) -> KnowledgeRule:
    fields = _row(raw).copy()
    constraints = fields.pop("constraints", [])
    if not isinstance(constraints, list):
        raise ValueError("Expected constraints array")
    r = _row(
        fields,
        "rule_id source section parent_section chunk_index title text version status "
        "effective_from effective_to region category allowed_roles needs_review "
        "date_expression_note sha256",
    )
    text = _text(r["text"])
    digest = sha256(text.encode()).hexdigest()
    if digest != r["sha256"]:
        raise ValueError("Knowledge chunk digest mismatch")
    return KnowledgeRule(
        rule_id=_text(r["rule_id"]),
        source=_text(r["source"]),
        section=_text(r["section"]),
        title=_text(r["title"]),
        text=text,
        version=_text(r["version"]),
        status=None if r["status"] is None else RuleStatus(_text(r["status"])),
        effective_from=None if r["effective_from"] is None else _date(r["effective_from"]),
        effective_to=None if r["effective_to"] is None else _date(r["effective_to"]),
        region=_text(r["region"]),
        category=_text(r["category"]),
        allowed_roles=frozenset(Role(_text(v)) for v in _array(r["allowed_roles"])),
        sha256=digest,
        constraints=tuple(_constraint(c) for c in constraints),
        parent_section=_text(r["parent_section"]),
        chunk_index=_integer(r["chunk_index"]),
        needs_review=_flag(r["needs_review"]),
        date_expression_note=_text(r["date_expression_note"], blank=True),
    )


def load_golden_knowledge_rules(
    directory: Path = DEFAULT_SERVICE_COMPLIANCE_GOLDEN_DIR,
) -> tuple[KnowledgeRule, ...]:
    rules = tuple(_rule(v) for v in _array(_load(directory / "knowledge.json")))
    if len({r.rule_id for r in rules}) != len(rules):
        raise ValueError("Duplicate rule_id")
    return rules


def _rate(raw: object) -> GoldenReturnRateCase:
    r = _row(raw, "label returned_qty fulfilled_qty expected_display confidence")
    return GoldenReturnRateCase(
        _text(r["label"]),
        _integer(r["returned_qty"]),
        None if r["fulfilled_qty"] is None else _integer(r["fulfilled_qty"]),
        _text(r["expected_display"]),
        Confidence(_text(r["confidence"])),
    )


def _record(raw: object) -> RMARecord:
    r = _row(
        raw,
        "rma_id order_no return_no sku stage requested_qty received_qty restock_qty "
        "refund_cents currency refund_executed ticket_closed inspection_record",
    )
    cents = r["refund_cents"]
    currency = _text(r["currency"])
    return RMARecord(
        rma_id=_text(r["rma_id"]),
        order_no=_text(r["order_no"]),
        return_no=_text(r["return_no"]),
        stage=RMAStage(_text(r["stage"])),
        sku=_text(r["sku"]),
        requested_qty=_integer(r["requested_qty"]),
        received_qty=_integer(r["received_qty"]),
        restock_qty=_integer(r["restock_qty"]),
        refund_amount=None if cents is None else Money(_integer(cents), currency),
        refund_executed=_flag(r["refund_executed"]),
        ticket_closed=_flag(r["ticket_closed"]),
        inspection_record=_text(r["inspection_record"], blank=True),
    )


def _inquiry(raw: object) -> GoldenInquiry:
    r = _row(raw, "message draft_text claim")
    claims: tuple[CitationClaim, ...] = ()
    if r["claim"] is not None:
        c = _row(r["claim"], "claim_text source section quoted_text")
        claims = (
            CitationClaim(
                _text(c["claim_text"]),
                _text(c["source"]),
                _text(c["section"]),
                _text(c["quoted_text"]),
            ),
        )
    return GoldenInquiry(_text(r["message"]), _text(r["draft_text"], blank=True), claims)


def load_golden_service_cases(
    directory: Path = DEFAULT_SERVICE_COMPLIANCE_GOLDEN_DIR,
) -> GoldenServiceCases:
    r = _row(
        _load(directory / "service_cases.json"),
        "as_of region category safety_keywords api_keys return_rate_cases "
        "rma_records inquiry_cases",
    )
    keywords = _row(
        r["safety_keywords"], "safety_signals malfunction_signals compatibility_signals"
    )

    def signals(name: str) -> tuple[str, ...]:
        return tuple(_text(v) for v in _array(keywords[name]))

    return GoldenServiceCases(
        _date(r["as_of"]),
        _text(r["region"]),
        _text(r["category"]),
        StaticSafetyKeywordCatalog(
            signals("safety_signals"),
            signals("malfunction_signals"),
            signals("compatibility_signals"),
        ),
        {_text(k): Role(_text(v)) for k, v in _row(r["api_keys"]).items()},
        tuple(_rate(v) for v in _array(r["return_rate_cases"])),
        tuple(_record(v) for v in _array(r["rma_records"])),
        {_text(k): _inquiry(v) for k, v in _row(r["inquiry_cases"]).items()},
    )


def build_service_compliance_from_golden(
    llm: LLMPort | None = None, *, directory: Path = DEFAULT_SERVICE_COMPLIANCE_GOLDEN_DIR
) -> ServiceComplianceService:
    cases = load_golden_service_cases(directory)
    return ServiceComplianceService(
        rma_repo=InMemoryRMARepository(cases.rma_records),
        knowledge_store=LocalHybridKnowledgeStore(
            load_golden_knowledge_rules(directory), reranker=DeterministicReranker()
        ),
        api_key_resolver=InMemoryApiKeyRoleResolver(cases.api_keys),
        safety_catalog=cases.safety_keywords,
        query_rewriter=LLMQueryRewriter(llm),
        llm=llm,
        international_check=is_possible_international,
    )
