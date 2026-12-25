"""广告漏斗离线金样，金额以整数分记录。"""

import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Literal, NoReturn

from pydantic import BaseModel, ConfigDict, Field, model_validator

from jun_commerce.application import AdsOperationsService
from jun_commerce.domain.ads_operations import (
    AdGroupKey,
    AdTrafficFact,
    BusinessModel,
    BusinessModelConstraints,
    DataQualityIssueType,
    ExperimentDesignInput,
    ExperimentInterferenceInput,
    FunnelDiagnosticStage,
    InterferenceSeverity,
    ProfitScopeNote,
    SearchTermReviewPolicy,
    SearchTermReviewStatus,
    StockoutRiskLevel,
    validate_and_build_experiment,
)
from jun_commerce.domain.shared import Money
from jun_commerce.domain.shared.control_plane import ControlPlane
from jun_commerce.domain.shared.evidence import StopReason

from .ads_operations_memory import InMemoryAdTrafficRepository

DEFAULT_ADS_OPERATIONS_GOLDEN_DIR = (
    Path(__file__).resolve().parents[4] / "data/golden/ads_operations"
)
Row = dict[str, object]


@dataclass(frozen=True)
class GoldenAdGroup:
    group_key: AdGroupKey
    spend_cents: int
    attributed_sales_cents: int
    ctr_display: str | None
    cpc_display: str | None
    cvr_display: str | None
    acos_display: str | None
    roas_display: str | None
    naive_row_avg_acos_display: str | None


@dataclass(frozen=True)
class GoldenAdTrafficCase:
    store_id: str
    observation_cutoff: date
    facts: tuple[AdTrafficFact, ...]
    expected_groups: tuple[GoldenAdGroup, ...]
    blocked_records: dict[str, StopReason]
    guard_allowed: bool | None


def _reject(raw: str) -> NoReturn:
    raise ValueError(f"Unexpected JSON number: {raw}")


def _unique(pairs: list[tuple[str, object]]) -> Row:
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return row


def _row(value: object, fields: str = "") -> Row:
    if not isinstance(value, dict) or not value or (fields and set(value) != set(fields.split())):
        raise ValueError(f"Expected object with fields {fields}")
    return value


def _array(value: object) -> list[object]:
    if not isinstance(value, list):
        raise ValueError("Expected array")
    return value


def _text(value: object) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError("Expected nonblank string")
    return value


def _optional_text(value: object) -> str | None:
    return None if value is None else _text(value)


def _integer(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("Expected nonnegative integer")
    return value


def _date(value: object) -> date:
    raw = _text(value)
    try:
        day = date.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError("Expected YYYY-MM-DD") from exc
    if day.isoformat() != value:
        raise ValueError("Expected YYYY-MM-DD")
    return day


def _fact(store_id: str, raw: object) -> AdTrafficFact:
    row = _row(
        raw,
        "fact_id business_date campaign_id sku currency attribution_window_days "
        "impressions clicks attributed_orders spend_cents attributed_sales_cents",
    )
    window = row["attribution_window_days"]
    return AdTrafficFact(
        fact_id=_text(row["fact_id"]),
        business_date=_date(row["business_date"]),
        store_id=store_id,
        campaign_id=_text(row["campaign_id"]),
        sku=_text(row["sku"]),
        currency=_optional_text(row["currency"]),
        attribution_window_days=None if window is None else _integer(window),
        impressions=_integer(row["impressions"]),
        clicks=_integer(row["clicks"]),
        attributed_orders=_integer(row["attributed_orders"]),
        spend_cents=_integer(row["spend_cents"]),
        attributed_sales_cents=_integer(row["attributed_sales_cents"]),
    )


def _group(store_id: str, raw: object) -> GoldenAdGroup:
    row = _row(
        raw,
        "currency attribution_window_days spend_cents attributed_sales_cents "
        "ctr_display cpc_display cvr_display acos_display roas_display naive_row_avg_acos_display",
    )
    return GoldenAdGroup(
        group_key=AdGroupKey(
            store_id, _text(row["currency"]), _integer(row["attribution_window_days"])
        ),
        spend_cents=_integer(row["spend_cents"]),
        attributed_sales_cents=_integer(row["attributed_sales_cents"]),
        ctr_display=_optional_text(row["ctr_display"]),
        cpc_display=_optional_text(row["cpc_display"]),
        cvr_display=_optional_text(row["cvr_display"]),
        acos_display=_optional_text(row["acos_display"]),
        roas_display=_optional_text(row["roas_display"]),
        naive_row_avg_acos_display=_optional_text(row["naive_row_avg_acos_display"]),
    )


def _case(raw: object) -> GoldenAdTrafficCase:
    row = _row(raw, "store_id observation_cutoff facts expected")
    store = _text(row["store_id"])
    facts = tuple(_fact(store, item) for item in _array(row["facts"]))
    ids = {fact.fact_id for fact in facts}
    if not facts or len(ids) != len(facts):
        raise ValueError("Expected facts with unique fact_id")
    expected = _row(row["expected"], "groups blocked_records guard_allowed")
    groups = tuple(_group(store, item) for item in _array(expected["groups"]))
    if len({group.group_key for group in groups}) != len(groups):
        raise ValueError("Duplicate expected group")
    blocked: dict[str, StopReason] = {}
    for item in _array(expected["blocked_records"]):
        record = _row(item, "fact_id stop_reason")
        key = _text(record["fact_id"])
        if key in blocked or key not in ids:
            raise ValueError("Invalid blocked fact_id")
        blocked[key] = StopReason(_text(record["stop_reason"]))
    allowed = expected["guard_allowed"]
    if allowed is not None and not isinstance(allowed, bool):
        raise ValueError("Expected boolean or null")
    return GoldenAdTrafficCase(
        store, _date(row["observation_cutoff"]), facts, groups, blocked, allowed
    )


def load_ad_traffic_cases(
    directory: Path = DEFAULT_ADS_OPERATIONS_GOLDEN_DIR,
) -> dict[str, GoldenAdTrafficCase]:
    data = json.loads(
        (directory / "ad_traffic_cases.json").read_text(encoding="utf-8"),
        parse_float=_reject,
        parse_constant=_reject,
        object_pairs_hook=_unique,
    )
    return {_text(name): _case(raw) for name, raw in _row(data).items()}


def build_ads_service_from_golden(
    case_id: str,
    control_plane: ControlPlane | None = None,
    directory: Path = DEFAULT_ADS_OPERATIONS_GOLDEN_DIR,
) -> AdsOperationsService:
    case = load_ad_traffic_cases(directory)[case_id]
    return AdsOperationsService(InMemoryAdTrafficRepository(case.facts), control_plane)


class _GoldenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class GoldenDimensionCase(_GoldenModel):
    observation_cutoff: date
    facts: tuple[AdTrafficFact, ...] = Field(min_length=1)

    @property
    def store_id(self) -> str:
        return self.facts[0].store_id

    @model_validator(mode="after")
    def check_scope(self) -> "GoldenDimensionCase":
        if len({f.fact_id for f in self.facts}) != len(self.facts) or any(
            f.store_id != self.store_id for f in self.facts
        ):
            raise ValueError("Expected unique facts from one store")
        return self


class GoldenDiagnosisCase(GoldenDimensionCase):
    expected_stage: FunnelDiagnosticStage


class GoldenExperiment(_GoldenModel):
    idempotency_key: str = Field(min_length=1)
    design: ExperimentDesignInput
    invalid_primary_variables: tuple[str, str]

    @model_validator(mode="after")
    def check_design(self) -> "GoldenExperiment":
        validate_and_build_experiment(self.design)
        if (
            not self.idempotency_key.strip()
            or len({v.strip() for v in self.invalid_primary_variables if v.strip()}) != 2
        ):
            raise ValueError("Expected key and two distinct counterexample variables")
        return self


class GoldenAdsP1Cases(_GoldenModel):
    drilldown_anomaly_case: GoldenDimensionCase
    diagnosis_cases: dict[str, GoldenDiagnosisCase]
    business_model_cases: dict[BusinessModel, BusinessModelConstraints]
    acc_036_single_variable_experiment: GoldenExperiment

    def scenarios(self) -> dict[str, GoldenDimensionCase]:
        return {"drilldown_anomaly_case": self.drilldown_anomaly_case, **self.diagnosis_cases}


def _check_keys(source: object, validated: object) -> None:
    """部分版本的标准库 dataclass 不继承父模型的额外字段策略。"""
    if isinstance(source, dict) and isinstance(validated, dict):
        if source.keys() - validated.keys():
            raise ValueError("Unknown golden field")
        for key, value in source.items():
            _check_keys(value, validated[key])
    elif isinstance(source, list) and isinstance(validated, list):
        for raw_item, item in zip(source, validated, strict=True):
            _check_keys(raw_item, item)


def load_ads_p1_cases(
    directory: Path = DEFAULT_ADS_OPERATIONS_GOLDEN_DIR,
) -> GoldenAdsP1Cases:
    raw = (directory / "p1_cases.json").read_text(encoding="utf-8")
    data = json.loads(raw, parse_float=_reject, parse_constant=_reject, object_pairs_hook=_unique)
    cases = GoldenAdsP1Cases.model_validate_json(raw, strict=True)
    _check_keys(data, cases.model_dump(mode="json"))
    if (
        "drilldown_anomaly_case" in cases.diagnosis_cases
        or set(cases.business_model_cases) != set(BusinessModel)
        or {case.expected_stage for case in cases.diagnosis_cases.values()}
        != set(FunnelDiagnosticStage) - {FunnelDiagnosticStage.HEALTHY_MONITOR}
    ):
        raise ValueError("Incomplete or conflicting P1 scenarios")
    return cases


def build_ads_p1_service_from_golden(
    case_id: str = "drilldown_anomaly_case",
    control_plane: ControlPlane | None = None,
    directory: Path = DEFAULT_ADS_OPERATIONS_GOLDEN_DIR,
    *,
    cases: GoldenAdsP1Cases | None = None,
) -> AdsOperationsService:
    case = (cases or load_ads_p1_cases(directory)).scenarios()[case_id]
    return AdsOperationsService(InMemoryAdTrafficRepository(case.facts), control_plane)


class GoldenBreakeven(_GoldenModel):
    pre_ad_contribution_margin: Decimal = Field(ge=0, le=1)
    attributed_sales: Money
    profit_scope: ProfitScopeNote
    estimated_budget_cap: Money
    breakeven_acos_display: str
    is_universal_target_acos: Literal[False]


class GoldenInventoryCard(_GoldenModel):
    case_id: str
    sku: str
    available_inventory: int = Field(ge=0)
    cover_days: Decimal = Field(ge=0)
    restock_eta_days: int = Field(ge=0)
    stockout_risk: StockoutRiskLevel
    owners: tuple[str, str, str]
    auto_budget_reduced: Literal[False]


class GoldenInterference(_GoldenModel):
    item: ExperimentInterferenceInput
    severity: InterferenceSeverity


class GoldenBrandSplit(GoldenDimensionCase):
    brand_terms: tuple[str, ...] = Field(min_length=1)
    brand_acos_display: str
    non_brand_acos_display: str
    unclassified_fact_count: int = Field(ge=0)


class GoldenSearchReview(_GoldenModel):
    search_terms: tuple[str, ...] = Field(min_length=1)
    policy: SearchTermReviewPolicy
    statuses: tuple[SearchTermReviewStatus, ...]
    no_rule_status: SearchTermReviewStatus


class GoldenQualityCase(_GoldenModel):
    facts: tuple[AdTrafficFact, ...] = Field(min_length=1)
    expected_campaign_ids: tuple[str, ...]
    expected_currencies: tuple[str, ...] = ()
    expected_attribution_windows: tuple[int, ...] = ()
    issue_type: DataQualityIssueType
    affected_ids: tuple[str, ...] = Field(min_length=1)


class GoldenAdsP2Cases(_GoldenModel):
    breakeven_case: GoldenBreakeven
    inventory_card_case: GoldenInventoryCard
    experiment_interference_cases: tuple[GoldenInterference, ...]
    brand_split_case: GoldenBrandSplit
    search_term_review_case: GoldenSearchReview
    data_quality_cases: tuple[GoldenQualityCase, ...]


def load_ads_p2_cases(
    directory: Path = DEFAULT_ADS_OPERATIONS_GOLDEN_DIR,
) -> GoldenAdsP2Cases:
    raw = (directory / "p2_cases.json").read_text(encoding="utf-8")
    data = json.loads(raw, parse_float=_reject, parse_constant=_reject, object_pairs_hook=_unique)
    cases = GoldenAdsP2Cases.model_validate_json(raw, strict=True)
    _check_keys(data, cases.model_dump(mode="json"))
    review = cases.search_term_review_case
    if (
        len(review.search_terms) != len(review.statuses)
        or {case.severity for case in cases.experiment_interference_cases}
        != set(InterferenceSeverity) - {InterferenceSeverity.NONE}
        or {audit.issue_type for audit in cases.data_quality_cases} != set(DataQualityIssueType)
    ):
        raise ValueError("Incomplete P2 scenarios")
    return cases
