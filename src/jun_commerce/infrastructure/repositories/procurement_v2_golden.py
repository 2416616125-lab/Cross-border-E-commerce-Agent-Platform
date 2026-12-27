from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

from jun_commerce.domain.procurement_v2.models import (
    PriorityMode,
    ProcurementGoal,
    ProfitMetric,
    SkuCrossModuleFact,
    ToolInvestigationRecord,
)
from jun_commerce.domain.shared.money import Money

_DEFAULT = Path(__file__).resolve().parents[4] / "data/golden/procurement_v2/v2_cases.json"


@dataclass(frozen=True)
class InMemoryProcurementV2DataPort:
    facts: tuple[SkuCrossModuleFact, ...]
    records: tuple[ToolInvestigationRecord, ...] = ()

    def list_sku_facts(
        self, as_of: date, sku_keys: Sequence[str] | None = None
    ) -> tuple[SkuCrossModuleFact, ...]:
        return tuple(
            f
            for f in self.facts
            if f.as_of == as_of and (sku_keys is None or f.sku_key in sku_keys)
        )

    def investigate_sales_spike(
        self, sku_key: str, as_of: date
    ) -> tuple[ToolInvestigationRecord, ...]:
        if not self.list_sku_facts(as_of, (sku_key,)):
            return ()
        return tuple(r for r in self.records if r.sku_key == sku_key)


@dataclass(frozen=True)
class GoldenProcurementCase:
    as_of: date
    goal: ProcurementGoal
    port: InMemoryProcurementV2DataPort


def _object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return dict(pairs)


def _row(value: object, keys: str) -> dict[str, object]:
    if not isinstance(value, dict) or set(value) != set(keys.split()):
        raise ValueError(f"Expected fields {keys}")
    return value


def _text(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected nonempty string")
    return value


def _integer(value: object, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError("Invalid integer")
    return value


def _sales(value: object) -> Decimal:
    number = Decimal(_text(value))
    if not number.is_finite() or number < 0:
        raise ValueError("Invalid sales")
    return number


def _fact(value: object, day: date, currency: str) -> SkuCrossModuleFact:
    r = _row(
        value,
        "sku_key daily_sales baseline_daily_sales available_qty unit_cost_cents "
        "unit_profit_cents gross_margin_rate moq carton_qty lead_time_days supplier_id",
    )
    profit = r["unit_profit_cents"]
    rate = r["gross_margin_rate"]
    lead = r["lead_time_days"]
    return SkuCrossModuleFact(
        _text(r["sku_key"]),
        day,
        _sales(r["daily_sales"]),
        _sales(r["baseline_daily_sales"]),
        _integer(r["available_qty"], 0),
        (),
        Money(_integer(r["unit_cost_cents"]), currency),
        None if profit is None else Money(_integer(profit, 0), currency),
        _integer(r["moq"]),
        _integer(r["carton_qty"]),
        None if lead is None else _integer(lead, 0),
        gross_margin_rate=None if rate is None else Decimal(_text(rate)),
        supplier_id=_text(r["supplier_id"]),
        evidence_updated_at=day.isoformat(),
    )


def load_procurement_v2_cases(path: Path = _DEFAULT) -> dict[str, GoldenProcurementCase]:
    root = _row(
        json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_object),
        "as_of horizon_days currency cases",
    )
    day = date.fromisoformat(_text(root["as_of"]))
    currency = _text(root["currency"])
    days = _integer(root["horizon_days"])
    cases = root["cases"]
    if currency not in ("USD", "CNY") or not isinstance(cases, dict) or not cases:
        raise ValueError("Invalid golden suite")
    result = {}
    for name, value in cases.items():
        case = _row(value, "budget_cents facts investigations")
        rows = case["facts"]
        tools = case["investigations"]
        if not isinstance(rows, list) or not rows or not isinstance(tools, list):
            raise ValueError("Invalid rows")
        facts = tuple(_fact(row, day, currency) for row in rows)
        keys = {f.sku_key for f in facts}
        if len(keys) != len(facts):
            raise ValueError("Duplicate snapshot")
        records = []
        for step, entry in enumerate(tools, 1):
            r = _row(entry, "sku_key finding verified evidence_source")
            key = _text(r["sku_key"])
            verified = r["verified"]
            if key not in keys or type(verified) is not bool:
                raise ValueError("Invalid investigation")
            records.append(
                ToolInvestigationRecord(
                    step,
                    "investigate_sales_spike",
                    key,
                    "sales_spike",
                    _text(r["finding"]),
                    _text(r["evidence_source"]),
                    verified,
                )
            )
        goal = ProcurementGoal(
            days,
            Money(_integer(case["budget_cents"]), currency),
            currency,
            PriorityMode.HIGH_PROFIT,
            ProfitMetric.UNIT_CONTRIBUTION_MARGIN,
            False,
            (),
            _text(name),
        )
        result[name] = GoldenProcurementCase(
            day, goal, InMemoryProcurementV2DataPort(facts, tuple(records))
        )
    return result
