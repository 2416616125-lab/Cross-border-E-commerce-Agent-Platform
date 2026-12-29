"""Read-only procurement planning across SKU snapshots."""

import json
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from typing import Protocol, runtime_checkable

from jun_commerce.domain.procurement_v2.models import (
    ProcurementGoal,
    ProcurementV2Result,
    ProfitMetric,
    SkuCrossModuleFact,
)
from jun_commerce.domain.procurement_v2.planner import (
    _missing,
    parse_procurement_goal,
    plan_procurement_v2,
)
from jun_commerce.domain.procurement_v2.ports import ExchangeRatePort, ProcurementV2DataPort
from jun_commerce.domain.shared.fx import ExchangeRate
from jun_commerce.domain.shared.ports import LLMMessage, LLMPort
from jun_commerce.domain.shared.text import unwrap_json_fence
from jun_commerce.domain.supply_chain.models import OpenPurchase


@runtime_checkable
class _PricedPort(Protocol):
    def with_fx(self, fx: ExchangeRate) -> ProcurementV2DataPort: ...


class ProcurementV2GoldenCase(Protocol):
    @property
    def as_of(self) -> date: ...

    @property
    def port(self) -> ProcurementV2DataPort: ...


class UnknownProcurementScenarioError(KeyError):
    """The requested snapshot does not exist."""


class ProcurementV2Service:
    def __init__(
        self,
        data_port: ProcurementV2DataPort,
        llm: LLMPort | None = None,
        default_fx: ExchangeRate | None = None,
        golden_cases: Mapping[str, ProcurementV2GoldenCase] | None = None,
        *,
        default_as_of: date | None = None,
        fx_port: ExchangeRatePort | None = None,
        imported_port_factory: Callable[[str | None], ProcurementV2DataPort | None] | None = None,
    ) -> None:
        self.fx_port = fx_port
        self.imported_port_factory = imported_port_factory
        self._port = data_port
        self._llm = llm
        self._fx = default_fx
        self._cases = dict(golden_cases or {})
        self._default_as_of = default_as_of

    def resolve_fx(self, as_of: date | None = None) -> ExchangeRate | None:
        return (self.fx_port.get_rate("USD", "CNY", as_of) if self.fx_port else None) or self._fx

    def plan(
        self,
        query: str,
        *,
        scenario_id: str | None = None,
        store_name: str | None = None,
        fx_override: ExchangeRate | None = None,
        as_of: date | None = None,
        sku_keys: Sequence[str] | None = None,
        budget_currency: str | None = None,
        profit_metric: ProfitMetric | str | None = None,
        open_purchases: Mapping[str, Sequence[OpenPurchase]] | None = None,
    ) -> ProcurementV2Result:
        port = self._port
        snapshot = self._default_as_of
        if scenario_id is not None:
            case = self._cases.get(scenario_id)
            if case is None:
                raise UnknownProcurementScenarioError(scenario_id)
            port, snapshot = case.port, case.as_of
        elif self.imported_port_factory:
            imported = self.imported_port_factory(store_name)
            if imported is not None:
                port, snapshot = imported, None
        if budget_currency is not None and budget_currency.upper() not in ("CNY", "USD"):
            raise ValueError("Unsupported budget currency")
        metric = ProfitMetric(profit_metric) if profit_metric is not None else None
        goal = parse_procurement_goal(
            query,
            llm=self._llm,
            explicit_budget_currency=budget_currency,
            explicit_profit_metric=metric,
        )
        if goal.clarification_needed:
            return plan_procurement_v2(goal, ())

        fx = fx_override or self.resolve_fx(as_of)
        if fx and isinstance(port, _PricedPort):
            port = port.with_fx(fx)
        facts = port.list_sku_facts(as_of or snapshot or date.today(), sku_keys=sku_keys)
        # The planner investigates complete spikes once, after its snapshot checks.
        return plan_procurement_v2(
            goal,
            facts,
            data_port=port,
            requested_sku_keys=sku_keys,
            fx=fx,
            open_purchases=open_purchases,
            proposed_allocations=self._proposal(goal, facts),
        )

    def _proposal(
        self, goal: ProcurementGoal, facts: Sequence[SkuCrossModuleFact]
    ) -> dict[str, int] | None:
        if self._llm is None or goal.budget_limit is None:
            return None
        # Request-local aliases keep identifiers, evidence and free text out of the prompt.
        aliases = {f"S{i}": f for i, f in enumerate(facts) if not _missing(f, goal.profit_metric)}
        if not aliases:
            return None
        summary = {}
        for alias, fact in aliases.items():
            cost, profit = fact.unit_cost, fact.unit_profit
            if not cost or not profit or cost.currency != profit.currency:
                return None
            if cost.currency != goal.budget_currency:
                return None
            summary[alias] = {
                "daily_sales": str(fact.daily_sales),
                "available": fact.available_qty,
                "cost_cents": cost.cents,
                "profit_cents": profit.cents,
                "gross_margin_rate": str(fact.gross_margin_rate)
                if fact.gross_margin_rate is not None
                else None,
                "moq": fact.moq,
                "carton": fact.carton_qty,
                "lead_days": fact.lead_time_days,
            }
        payload = {
            "days": goal.horizon_days,
            "budget_cents": goal.budget_limit.cents,
            "currency": goal.budget_currency,
            "priority": goal.priority.value,
            "profit_metric": goal.profit_metric,
            "skus": summary,
        }
        prompt = (
            "Propose integer purchase quantities by alias. Return only JSON like "
            '{"allocations":{"S0":10}}. Input: ' + json.dumps(payload)
        )
        try:
            generate = getattr(self._llm, "generate_json", None)
            response = (
                generate(prompt)
                if callable(generate)
                else self._llm.complete((LLMMessage("user", prompt),)).content
            )
            data = (
                json.loads(unwrap_json_fence(response)) if isinstance(response, str) else response
            )
            allocations = data.get("allocations", data) if isinstance(data, dict) else None
            if not isinstance(allocations, dict) or not allocations:
                return None
            proposal = {}
            for key, qty in allocations.items():
                if key not in aliases or type(qty) is not int or not 0 <= qty <= 2**63 - 1:
                    return None
                proposal[aliases[key].sku_key] = qty
            return proposal
        except Exception:
            return None
