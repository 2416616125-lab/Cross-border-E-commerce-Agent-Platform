from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal
from unittest.mock import Mock, patch

from jun_commerce.domain.procurement_v2 import planner
from jun_commerce.domain.procurement_v2.models import PriorityMode, ProfitMetric, SkuCrossModuleFact
from jun_commerce.domain.procurement_v2.planner import (
    _budget_evidence,
    detect_sales_spikes,
    parse_procurement_goal,
    plan_procurement_v2,
    validate_plan_constraints,
)
from jun_commerce.domain.shared.fx import ExchangeRate
from jun_commerce.domain.shared.money import Money
from jun_commerce.domain.shared.ports import LLMResponse
from jun_commerce.domain.supply_chain.models import InTransitShipment, OpenPurchase
from jun_commerce.domain.supply_chain.replenishment import (
    InTransitConflictError,
    NegativeInTransitError,
)

DAY = date(2026, 1, 1)
QUERY = "未来30天 预算10万元 高利润 单位贡献利润"
FACT = SkuCrossModuleFact(
    "A",
    DAY,
    Decimal(2),
    Decimal(1),
    4,
    (),
    Money(200, "CNY"),
    Money(10, "CNY"),
    1,
    1,
    2,
    supplier_id="S",
)


def test_proposal_cannot_buy_outstanding_units_again_or_count_them_as_stock():
    result = plan_procurement_v2(
        parse_procurement_goal(QUERY),
        [FACT],
        open_purchases={"A": [OpenPurchase("po", 50, True)]},
        proposed_allocations={"A": 56},
    )
    assert result.plans[0].validation_issues[0].code == "open_purchase_conflict"
    for plan in result.plans:
        (line,) = plan.lines
        assert line.open_purchase_qty == 50 and line.order_qty == 6
        assert line.days_of_cover_before == 2 and line.deferred_qty == 0
        assert line.line_cost.cents == 1200


def test_goal_units_and_clarifications():
    g = parse_procurement_goal(QUERY)
    assert g.horizon_days == 30 and g.budget_limit == Money(10000000, "CNY")
    assert g.priority == PriorityMode.HIGH_PROFIT and not g.clarification_needed
    q = "未来 30 天 预算 10 万 高利润"
    assert len(parse_procurement_goal(q).clarification_questions) == 2
    explicit = parse_procurement_goal(
        q, explicit_budget_currency="USD", explicit_profit_metric=ProfitMetric.GROSS_MARGIN_RATE
    )
    assert explicit.budget_limit == Money(10000000, "USD") and not explicit.clarification_needed
    assert parse_procurement_goal("10天 预算20美元 毛利率").budget_limit == Money(2000, "USD")
    assert parse_procurement_goal("10天 20天 10万元 USD 毛利率").clarification_needed
    assert parse_procurement_goal("-1天 -20元 毛利率").clarification_needed


class Recorder:
    def __init__(self, **overrides):
        self.calls = []
        self.fields = dict(
            horizon_days=30,
            budget_limit=100000,
            budget_currency="CNY",
            priority="high_profit",
            profit_metric="unit_contribution_margin",
        )
        self.fields.update(overrides)

    def generate_json(self, prompt):
        self.calls.append(prompt)
        return self.fields


def test_independent_grounding_and_privacy():
    for key, value in (
        ("horizon_days", 90),
        ("budget_limit", 999),
        ("budget_currency", "USD"),
        ("profit_metric", "gross_margin_rate"),
    ):
        model = Recorder(**{key: value})
        goal = parse_procurement_goal(QUERY + " 邮箱 test45@example.com", llm=model)
        assert len(model.calls) == 1
        assert "test45" not in model.calls[0] and "example.com" not in model.calls[0]
        assert goal.clarification_needed and getattr(goal, key) is None
        assert len(goal.clarification_questions) == 1
    assert not parse_procurement_goal(QUERY, llm=Recorder()).clarification_needed


def test_priority_requires_unique_text_and_matching_extraction():
    for phrase, raw in (
        ("低缺货风险", None),
        ("低缺货风险", "high_profit"),
        ("均衡", None),
        ("高利润 低缺货风险", "high_profit"),
        ("", "high_profit"),
        ("", "low_stockout_risk"),
        ("", "invalid"),
    ):
        query = f"30天 采购预算100000元 {phrase} 单位贡献利润"
        model = Recorder(priority=raw)
        goal = parse_procurement_goal(query, llm=model)
        assert len(model.calls) == 1
        assert goal.clarification_questions == ("请确认保障优先级（高利润、低缺货风险或均衡）。",)
        assert goal.clarification_needed and goal.budget_limit is None
        result = plan_procurement_v2(goal, [FACT])
        assert result.status == "needs_clarification" and not result.plans
        assert result.executed_orders == 0


def test_priority_conflict_offline_and_balanced_default():
    conflict = parse_procurement_goal(QUERY + " 均衡")
    assert conflict.clarification_needed and conflict.budget_limit is None
    for phrase, raw in (("", None), ("", "balanced"), ("均衡", "balanced")):
        goal = parse_procurement_goal(
            f"30天 采购预算100000元 {phrase} 单位贡献利润", llm=Recorder(priority=raw)
        )
        assert not goal.clarification_needed and goal.priority == PriorityMode.BALANCED
        assert goal.budget_limit == Money(10_000_000, "CNY")


def test_privacy_denial_blocks_even_verified_goal():
    denied = replace(planner.analyze_privacy(QUERY), sanitized_export_allowed=False)
    model = Recorder()
    with patch.object(planner, "analyze_privacy", return_value=denied):
        goal = parse_procurement_goal(QUERY, llm=model)
    assert not model.calls
    assert goal.raw_request == "[redacted_unverified_input]"
    assert goal.clarification_needed and goal.budget_limit is None
    assert QUERY not in str(goal.clarification_questions)


def test_shared_port_malformed_fallback():
    calls = []

    class Broken:
        def complete(self, messages):
            calls.append(messages)
            return LLMResponse("{")

    assert parse_procurement_goal(QUERY + " test@example.com", llm=Broken()).budget_limit == Money(
        10000000, "CNY"
    )

    assert len(calls) == 1 and len(calls[0]) == 1
    assert "example.com" not in calls[0][0].content


def test_spike_requires_evidence():
    assert detect_sales_spikes(
        [
            FACT,
            *[
                replace(FACT, baseline_daily_sales=b)
                for b in (None, Decimal(0), Decimal(-1), Decimal(2))
            ],
        ]
    ) == (FACT,)
    r = plan_procurement_v2(
        parse_procurement_goal(QUERY), [replace(FACT, promo_active=True, promo_ending_soon=True)]
    )
    assert {p.assumption_name for p in r.plans} == {"recent_continuation"}


def test_stockout_precedes_late_arrival():
    late = InTransitShipment("late", 20, DAY + timedelta(days=4), True)
    pending = InTransitShipment("pending", 100, DAY, False)
    f = replace(FACT, in_transit=(late, late, pending))
    line = plan_procurement_v2(parse_procurement_goal(QUERY), [f]).plans[0].lines[0]
    assert line.order_qty == 36 and line.estimated_stockout_date == DAY + timedelta(days=1)
    for qty, error in ((-1, NegativeInTransitError), (5, InTransitConflictError)):
        try:
            plan_procurement_v2(
                parse_procurement_goal(QUERY),
                [replace(f, in_transit=(late, replace(late, qty=qty)))],
            )
        except error:
            continue
        raise AssertionError("Shipment validation skipped")


def test_fractional_fx_and_missing_rate():
    goal = replace(parse_procurement_goal(QUERY), budget_limit=Money(14, "CNY"))
    usd = replace(FACT, unit_cost=Money(1, "USD"), unit_profit=Money(2, "USD"))
    fx = ExchangeRate(Decimal("7.01"), DAY, "fixture")
    assert (
        validate_plan_constraints([usd], {"A": 2}, goal.budget_limit, fx=fx)[0].code
        == "budget_exceeded"
    )
    line = plan_procurement_v2(goal, [usd], fx=fx).plans[0].lines[0]
    assert line.order_qty == 1 and line.expected_profit == Money(14, "CNY")
    for invalid in (usd, replace(usd, unit_profit=Money(1, "EUR"))):
        result = plan_procurement_v2(goal, [invalid], fx=None if invalid is usd else fx)
        assert result.status == "infeasible" and result.recommendation_reason == "currency_mismatch"


def test_invalid_proposal_and_ties():
    goal = replace(parse_procurement_goal(QUERY), budget_limit=Money(2000, "CNY"))
    facts = [replace(FACT, sku_key="B"), FACT]
    r = plan_procurement_v2(goal, facts, proposed_allocations={"B": -5, "X": 1})
    p = r.plans[0]
    assert p.replan_rounds == 1 and p.lines[0].sku_key == "A" and p.lines[0].order_qty == 10
    assert {i.code for i in p.validation_issues} == {"invalid_allocation"}
    assert (
        validate_plan_constraints(facts, {"A": 6, "B": 6}, goal.budget_limit)[0].code
        == "budget_exceeded"
    )
    assert plan_procurement_v2(goal, facts, max_replan_rounds=0).status == "infeasible"


def test_hard_constraints_and_gaps():
    goal = parse_procurement_goal(QUERY)
    for bad in (
        replace(FACT, supplier_compliant=False),
        replace(FACT, lead_time_days=-1),
        replace(FACT, unit_cost=Money(0, "CNY")),
    ):
        assert plan_procurement_v2(goal, [bad]).status == "infeasible"
    for key in (
        "daily_sales",
        "unit_cost",
        "unit_profit",
        "available_qty",
        "moq",
        "carton_qty",
        "lead_time_days",
    ):
        r = plan_procurement_v2(goal, [replace(FACT, **{key: None})])
        assert r.status == "incomplete_data" and key in r.missing_data_details[0]


def test_inverse_fx_exact_budget_and_carton_boundary():
    goal = replace(
        parse_procurement_goal(QUERY), budget_currency="USD", budget_limit=Money(1, "USD")
    )
    fx = ExchangeRate(Decimal(3), DAY, "fixture")
    f = replace(FACT, unit_cost=Money(1, "CNY"))
    option = plan_procurement_v2(goal, [f], fx=fx).plans[0]
    assert option.lines[0].order_qty == 3 and option.total_cost == goal.budget_limit
    assert not validate_plan_constraints([f], {"A": 3}, goal.budget_limit, fx=fx)
    carton = replace(f, carton_qty=2)
    issues = validate_plan_constraints([carton], {"A": 3}, goal.budget_limit, fx=fx)
    assert {i.code for i in issues} == {"budget_exceeded", "carton_violation"}


def test_risk_and_profit_priorities_diverge():
    goal = replace(parse_procurement_goal(QUERY), budget_limit=Money(2000, "CNY"))
    urgent = replace(FACT, sku_key="B", available_qty=0, unit_profit=Money(5, "CNY"))
    low_risk = replace(goal, priority=PriorityMode.LOW_STOCKOUT_RISK)
    tied = plan_procurement_v2(low_risk, [urgent, FACT])
    assert tied.recommended_plan_id == tied.plans[0].plan_id

    # A cheaper urgent SKU lets the same budget cover more units at lower profit.
    facts = [replace(urgent, unit_cost=Money(100, "CNY"), unit_profit=Money(4, "CNY")), FACT]
    result = plan_procurement_v2(goal, facts)
    high, risk = result.plans
    assert result.recommended_plan_id == high.plan_id
    assert high.lines[0].sku_key == "A" and risk.lines[0].sku_key == "B"
    assert high.total_protected_profit.cents > risk.total_protected_profit.cents
    assert sum(line.deferred_qty for line in risk.lines) < sum(
        line.deferred_qty for line in high.lines
    )
    r = plan_procurement_v2(low_risk, facts)
    assert r.recommended_plan_id == risk.plan_id


def test_clarification_and_missing_gaps_prevent_planning():
    unclear = parse_procurement_goal("未来30天 10万")
    result = plan_procurement_v2(unclear, [FACT], proposed_allocations={"A": 10})
    assert result.status == "needs_clarification" and not result.plans
    for f in (
        replace(FACT, data_gaps=("snapshot",)),
        replace(FACT, moq=0),
        replace(FACT, carton_qty=-1),
    ):
        r = plan_procurement_v2(parse_procurement_goal(QUERY), [f])
        assert r.affected_missing_skus == ("A",) and not r.plans


def test_low_risk_recommendation_counts_stockouts_after_planned_arrivals():
    from jun_commerce.infrastructure.repositories.procurement_v2_golden import (
        load_procurement_v2_cases,
    )

    case = load_procurement_v2_cases()["constraint_conflict"]
    goal = parse_procurement_goal("30天 采购预算59000元 低缺货风险 单位贡献利润")
    assert goal.priority == PriorityMode.LOW_STOCKOUT_RISK
    result = plan_procurement_v2(
        goal,
        case.port.list_sku_facts(case.as_of),
        data_port=case.port,
        proposed_allocations={"BOX": 570, "SMALL": 10},
    )
    options = {p.name: p for p in result.plans}
    proposed = options["proposed"]
    lines = {line.sku_key: line for line in proposed.lines}
    assert lines["SMALL"].estimated_stockout_date is None
    assert lines["SMALL"].deferred_risk is None
    assert lines["BOX"].estimated_stockout_date == DAY
    assert proposed.uncovered_risk_summary == (lines["BOX"].deferred_risk,)
    assert proposed.total_cost.cents == 5_800_000
    assert proposed.total_protected_profit.cents == 1_130_000
    for rule in (options["balanced_risk"], options["high_profit_priority"]):
        baseline = {line.sku_key: line for line in rule.lines}
        assert baseline["SMALL"].order_qty == 0
        assert baseline["SMALL"].estimated_stockout_date == date(2026, 1, 25)
        assert baseline["BOX"].estimated_stockout_date == DAY
        assert rule.total_cost.cents == 5_900_000
        assert rule.total_protected_profit.cents == 1_120_000
    assert result.recommended_plan_id == proposed.plan_id
    assert result.executed_orders == 0


def test_low_risk_uses_unmet_demand_after_arrival():
    from jun_commerce.infrastructure.repositories.procurement_v2_golden import (
        load_procurement_v2_cases,
    )

    case = load_procurement_v2_cases()["budget_insufficient"]
    result = plan_procurement_v2(
        parse_procurement_goal("30天 采购预算100000元 低缺货风险 单位贡献利润"),
        case.port.list_sku_facts(case.as_of),
        data_port=case.port,
        proposed_allocations={"LOW": 420, "HIGH": 570},
    )
    options = {p.name: p for p in result.plans}
    assert result.executed_orders == 0
    assert result.recommended_plan_id == options["proposed"].plan_id
    for name, cost, profit, deferred, unmet in (
        ("proposed", 9_900_000, 1_540_000, 210, 220),
        ("balanced_risk", 10_000_000, 1_520_000, 200, 240),
        ("high_profit_priority", 10_000_000, 1_520_000, 200, 240),
    ):
        plan = options[name]
        assert plan.total_cost.cents == cost
        assert plan.total_protected_profit.cents == profit
        assert sum(line.deferred_qty for line in plan.lines) == deferred
        assert sum(600 - min(560, line.order_qty) for line in plan.lines) == unmet
        assert (
            f"{plan.plan_id}: cost {cost}, protected profit {profit}, "
            f"stockout SKUs 2, unmet demand {unmet}"
        ) in result.recommendation_reason


def test_low_risk_prefers_less_unmet_demand_even_when_profit_is_lower():
    from jun_commerce.infrastructure.repositories.procurement_v2_golden import (
        load_procurement_v2_cases,
    )

    case = load_procurement_v2_cases()["budget_insufficient"]
    result = plan_procurement_v2(
        parse_procurement_goal("30天 采购预算100000元 低缺货风险 单位贡献利润"),
        case.port.list_sku_facts(case.as_of),
        data_port=case.port,
        proposed_allocations={"LOW": 560, "HIGH": 430},
    )
    options = {p.name: p for p in result.plans}
    assert options["proposed"].total_protected_profit.cents == 1_420_000
    assert options["balanced_risk"].total_protected_profit.cents == 1_520_000
    assert "stockout SKUs 2, unmet demand 210" in result.recommendation_reason
    assert result.recommended_plan_id == options["proposed"].plan_id
    assert result.executed_orders == 0


def test_balanced_recommendation_compares_simulated_profits_at_equal_stockout_count():
    from jun_commerce.infrastructure.repositories.procurement_v2_golden import (
        load_procurement_v2_cases,
    )

    cases = load_procurement_v2_cases()
    goal = parse_procurement_goal("30天 采购预算10万元 单位贡献利润")
    assert goal.priority == PriorityMode.BALANCED
    for scenario, proposal, rule, winner in (
        ("sales_spike_unverified", 2_000_000, 1_920_000, "proposed"),
        ("budget_insufficient", 1_440_000, 1_520_000, "balanced_risk"),
    ):
        case = cases[scenario]
        facts = case.port.list_sku_facts(case.as_of)
        result = plan_procurement_v2(
            goal,
            facts,
            data_port=case.port,
            proposed_allocations={facts[0].sku_key: 560, facts[1].sku_key: 440},
        )
        options = {p.name: p for p in result.plans}
        assert options["proposed"].total_protected_profit.cents == proposal
        assert options["balanced_risk"].total_protected_profit.cents == rule
        assert (
            len(
                {
                    (
                        p.total_cost.cents,
                        sum(line.deferred_qty for line in p.lines),
                        sum(line.estimated_stockout_date is not None for line in p.lines),
                    )
                    for p in result.plans
                }
            )
            == 1
        )
        assert result.recommended_plan_id == options[winner].plan_id
        assert result.executed_orders == 0


def test_valid_proposal_cannot_replace_priority_comparison():
    goal = replace(parse_procurement_goal(QUERY), budget_limit=Money(2000, "CNY"))
    lower = replace(FACT, sku_key="B", unit_profit=Money(1, "CNY"))
    r = plan_procurement_v2(goal, [lower, FACT], proposed_allocations={"B": 10})
    options = {p.name: p for p in r.plans}
    assert options["proposed"].total_protected_profit.cents == 10
    assert options["high_profit_priority"].total_protected_profit.cents == 100
    assert r.recommended_plan_id == options["high_profit_priority"].plan_id


def test_whole_query_coverage_before_planning():
    class Empty:
        def generate_json(self, prompt):
            return ""

    class Unavailable:
        def generate_json(self, prompt):
            raise RuntimeError

    for query in (
        "30天 上月 采购预算10万元 单位贡献利润",
        "30天 物流 预算10万元 单位贡献利润",
        "30天 采购预算10万元，尚未确定 单位贡献利润",
        "30天 采购预算10万元左右 单位贡献利润",
        "30天 预算10万左右 单位贡献利润",
    ):
        for model in (None, Empty(), Recorder(priority="balanced"), Unavailable()):
            goal = parse_procurement_goal(
                query,
                llm=model,
                explicit_budget_currency="CNY",
                explicit_profit_metric=ProfitMetric.UNIT_CONTRIBUTION_MARGIN,
            )
            assert goal.clarification_needed
            assert goal.budget_limit is None
            assert goal.raw_request == "[redacted_unverified_input]"
            if isinstance(model, Recorder):
                assert not model.calls
            assert (
                "输入包含未确认的限定或附加上下文，请仅提供明确的本次采购周期、预算金额及币种和利润指标。"
                in goal.clarification_questions
            )
            result = plan_procurement_v2(goal, [FACT])
            assert result.status == "needs_clarification" and not result.plans
            assert result.executed_orders == 0


def test_free_form_notes_allow_extraction():
    for query in (f"附注；{QUERY}", f"{QUERY}\n附注"):
        model = Recorder()
        assert parse_procurement_goal(query, llm=model).budget_limit == Money(10000000, "CNY")
        assert len(model.calls) == 1


def test_sales_quantity_is_not_a_budget_and_unverified_context_blocks_the_cap():
    query = "最近销量10万件，未来30天采购预算50000元，按单位贡献利润"
    assert _budget_evidence(query) == (Decimal("50000"), {"CNY"}, False)
    assert parse_procurement_goal(query).budget_limit == Money(5000000, "CNY")
    model = Recorder(priority=None, budget_limit=50000)
    assert parse_procurement_goal(query, llm=model).budget_limit == Money(5000000, "CNY")
    for text in (query, query.replace("采购预算50000元", "")):
        goal = parse_procurement_goal(text, llm=Recorder(priority=None))
        assert goal.clarification_needed and goal.budget_limit is None


def test_verified_goal_clauses_preserve_decimal_and_contact():
    goal = parse_procurement_goal(
        "30天 本次采购预算10.25万元；均衡补货，按单件贡献利润。contact: [email]"
    )
    assert not goal.clarification_needed
    assert goal.budget_limit == Money(10250000, "CNY")


def test_budget_requires_contiguous_evidence():
    for phrase in (
        "广告预算10万元，采购预算待定",
        "物流预算10万元",
        "上月采购预算10万元，本月采购预算未定",
        "预算10万元，采购预算待定",
        "本次预算10万元 本期采购预算20万元",
        "销售额10万元",
        "预算10万新加坡元",
        "10万人民币",
        "人民币10万",
        "USD 10000",
        "10000美元",
        "采购预算控制在 10 万以内 CNY",
        "预算10万欧元",
        "销量10万件 人民币",
        "预算10 万 箱 CNY",
        "预算10万元 USD",
        "预算10万元 预算20万元",
    ):
        goal = parse_procurement_goal(f"30天 {phrase} 单位贡献利润")
        assert goal.clarification_needed and goal.budget_limit is None
        assert not plan_procurement_v2(goal, [FACT]).plans
    mixed = parse_procurement_goal(
        "30天 本次采购预算10万元\n预算待定 单位贡献利润", explicit_budget_currency="CNY"
    )
    assert mixed.clarification_needed and mixed.budget_limit is None
    assert mixed.budget_currency is None
    for unit in ("SGD", "件", "%", "台", "泰铢"):
        invalid = parse_procurement_goal(
            f"30天 预算10万{unit} 毛利率", explicit_budget_currency="CNY"
        )
        assert invalid.clarification_needed and invalid.budget_currency is None
        assert invalid.budget_limit is None
    assert parse_procurement_goal(QUERY, explicit_budget_currency="USD").clarification_needed
    unsupported = parse_procurement_goal("30天 预算10万GBP 毛利率", explicit_budget_currency="CNY")
    assert unsupported.clarification_needed and "不支持" in "".join(
        unsupported.clarification_questions
    )
    for phrase in (
        "预算10万元",
        "本次预算10万元 本期采购预算100000元",
        "预算10万人民币",
        "预算人民币10万",
        "采购预算控制在 CNY 10 万以内",
        "采购预算控制在10万元以内",
        "采购预算10万元以下",
    ):
        assert parse_procurement_goal(f"30天 {phrase} 单位贡献利润").budget_limit == Money(
            10000000, "CNY"
        )
    for phrase in ("预算10000 USD", "预算USD 10000", "预算10000美元"):
        assert parse_procurement_goal(f"30天 {phrase} 单位贡献利润").budget_limit == Money(
            1000000, "USD"
        )


def test_metric_changes_ranking_and_required_data():
    goal = parse_procurement_goal(QUERY)
    a = replace(FACT, gross_margin_rate=Decimal("0.1"))
    b = replace(FACT, sku_key="B", unit_profit=Money(5, "CNY"), gross_margin_rate=Decimal("0.4"))
    assert plan_procurement_v2(goal, [a, b]).plans[0].lines[0].sku_key == "A"
    gross = replace(goal, profit_metric=ProfitMetric.GROSS_MARGIN_RATE)
    assert plan_procurement_v2(gross, [a, b]).plans[0].lines[0].sku_key == "B"
    limited = replace(gross, budget_limit=Money(2000, "CNY"))
    comparison = plan_procurement_v2(limited, [a, b], proposed_allocations={"A": 10})
    options = {p.name: p for p in comparison.plans}
    assert options["proposed"].total_protected_profit.cents == 100
    assert options["high_profit_priority"].total_protected_profit.cents == 50
    assert comparison.recommended_plan_id == options["high_profit_priority"].plan_id
    result = plan_procurement_v2(gross, [FACT, b])
    assert result.affected_missing_skus == ("A",)
    assert "gross_margin_rate" in result.missing_data_details[0]
    assert [line.sku_key for line in result.plans[0].lines] == ["B"]
    for rate in ("-0.1", "1.01", "NaN"):
        try:
            replace(FACT, gross_margin_rate=Decimal(rate))
        except ValueError:
            continue
        raise AssertionError("Invalid gross margin accepted")


def test_requested_snapshots_are_accounted_for():
    goal = parse_procurement_goal(QUERY)
    high = replace(FACT, sku_key="HIGH")
    mixed = plan_procurement_v2(
        goal, [high], requested_sku_keys=["HIGH", "UNKNOWN", "OTHER", "UNKNOWN"]
    )
    assert mixed.affected_missing_skus == ("UNKNOWN", "OTHER")
    assert "UNKNOWN" in mixed.missing_data_details[0]
    assert mixed.plans[0].lines[0].sku_key == "HIGH"
    absent = plan_procurement_v2(goal, [], requested_sku_keys=["UNKNOWN"])
    assert absent.status == "incomplete_data" and absent.affected_missing_skus == ("UNKNOWN",)


def test_fulfillment_does_not_backfill_lost_sales():
    goal = replace(parse_procurement_goal(QUERY), horizon_days=4)
    shipment = InTransitShipment("confirmed", 2, DAY + timedelta(days=3), True)
    fact = replace(FACT, available_qty=0, in_transit=(shipment, shipment), safety_days=2)
    line = plan_procurement_v2(goal, [fact]).plans[0].lines[0]
    assert line.order_qty == 10
    assert line.expected_profit == Money(20, "CNY")
    fractional = replace(fact, daily_sales=Decimal("0.05"), in_transit=(), lead_time_days=3)
    assert plan_procurement_v2(goal, [fractional]).plans[0].lines[0].expected_profit.cents == 1


def test_goal_explicit_fields_require_agreement():
    unit = ProfitMetric.UNIT_CONTRIBUTION_MARGIN
    gross = ProfitMetric.GROSS_MARGIN_RATE
    base = "30天 采购预算100000元 高利润"
    query = base + " 单位贡献利润"
    for text, explicit, model in (
        (query, gross, None),
        (query, gross, Recorder()),
        (base + " 毛利率", unit, None),
        (query + " 毛利率", unit, Recorder()),
        (query, unit, Recorder(profit_metric=None)),
        (query, unit, Recorder(profit_metric=gross.value)),
        (base, gross, Recorder()),
    ):
        goal = parse_procurement_goal(text, explicit_profit_metric=explicit, llm=model)
        assert goal.clarification_needed and goal.profit_metric is None
        assert goal.budget_limit is None
    for text, explicit, expected in (
        (query, None, unit),
        (query, unit, unit),
        (base, gross, gross),
    ):
        model = Recorder(profit_metric=unit.value if text == query else None)
        goal = parse_procurement_goal(text, explicit_profit_metric=explicit, llm=model)
        assert not goal.clarification_needed and goal.profit_metric == expected
        assert goal.budget_limit == Money(10000000, "CNY")


def test_explicit_currency_cannot_override_conflicting_extraction():
    for query in (QUERY, "30天 采购预算100000 高利润 单位贡献利润"):
        goal = parse_procurement_goal(
            query, explicit_budget_currency="CNY", llm=Recorder(budget_currency="USD")
        )
        assert goal.clarification_needed and goal.budget_currency is None
        assert goal.budget_limit is None


def test_verified_metric_case_agreement_before_allocation():
    unit = ProfitMetric.UNIT_CONTRIBUTION_MARGIN
    gross = ProfitMetric.GROSS_MARGIN_RATE
    for token, expected, conflicting in (
        ("UNIT_CONTRIBUTION_MARGIN", unit, gross),
        ("Gross_Margin_Rate", gross, unit),
    ):
        query = f"30天 采购预算100000元 高利润 {token}"
        for response in (None, "", RuntimeError(), Recorder(profit_metric=None).fields):
            model = None
            if response is not None:
                model = Mock(spec=["generate_json"])
                model.generate_json.side_effect = [response]
            goal = parse_procurement_goal(query, explicit_profit_metric=conflicting, llm=model)
            if model is not None:
                model.generate_json.assert_called_once()
            assert goal.clarification_needed and goal.profit_metric is None
            assert goal.budget_limit is None
            with patch.object(planner, "_fit") as fit:
                result = plan_procurement_v2(goal, [FACT])
            fit.assert_not_called()
            assert result.status == "needs_clarification" and not result.plans
            assert result.executed_orders == 0

        for explicit in (None, expected):
            goal = parse_procurement_goal(query, explicit_profit_metric=explicit)
            assert goal.profit_metric == expected and not goal.clarification_needed
            result = plan_procurement_v2(goal, [replace(FACT, gross_margin_rate=Decimal("0.3"))])
            assert result.status == "planned" and result.plans
            assert result.executed_orders == 0


def test_horizon_conflict_blocks_allocation_across_extraction_paths():
    suffix = " 采购预算100000元 高利润 单位贡献利润"
    for response in (None, "", RuntimeError(), Recorder().fields):
        model = None
        if response is not None:
            model = Mock(spec=["generate_json"])
            model.generate_json.side_effect = [response]
        goal = parse_procurement_goal("30天.7天" + suffix, llm=model)
        if model is not None:
            model.generate_json.assert_called_once()
        assert goal.clarification_needed and goal.horizon_days is None
        assert goal.budget_limit is None
        with patch.object(planner, "_fit") as fit:
            result = plan_procurement_v2(goal, [FACT])
        fit.assert_not_called()
        assert result.status == "needs_clarification" and not result.plans
        assert result.executed_orders == 0

    for horizon, days in (("30天.30天", 30), ("7天", 7)):
        goal = parse_procurement_goal(horizon + suffix)
        assert goal.horizon_days == days and not goal.clarification_needed
        result = plan_procurement_v2(goal, [FACT])
        assert result.status == "planned" and result.plans
        assert result.executed_orders == 0
