import json
from dataclasses import replace

from jun_commerce.domain.procurement_v2.models import ProfitMetric
from jun_commerce.domain.procurement_v2.planner import parse_procurement_goal, plan_procurement_v2
from jun_commerce.infrastructure.llm.stub import StubLLMAdapter
from jun_commerce.infrastructure.repositories.procurement_v2_golden import load_procurement_v2_cases


def _run(name):
    case = load_procurement_v2_cases()[name]
    facts = case.port.list_sku_facts(case.as_of)
    result = plan_procurement_v2(case.goal, facts, data_port=case.port)
    assert result.executed_orders == 0
    assert all(word in result.next_step_note for word in ("PO", "RBAC", "approval"))
    for p in result.plans:
        assert sum(line.line_cost.cents for line in p.lines) == p.total_cost.cents
        assert p.remaining_budget.cents >= 0
        assert p.total_cost.cents + p.remaining_budget.cents == case.goal.budget_limit.cents
        assert p.validation_passed == (result.status == "planned")
    return result


def test_budget_insufficient():
    r = _run("budget_insufficient")
    assert r.recommended_plan_id == r.plans[0].plan_id
    assert len(r.plans) == 2
    p = r.plans[0]
    assert p.total_cost.cents == 10000000
    assert [(line.sku_key, line.order_qty) for line in p.lines] == [("HIGH", 600), ("LOW", 400)]
    assert p.deferred_skus == ("LOW",)
    assert p.lines[1].deferred_qty == 200 and p.lines[1].deferred_risk
    assert p.uncovered_risk_summary and p.total_protected_profit.cents == 560 * 2000 + 400 * 1000


def test_promo_investigation():
    r = _run("sales_spike_promo")
    assert [(i.sku_key, i.verified) for i in r.investigations] == [("SPIKE", True)]
    assert {p.assumption_name: p.total_cost.cents for p in r.plans} == {
        "recent_continuation": 18000000,
        "post_promo_reversion": 12000000,
    }
    assert r.recommended_plan_id.endswith("post_promo_reversion")
    assert "Verified promotion" in r.recommendation_reason
    unverified = _run("sales_spike_unverified")
    assert len(unverified.investigations) == 1 and not unverified.investigations[0].verified
    assert {p.assumption_name for p in unverified.plans} == {"recent_continuation"}
    assert "promotion" not in unverified.recommendation_reason


def test_carton_conflict():
    p = _run("constraint_conflict").plans[0]
    assert p.total_cost.cents == 5950000 and p.remaining_budget.cents == 40000
    assert sum((line.order_qty + line.deferred_qty) * 10000 for line in p.lines) == 5990000
    assert p.replan_rounds == 1
    assert {i.code for i in p.validation_issues} == {"carton_violation", "budget_exceeded"}
    assert [line.order_qty for line in p.lines] == [590, 5]
    r = _run("constraint_infeasible")
    assert r.status == "infeasible" and r.recommended_plan_id is None
    assert all(not p.lines and not p.total_cost.cents for p in r.plans)
    assert "minimum_batch_unaffordable" in {i.code for i in r.plans[0].validation_issues}


def test_missing_inputs():
    mixed = _run("missing_data")
    missing = _run("all_missing")
    assert mixed.status == "planned"
    assert all([line.sku_key for line in p.lines] == ["HIGH"] for p in mixed.plans)
    assert missing.status == "incomplete_data" and not missing.plans
    for r in (mixed, missing):
        assert r.affected_missing_skus == ("NO_PROFIT", "NO_LEAD")
        assert "unit_profit" in r.missing_data_details[0]
        assert "lead_time_days" in r.missing_data_details[1]


def test_margin_priority_and_arrival_window():
    case = load_procurement_v2_cases()["budget_insufficient"]
    gross = replace(case.goal, profit_metric=ProfitMetric.GROSS_MARGIN_RATE)
    result = plan_procurement_v2(gross, case.port.facts)
    assert [(line.sku_key, line.order_qty) for line in result.plans[0].lines] == [
        ("LOW", 600),
        ("HIGH", 400),
    ]
    goal = replace(case.goal, horizon_days=1)
    (high,) = case.port.list_sku_facts(case.as_of, ["HIGH"])
    for lead in (0, 1, 2):
        result = plan_procurement_v2(
            goal, [replace(high, lead_time_days=lead)], requested_sku_keys=["HIGH"]
        )
        assert result.executed_orders == 0
        for option in result.plans:
            (line,) = option.lines
            assert line.order_qty == 20
            assert option.total_protected_profit == line.expected_profit
            assert line.expected_profit.cents == (0 if lead else 20 * high.unit_profit.cents)
            if lead:
                assert "late arrival" in line.deferred_risk
                assert line.deferred_risk in option.uncovered_risk_summary


def test_conversational_goal_matches_budget_insufficient():
    case = load_procurement_v2_cases()["budget_insufficient"]
    expected = _run("budget_insufficient")
    query = (
        "下个月旺季来了，帮我看看未来30天哪些高利润爆款要补货，"
        "采购预算控制在10万人民币以内，按单位贡献利润给我一个方案"
    )
    fields = dict(
        horizon_days=30,
        budget_limit=100000,
        budget_currency="CNY",
        priority="high_profit",
        profit_metric="unit_contribution_margin",
    )
    spy = StubLLMAdapter(responses=[json.dumps(fields)])
    for model in (spy, None):
        goal = parse_procurement_goal(query, llm=model)
        result = plan_procurement_v2(
            goal, case.port.list_sku_facts(case.as_of), data_port=case.port
        )
        assert result.status == "planned" and result.executed_orders == 0
        assert result.recommended_plan_id == expected.recommended_plan_id
        assert result.plans == expected.plans
    assert len(spy.calls) == 1
