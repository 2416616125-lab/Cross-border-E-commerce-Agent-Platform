from dataclasses import replace
from decimal import Decimal

import pytest

from jun_commerce.domain.shared import Money, StopReason
from jun_commerce.domain.supply_chain import (
    SupplierCandidate,
    SupplierCatalogRepository,
    select_supplier,
)
from jun_commerce.infrastructure.repositories.supply_chain_golden import (
    InMemorySupplierCatalogRepository,
    load_supplier_cases,
)

BASE = SupplierCandidate("A", "甲厂", Money(1000, "CNY"), 5, 100, "ok")


def test_acc_013_supplier_catalog() -> None:
    cases = load_supplier_cases()
    catalog: SupplierCatalogRepository = InMemorySupplierCatalogRepository(
        {case.sku_key: case.candidates for case in cases}
    )
    assert {case.id for case in cases} == {"ACC-013", "no_compliant_supplier"}
    assert not catalog.list_candidates("unknown")
    for case in cases:
        result = select_supplier(catalog.list_candidates(case.sku_key))
        assert result.excluded_supplier_ids == case.excluded_supplier_ids
        assert result.stop_reason == case.stop_reason
        if case.id == "ACC-013":
            winner, other = result.rankings
            assert winner == result.selected
            assert winner.supplier_id == case.selected_supplier_id == "SUP-B"
            assert result.stop_reason is None
            assert result.excluded_supplier_ids == ("SUP-C",)
            assert winner.price_score == Decimal("95")
            assert winner.total_score == Decimal("98")
            assert other.supplier_id == "SUP-A"
            assert other.total_score == Decimal("64.5")
            assert "SUP-B" in result.rationale and "98.00" in result.rationale
            assert result.trade_off_note and "降缺货风险" in result.trade_off_note
            assert result.trade_off_note in result.rationale
        else:
            assert result.selected is case.selected_supplier_id is None
            assert result.stop_reason is StopReason.NO_COMPLIANT_SUPPLIER
            assert not result.rankings and result.rationale


def test_filter_before_currency_check_and_normalization() -> None:
    rejected = [
        replace(BASE, supplier_id=str(i), compliance=status, unit_price=Money(1, "USD"))
        for i, status in enumerate(("pending", "failed", "", " OK ", "OK"))
    ]
    for candidates in ([], rejected):
        stopped = select_supplier(candidates)
        assert stopped.stop_reason is StopReason.NO_COMPLIANT_SUPPLIER
        assert stopped.selected is None and not stopped.rankings
    assert select_supplier(rejected).excluded_supplier_ids == ("0", "1", "2", "3", "4")
    result = select_supplier([*rejected, BASE])
    assert result.excluded_supplier_ids == ("0", "1", "2", "3", "4")
    (winner,) = result.rankings
    assert winner.total_score == Decimal("100")


def test_dimension_weights_and_quality_penalty() -> None:
    other = replace(
        BASE,
        supplier_id="B",
        unit_price=Money(2000, "CNY"),
        lead_time_days=20,
        moq=125,
        quality_note="划痕",
    )
    result = select_supplier([other, BASE])
    winner, second = result.rankings
    assert winner.quality_score == Decimal("100")
    assert second.price_score == Decimal("50")
    assert second.lead_time_score == Decimal("25")
    assert second.quality_score == Decimal("60")
    assert second.moq_score == Decimal("80")
    assert second.total_score == Decimal("47.5")
    assert result.trade_off_note is None
    assert "降缺货风险" not in result.rationale


def test_mixed_currency_rejected() -> None:
    with pytest.raises(ValueError, match="currency"):
        select_supplier([BASE, replace(BASE, supplier_id="B", unit_price=Money(1, "USD"))])


def test_rank_before_display_rounding_then_break_ties_by_id() -> None:
    a = replace(BASE, unit_price=Money(100001, "CNY"))
    b = replace(BASE, supplier_id="B", unit_price=Money(100000, "CNY"))
    c = replace(b, supplier_id="C")
    for candidates in ([a, c, b], [b, c, a]):
        result = select_supplier(candidates)
        assert [s.supplier_id for s in result.rankings] == ["B", "C", "A"]
        assert {f"{s.total_score:.2f}" for s in result.rankings} == {"100.00"}
        assert result.rankings[-1].total_score < Decimal("100")


def test_fastest_cheapest_offer_limits_trade_off_claim() -> None:
    slow = replace(BASE, lead_time_days=10, quality_note="划痕")
    fast = replace(BASE, supplier_id="B", quality_note="划痕")
    winner = replace(BASE, supplier_id="C", unit_price=Money(1010, "CNY"))
    result = select_supplier([slow, fast, winner])
    assert result.selected and result.selected.supplier_id == "C"
    assert result.trade_off_note is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("supplier_id", " "),
        ("name", ""),
        ("unit_price", Money(0, "CNY")),
        ("lead_time_days", 0),
        ("moq", -1),
        ("moq", True),
    ],
)
def test_candidate_required_fields(field: str, value: object) -> None:
    with pytest.raises(ValueError):
        replace(BASE, **{field: value})
