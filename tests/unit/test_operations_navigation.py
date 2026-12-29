from jun_commerce.interfaces.web.presentation import (
    ADS,
    PROFIT,
    scenarios,
    search_results,
    sections,
)


def test_operators_find_one_destination_per_job_without_tool_tabs():
    grants = {"profit:reconcile", "ads:operate"}
    for module, jobs in ((PROFIT, ["利润核算", "结算对账"]), (ADS, ["投放分析", "优化跟进"])):
        assert scenarios(module, grants) == {name: [name] for name in jobs}
        assert sections(module, set()) == []
    for query, job in (
        ("订单利润桥", "利润核算"),
        ("退款成本核验", "利润核算"),
        ("敏感性分析", "利润核算"),
        ("月末复核", "结算对账"),
        ("品牌词", "投放分析"),
        ("库存联防", "优化跟进"),
    ):
        assert [t for _, t in search_results([PROFIT, ADS], grants, query)] == [job]
