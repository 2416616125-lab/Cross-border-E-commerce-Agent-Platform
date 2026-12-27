import streamlit as st

from jun_commerce.interfaces.api import schemas as s
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.app import operation
from jun_commerce.interfaces.web.charts import build_ads_funnel_bar


def _funnel(client: WorkbenchApiClient) -> None:
    cases = {
        "异常下钻": "drilldown_anomaly_case",
        "加权汇总": "acc_034_weighted_vs_row_avg",
        "币种与归因窗口": "acc_035_grouping_and_blocking",
        "零分母": "acc_042_zero_denominators",
    }
    case = st.selectbox("广告场景", list(cases))
    result = client.ads_funnel(cases[case])
    groups = result["groups"]
    st.caption(f"观察截止日 {result['observation_cutoff']} · 零分母指标显示 N/A")
    if result["blocked_records"]:
        st.warning("部分记录已阻断，不参与汇总。")
        st.dataframe(result["blocked_records"], hide_index=True)
    st.plotly_chart(build_ads_funnel_bar(groups))
    st.dataframe(
        [{k: "N/A" if v is None else v for k, v in group.items()} for group in groups],
        hide_index=True,
    )

    with st.form("drilldown"):
        st.caption("沿用当前场景和观察截止日，按广告活动和维度下钻。")
        campaign = st.text_input(
            "广告活动", "campaign-A" if case == "异常下钻" else "", key=f"campaign-{case}"
        )
        dimension = st.selectbox("下钻维度", ["keywords", "search-terms", "placement"])
        sku = st.text_input("限定 SKU")
        selected = st.selectbox(
            "币种与归因窗口",
            groups,
            format_func=lambda g: f"{g['currency']} · {g['attribution_window_days']} 天",
        )
        if st.form_submit_button("异常下钻") and selected:
            detail = client.ads_drilldown(
                campaign,
                dimension,
                case_id=cases[case],
                observation_cutoff=result["observation_cutoff"],
                sku=sku or None,
                currency=selected["currency"],
                attribution_window_days=selected["attribution_window_days"],
            )
            st.json(detail)


def ads(client: WorkbenchApiClient) -> None:
    funnel, diagnosis, quality, experiment = st.tabs(
        [
            "漏斗与异常下钻",
            "诊断与模式、盈亏平衡、库存联防",
            "品牌拆分、搜索词与数据质量",
            "实验单建议",
        ]
    )
    with funnel:
        _funnel(client)
    with diagnosis:
        operation("漏斗诊断", s.AdsFunnelRequest, client.ads_diagnose)
        operation("经营模式决策", s.AdsModeRequest, client.ads_mode_decision)
        operation("盈亏平衡", s.AdsBreakevenRequest, client.ads_breakeven)
        operation("库存联防", s.AdsInventoryCardRequest, client.ads_inventory_card)
    with quality:
        operation(
            "品牌拆分", s.AdsBrandSplitRequest, client.ads_brand_split, {"brand_terms": ["desk"]}
        )
        operation("搜索词审核", s.AdsSearchReviewRequest, client.ads_search_term_review)
        operation(
            "数据质量",
            s.AdsQualityRequest,
            client.ads_data_quality,
            {"case_id": "drilldown_anomaly_case"},
        )
    with experiment:
        st.info("只读建议单，零外部写入。仅提交内部审批，不修改广告设置。")
        operation("生成实验建议单", s.AdsExperimentRequest, client.ads_experiments)
