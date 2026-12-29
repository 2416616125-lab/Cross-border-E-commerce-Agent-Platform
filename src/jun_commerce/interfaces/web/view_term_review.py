"""Search-term evidence shared by advertising diagnostics and assigned tasks."""

import streamlit as st

from .presentation import download, grid, panel_title
from .view_operations import Row

_STATUS = {
    "allow_with_monitor": "继续监测",
    "flag_trademark_or_policy": "合规复核",
    "fit_mismatch_review": "核对商品适配",
    "handoff_no_applicable_rule": "转人工审核",
}


def _signals(detail: Row) -> str:
    categories = (
        ("竞品商标", "matched_trademarks"),
        ("禁限用表述", "matched_prohibited_phrases"),
        ("商品适配疑点", "matched_incompatible_attributes"),
    )
    return (
        "；".join(
            label + "「" + "、".join(detail[key]) + "」" for label, key in categories if detail[key]
        )
        or "—"
    )


def term_reviews(row: Row, *, assigned: str | None = None) -> None:
    terms = [t for t in row["terms"] if t["label"] != "未标注"]
    if assigned:
        terms = [t for t in terms if t["label"] == assigned]
    if not terms:
        st.caption("当前记录未标注搜索词，无法逐词审核。")
        return
    if not all(t.get("review_detail") for t in terms):
        # Tasks created before structured reviews kept only the original opinion.
        for term in terms:
            st.text(term["label"] + " · " + term.get("review", "缺少审核依据，请人工复核。"))
        return
    terms.sort(key=lambda t: not t["review_detail"]["handoff_required"])
    count = sum(t["review_detail"]["handoff_required"] for t in terms)
    title = "分派时的搜索词审核依据" if assigned else "搜索词合规审核"
    panel_title(title, f"共 {len(terms)} 个词 · {count} 个需人工复核")
    first = terms[0]["review_detail"]
    source, version = first["source"], first["policy_version"]
    if source or version:
        st.text(f"规则来源　{source or '未注明'}　·　版本　{version or '未提供'}")
    headers = ["搜索词", "审核意见", "命中依据", "处理建议"]
    values = [
        (t["label"], _STATUS[detail["status"]], _signals(detail), detail["reason"])
        for t in terms
        for detail in [t["review_detail"]]
    ]
    with st.container(key="ad_term_review"):
        st.html(grid(headers, values, stack_on_mobile=True))
    if assigned:
        return
    if count:
        st.caption(
            "在下方「分派优化任务」选择具体搜索词和负责人，保留本次审核依据。"
            if row["campaign"]
            else "请进入该商品的具体活动，分派搜索词复核任务。"
        )
    st.caption("仅供投放排查，不作法律认定，也不会自动否定搜索词。")
    download(
        "导出搜索词审核意见",
        "搜索词审核意见.csv",
        ["商品 SKU", "广告活动", *headers, "规则来源", "规则版本"],
        [(row["sku"], row["campaign"] or "商品汇总", *v, source, version) for v in values],
    )
