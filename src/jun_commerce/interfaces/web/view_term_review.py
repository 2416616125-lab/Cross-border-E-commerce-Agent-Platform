"""Search-term evidence shared by advertising diagnostics and assigned tasks."""

import httpx
import streamlit as st

from .api_client import WorkbenchApiClient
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
    meta = row.get("search_policy") or row
    for rule in meta.get("active_linked_rules", []):
        st.text(f"关联知识规则　{rule['rule_id']} · {rule['title']} · {rule['version']}")
    if filtered := meta.get("filtered_linked_rule_ids"):
        st.caption("已失效关联（不参与审核）：" + "、".join(filtered))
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


def search_policy_panel(
    client: WorkbenchApiClient, store_id: str, products: dict[str, str]
) -> None:
    st.caption(
        "规则按店铺持久化并叠加于投放审核，仅关联 BR-007 生效的已发布知识规则，"
        "绝不自动否定搜索词或调用外部广告写接口。"
    )
    if st.session_state.pop("policy_saved", False):
        st.success("店铺规则已保存。")
    try:
        policy = client.operations_search_policy_get(store_id)
    except httpx.HTTPError:
        st.warning("当前无法读取店铺规则。")
        return
    if not policy:
        return
    rules = {r["rule_id"]: r["title"] for r in policy["available_knowledge_rules"]}
    attributes = policy.get("incompatible_attributes_by_sku", {})
    for sku, values in attributes.items():
        st.text(f"{products.get(sku, sku)} · 不适配属性：" + "、".join(values))
    with st.form(f"policy_{store_id}_{policy['version']}", enter_to_submit=False):
        fields: Row = {}
        for col, key, label in zip(
            st.columns(3),
            ["brand_terms", "trademarks", "prohibited_phrases"],
            ["品牌词", "竞品商标", "禁限用表述"],
            strict=True,
        ):
            value = col.text_area(label + "（每行一项）", "\n".join(policy[key]))
            fields[key] = [v.strip() for v in value.splitlines() if v.strip()]
        a, b = st.columns(2)
        source = a.text_input("规则来源", policy["source"] or "")
        version = b.text_input("规则版本", policy["policy_version"] or "")
        linked = st.multiselect(
            "关联知识规则",
            list(rules),
            default=[k for k in policy["linked_rule_ids"] if k in rules],
            format_func=lambda k: f"{k} · {rules[k]}",
        )
        note = st.text_input("规则变更说明", policy.get("note") or "")
        submit = st.form_submit_button("保存店铺规则")
    if submit:
        try:
            client.operations_search_policy_upsert(
                store_id=store_id,
                version=policy["version"],
                source=source.strip(),
                policy_version=version.strip(),
                linked_rule_ids=linked,
                note=note.strip(),
                incompatible_attributes_by_sku=attributes,
                **fields,
            )
        except httpx.HTTPError:
            st.error("保存失败，请核对规则内容并刷新版本。")
        else:
            st.session_state["policy_saved"] = True
            st.rerun()
