"""User-confirmed procurement plans and their line-by-line lifecycle."""

from __future__ import annotations

import re
from collections import Counter
from contextlib import AbstractContextManager, nullcontext
from datetime import date, timedelta
from decimal import Decimal
from typing import Any
from uuid import uuid4

import httpx
import streamlit as st

from jun_commerce.domain.supply_chain import SupplierSelectionResult
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient
from jun_commerce.interfaces.web.labels import option
from jun_commerce.interfaces.web.presentation import (
    SUPPLY,
    copy_field,
    download,
    facts,
    go,
    grid,
    notify,
    numbers,
    panel,
    remember,
    task_destination,
)
from jun_commerce.interfaces.web.purchase_charts import batch_analysis
from jun_commerce.interfaces.web.purchase_lists import clear_filters, date_span, in_span, paginate

Document = dict[str, Any]
OPERATIONS = {
    "采购计划": "计划编制",
    "采购执行": "待执行与撤回",
    "采购状态": "在途与到货",
    "补货草稿": "补货草稿",
}
_STATES = {
    "draft": "草稿",
    "submitted": "已提交",
    "withdrawn": "已撤回",
    "pending_approval": "待审批",
    "approved": "待下单",
    "scheduled": "待到货",
    "arrived": "已到货",
    "rejected": "已驳回",
    "failed": "执行失败",
    "partial": "各批次进度不同",
}


def plan_name(plan: Document) -> str:
    priority = {
        "high_profit_priority": "利润优先",
        "balanced_risk": "优先防缺货",
        "proposed": "提议分配",
    }
    assumption = {"recent_continuation": "延续近期销量", "post_promo_reversion": "促销回落"}
    name, scenario = str(plan["name"]), str(plan["assumption_name"])
    return priority.get(name, name) + " · " + assumption.get(scenario, scenario)


def _money(price: Document, qty: int = 1) -> str:
    return f"{price['currency']} {Decimal(price['cents']) * qty / 100:,.2f}"


def _destination(section: str) -> str:
    st.session_state["supply_ops_tab"] = OPERATIONS[section]
    return task_destination(section)


def _open_plans() -> None:
    go(SUPPLY, _destination("采购计划"))


def _redirect(section: str, plan_id: str, notice: str) -> None:
    remember(notice)
    st.session_state.update(jc_target=_destination(section), plan_focus=plan_id, plan_notice=notice)
    st.rerun()


def _focus(section: str, plan_id: str) -> None:
    if section == "采购计划":
        st.session_state.pop("plan_prefill", None)
    st.session_state["plan_focus"] = plan_id
    go(SUPPLY, _destination(section))


def prefill(sku: str, qty: int, supplier: str) -> None:
    st.session_state.update(plan_prefill=(sku, qty, supplier), plan_form=uuid4().hex)
    _open_plans()


def _cancel_prefill() -> None:
    st.session_state.pop("plan_prefill", None)
    st.session_state["plan_form"] = uuid4().hex


def _lines_changed(previous: list[Document], lines: list[Document]) -> bool:
    if not lines:
        return bool(previous)
    return lines != [{field: saved[field] for field in lines[0]} for saved in previous]


def _save(
    client: WorkbenchApiClient, body: Document, key: str, draft: Document | None = None
) -> None:
    if not body["name"].strip():
        st.warning("请填写采购计划名称。")
        return
    try:
        if (
            draft
            and body["submit"]
            and all(draft[f] == body[f] for f in ("name", "purpose", "notes"))
            and (
                "budget_cents" not in body
                or body["budget_cents"] == (draft.get("budget") or {}).get("cents")
            )
            and not _lines_changed(draft["lines"], body["lines"])
        ):
            result = client.change_plan(draft["plan_id"], "submit", {"version": draft["version"]})
        elif draft:
            result = client.change_plan(
                draft["plan_id"], "edit", dict(body, version=draft["version"])
            )
        else:
            request_id = st.session_state.setdefault("create_" + key, uuid4().hex)
            result = client.create_plan(dict(body, idempotency_key=request_id))
    except httpx.HTTPStatusError as exc:
        message = {
            404: "规划结果已过期，请重新计算后选择方案。",
            409: "计划、报价或采购中数量已变化，请核对采购状态后重新测算。",
            422: "未保存，请核对采购数量、交期、报价与预算。",
        }.get(exc.response.status_code)
        if not message:
            raise
        st.warning(message)
        return
    if not draft:
        if body.get("preview_id"):
            st.session_state["saved_" + body["preview_id"]] = result["plan_id"]
        if not body.get("preview_id") or st.session_state.get("plan_prefill"):
            _cancel_prefill()
        st.session_state.pop("create_" + key, None)
    notice = "已提交采购计划，尚未下单。" if body["submit"] else "已保存采购计划草稿。"
    if draft and draft["status"] == "withdrawn":
        notice = (
            "已重新发起原计划，尚未下单。" if body["submit"] else "已保存修改，计划仍为已撤回。"
        )
    _redirect("采购计划", str(result["plan_id"]), notice)


def _actions(
    key: str, disabled: bool, editing: bool = False, *, block_submission: bool = False
) -> tuple[bool, bool]:
    with st.container(horizontal=True):
        save = st.button(
            "保存修改" if editing else "保存为草稿", key=key + "_draft", disabled=disabled
        )
        submit = st.button(
            "提交采购计划",
            type="primary",
            key=key + "_submit",
            disabled=disabled or block_submission,
        )
    return save, submit


def save_smart(client: WorkbenchApiClient, result: Document, chosen: Document, title: str) -> None:
    if not result.get("preview_id") or not any(line["order_qty"] for line in chosen["lines"]):
        st.info("当前方案没有可提交的采购批次，请调整条件重新规划。")
        return
    key = f"{result['preview_id']}_{chosen['plan_id']}"
    with panel("chosen_plan", "采用当前方案", "按上方明细生成计划。提交后仍需单独执行和审批。"):
        saved = st.session_state.get("saved_" + result["preview_id"])
        if saved:
            st.caption("本轮规划已采用一个方案。如需另建计划，请调整条件后重新规划。")
            st.button("查看已生成的采购计划", on_click=_focus, args=("采购计划", saved))
            return
        name = st.text_input("计划名称", title, max_chars=128, key=key + "_name")
        notes = st.text_input("采购备注（选填）", max_chars=1000, key=key + "_notes")
        save, submit = _actions(key, False)
        if save or submit:
            _save(
                client,
                {
                    "preview_id": result["preview_id"],
                    "option_id": chosen["plan_id"],
                    "name": name,
                    "notes": notes,
                    "submit": submit,
                },
                key,
            )


def _batches(
    previous: list[Document], sku: str, key: str, options: dict[str, str], smart: bool
) -> list[tuple[str, int, Document]]:
    if smart:
        st.caption("智能草稿可调整数量和下单日，保留选定方案的商品、供应商和预算。")
        return [(row["sku_key"], i, row) for i, row in enumerate(previous)]
    selected = st.multiselect(
        "采购商品",
        list(options),
        list(dict.fromkeys(row["sku_key"] for row in previous)) or ([sku] if sku else []),
        key=key + "_items",
        format_func=options.__getitem__,
        placeholder="搜索商品名称或 SKU，可选择多款",
    )
    batches: list[tuple[str, int, Document]] = []
    for product in selected:
        existing = [row for row in previous if row["sku_key"] == product]
        field = f"{key}_{product}_batches"
        count = int(st.session_state.get(field, max(len(existing), 1)))
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption(f"{product}　共 {count} 批")
            st.button(
                "增加批次",
                key=field + "_add",
                disabled=count >= 200,
                on_click=st.session_state.update,
                args=({field: count + 1},),
            )
            if count > 1:
                st.button(
                    "移除末批",
                    key=field + "_remove",
                    on_click=st.session_state.update,
                    args=({field: count - 1},),
                )
        batches.extend((product, i, existing[i] if i < len(existing) else {}) for i in range(count))
    return batches


def supplier_review(result: SupplierSelectionResult) -> None:
    """One read-only comparison for procurement, replenishment and read-only roles."""
    st.caption("供应商合规筛选与评分")
    if result.selected:
        st.text(result.rationale)
        st.caption(
            "仅对合规且报价有效的供应商评分。单价、交期和起订量按最优值折算，"
            "质量有扣分备注时计 60 分。总分按未取整的分项加权。"
        )
        st.html(
            grid(
                ["供应商", "综合得分", "单价 · 40%", "交期 · 30%", "质量 · 20%", "起订量 · 10%"],
                [
                    (
                        f"{row.supplier_id} · {row.name}",
                        f"{row.total_score:.2f}" + ("（推荐）" if row == result.selected else ""),
                        f"{row.unit_price.currency} {row.unit_price.amount_decimal:,.2f}"
                        f" · {row.price_score:.2f} 分",
                        f"{row.lead_time_days} 天 · {row.lead_time_score:.2f} 分",
                        f"{row.quality_score:.0f} 分"
                        + (f" · {row.quality_note}" if row.quality_note else ""),
                        f"{row.moq} 件 · {row.moq_score:.2f} 分",
                    )
                    for row in result.rankings
                ],
                stack_on_mobile=True,
            )
        )
    else:
        st.warning("无合规且报价有效的供应商，已停止推荐。请核实供应商资质和报价。")
    if result.exclusions:
        st.html(
            grid(
                ["未参与评分的供应商", "排除原因"],
                [(f"{r.supplier_id} · {r.name}", r.reason) for r in result.exclusions],
                stack_on_mobile=True,
            )
        )
    elif result.excluded_supplier_ids:
        st.text("未通过合规筛选　" + "、".join(result.excluded_supplier_ids))


def _initial_quantity(quote: Document, old: Document, prefill_qty: int) -> int:
    minimum, carton = quote["minimum_qty"], quote["carton"]
    return int(old.get("order_qty") or prefill_qty or (minimum + carton - 1) // carton * carton)


def _editor(
    client: WorkbenchApiClient,
    catalog: list[Document],
    draft: Document | None,
    reviews: dict[str, SupplierSelectionResult],
) -> None:
    if not catalog:
        st.info("暂无合规供应商报价。")
        return
    smart = bool(draft and draft["source"] == "smart")
    previous = draft["lines"] if draft else []
    sku, qty, supplier = (
        st.session_state.get("plan_prefill", ("", 0, "")) if not draft else ("", 0, "")
    )
    key = (
        f"{draft['plan_id']}_{draft['version']}"
        if draft
        else st.session_state.setdefault("plan_form", uuid4().hex)
    )
    a, b, c = st.columns([2, 1, 1])
    name = a.text_input(
        "计划名称",
        draft["name"] if draft else (f"{sku} 补货" if sku else ""),
        max_chars=128,
        placeholder="如 1 月常规补货",
        key=key + "_name",
    )
    purpose = b.text_input(
        "采购用途",
        draft.get("purpose", "日常补货") if draft else "日常补货",
        key=key + "_purpose",
        max_chars=128,
    )
    existing_budget = (draft or {}).get("budget")
    budget_input = c.text_input(
        "计划预算（元）",
        f"{Decimal(existing_budget['cents']) / 100:.2f}" if existing_budget else "",
        key=key + "_budget",
        max_chars=16,
        disabled=smart,
        placeholder="选填，人民币",
    ).strip()
    notes = st.text_input(
        "采购备注（选填）", draft["notes"] if draft else "", max_chars=1000, key=key + "_notes"
    )
    options = {
        q["sku_key"]: f"{q['product_name']} · {q['sku_key']}"
        if q.get("product_name")
        else q["sku_key"]
        for q in catalog
        if q.get("stock_source") != "预算示例"
        or smart
        or any(x["sku_key"] == q["sku_key"] for x in previous)
    }
    if any(row["sku_key"] not in options for row in previous) or sku and sku not in options:
        st.warning("商品暂无有效报价，请核对采购目录。")
        return
    batches = _batches(previous, sku, key, options, smart)
    lines = []
    invalid = False
    budget_cents = None
    if budget_input:
        if (
            not re.fullmatch(r"[0-9]{1,13}(?:\.[0-9]{1,2})?", budget_input)
            or not 0 < Decimal(budget_input) <= 10**12
        ):
            invalid = True
            st.warning("请输入正数预算，最多保留两位小数。")
        else:
            budget_cents = int(Decimal(budget_input) * 100)
    if not batches:
        st.html(
            grid(["商品 / SKU", "供应商", "单价", "采购数量", "下单日", "预计到货", "小计"], [])
        )
        st.caption("选择商品后逐批核对供应商、报价、起订量、箱规和交期。同一商品可以分批下单。")
    total = 0
    spent: Counter[str] = Counter()
    quantities: Counter[str] = Counter()
    seen = set()
    for product, index, old in batches:
        choices = {q["supplier_id"]: q for q in catalog if q["sku_key"] == product}
        if index == 0 and product in reviews:
            review = reviews[product]
            with st.expander(
                f"{product} · 供应商比较与推荐理由　"
                f"{len(review.rankings)} 家入选，{len(review.exclusions)} 家未参与"
            ):
                supplier_review(review)
        preferred = (
            old.get("supplier_id")
            or (supplier if product == sku else "")
            or next((code for code, q in choices.items() if q["recommended"]), next(iter(choices)))
        )
        if smart and preferred not in choices:
            st.warning("预算方案中的供应商已不在合规目录，请重新生成方案。")
            return
        prefix = f"{key}_{product}_{index}"
        labels = {
            code: f"{q['name']} · {_money(q['unit_price'])} · {q['lead_time_days']} 天"
            + (f" · {q['score']} 分" if q["score"] else "")
            + ("（推荐）" if q["recommended"] else "")
            for code, q in choices.items()
        }
        group: AbstractContextManager[Any] = nullcontext()
        if len(batches) > 1:
            selected = st.session_state.get(prefix + "_supplier", preferred)
            title = f"{product} · 第 {index + 1} 批"
            if selected in choices:
                current = choices[selected]
                initial = _initial_quantity(current, old, qty if product == sku else 0)
                amount = st.session_state.get(prefix + "_qty", initial)
                subtotal = _money(current["unit_price"], amount)
                title += f" · {selected} · {amount} 件 · 小计 {subtotal}"
            else:
                title += " · 请重新选择供应商"
            group = st.expander(title, expanded=selected not in choices)
        with group:
            a, b, c = st.columns([2, 1, 1])
            code = a.selectbox(
                f"{product} · 第 {index + 1} 批供应商",
                list(choices),
                index=list(choices).index(preferred) if preferred in choices else None,
                placeholder="请重新选择合格供应商",
                format_func=labels.__getitem__,
                key=prefix + "_supplier",
                disabled=smart,
            )
            if code is None or code not in choices:
                st.warning("原供应商已不在合规目录，请为该批次重新选择供应商。")
                invalid = True
                continue
            quote = choices[code]
            minimum, carton = quote["minimum_qty"], quote["carton"]
            count = b.number_input(
                "采购数量",
                1,
                10**9,
                _initial_quantity(quote, old, qty if product == sku else 0),
                step=carton,
                key=prefix + "_qty",
            )
            order = c.date_input(
                "下单日",
                value=date.fromisoformat(old["order_date"]) if old else date.today(),
                key=prefix + "_date",
            )
            eta = order + timedelta(days=quote["lead_time_days"])
            price = quote["unit_price"]
            if (quote.get("valid_from") and order.isoformat() < quote["valid_from"]) or (
                quote.get("valid_to") and order.isoformat() > quote["valid_to"]
            ):
                invalid = True
                st.warning("下单日不在报价有效期内，请调整日期或供应商。")
            total += count * price["cents"]
            st.caption(
                f"{code}　商品最低 {minimum} 件　箱规 {carton} 件　供应商起订参考 {quote['moq']} 件"
                f"　预计到货 {eta}　小计 {_money(price, count)}"
            )
            if count < quote["moq"]:
                reference = (quote["moq"] + carton - 1) // carton * carton
                st.warning(
                    f"低于供应商起订量。按整箱补足需 {reference} 件，额外增加 "
                    f"{_money(price, reference - count)}。请核实能否按原量采购。"
                )
            if count < minimum or count % carton:
                invalid = True
                st.warning("数量需满足商品最低采购量，并按整箱采购。")
            batch = (product, code, order)
            if batch in seen:
                invalid = True
                st.warning("同一商品、供应商和下单日只能有一批，请合并数量或调整下单日。")
            seen.add(batch)
            spent[product] += count * price["cents"]
            quantities[product] += count
            if quote["budget"] and spent[product] > quote["budget"]["cents"]:
                invalid = True
                st.warning("超出商品预算 " + _money(quote["budget"]))
            lines.append(
                dict(
                    sku_key=product,
                    supplier_id=code,
                    unit_price=price,
                    order_qty=count,
                    order_date=order.isoformat(),
                    expected_arrival_date=eta.isoformat(),
                )
            )
    if _lines_changed(previous, lines):
        st.caption("采购批次有未保存的更改。")
    if lines:
        st.html(
            facts(
                [
                    ("商品种类", len(quantities)),
                    ("采购批次", len(lines)),
                    ("采购总量", f"{sum(quantities.values())} 件"),
                    (
                        "计划合计",
                        _money(dict(currency=lines[0]["unit_price"]["currency"], cents=total)),
                    ),
                ]
            )
        )
    if len(lines) > 200:
        invalid = True
        st.warning("每份采购计划最多 200 批。")
    if budget_cents is not None and total > budget_cents:
        invalid = True
        st.warning("超出计划预算，请调整批次数量或核对报价。")
    conflict = False
    if not smart:
        for product, quantity in quantities.items():
            quote = next(q for q in catalog if q["sku_key"] == product)
            if not (active := quote.get("open_purchase_qty")):
                continue
            limit = quote.get("additional_limit")
            message = f"{product} 已有 {active} 件采购中。"
            if limit is None:
                conflict = True
                st.warning(message + "缺少可核实的剩余补货量，请重新生成采购方案。")
            elif quantity > limit:
                conflict = True
                st.warning(message + f"本次最多可追加 {limit} 件。请调整数量或核对采购状态。")
            else:
                st.caption(message + f"本次最多可追加 {limit} 件。")
    save, submit = _actions(
        key, invalid or not lines or not purpose.strip(), bool(draft), block_submission=conflict
    )
    if save or submit:
        body: Document = dict(name=name, purpose=purpose, notes=notes, lines=lines, submit=submit)
        if not smart:
            body["budget_cents"] = budget_cents
        _save(client, body, key, draft)


def _choose(plans: list[Document], section: str) -> Document | None:
    if section != "analysis" and (notice := st.session_state.pop("plan_notice", None)):
        notify(notice)
    if not plans:
        if section == "plans":
            st.caption("暂无计划记录。")
        return None
    by_id = {p["plan_id"]: p for p in plans}
    labels = {
        ref: f"{p['name']}　·　{_STATES[p['status']]}　·　{_money(p['total_cost'])}　·　{ref[-8:]}"
        for ref, p in by_id.items()
    }
    key = "selected_" + section
    focus = None if section == "analysis" else st.session_state.pop("plan_focus", None)
    # A keyed selectbox can retain the last page's text even if its options changed.
    # Synchronize both its displayed label and the plan used for the action.
    selected = focus if focus in by_id else st.session_state.get(key)
    st.session_state[key] = selected if selected in by_id else next(iter(by_id))
    ref = st.selectbox("选择采购计划", list(by_id), format_func=labels.__getitem__, key=key)
    plan = by_id[ref]
    st.html(
        '<div class="jc-plan-facts">'
        + facts(
            [
                ("计划编号", ref),
                ("来源", "预算方案" if plan["source"] == "smart" else "手工制定"),
                ("采购用途", plan.get("purpose", "日常补货")),
                ("计划预算", _money(plan["budget"]) if plan["budget"] else "未单设上限"),
                ("创建人", plan["created_by"]),
                ("版本", plan["version"]),
            ]
        )
        + "</div>"
    )
    if plan["notes"]:
        st.text(plan["notes"])
    copy_field("计划编号", ref)
    headers = ["商品 / SKU", "供应商", "数量", "单价", "采购金额", "下单日", "预计到货", "进度"]
    rows = [
        (
            r["sku_key"],
            r["supplier_id"],
            r["order_qty"],
            _money(r["unit_price"]),
            _money(r["unit_price"], r["order_qty"]),
            r["order_date"],
            r["expected_arrival_date"],
            _STATES[r["status"]],
        )
        for r in plan["lines"]
    ]
    st.html(grid(headers, rows, products=True))
    download("导出计划明细", f"采购明细-{ref}.csv", headers, rows)
    for line in plan["lines"]:
        review = line.get("purchase_review")
        if review and review["quantity"] < review["supplier_moq"]:
            st.warning(
                f"第 {line['line_no']} 批 · {line['sku_key']}　原量 {review['quantity']} 件低于"
                f"供应商起订量 {review['supplier_moq']} 件。整箱补足需 "
                f"{review['reference_quantity']} 件，增加 {_money(review['extra_cost'])}。"
                "请确认供应商能否接单，原数量不变。"
            )
    if plan["deferred_skus"]:
        st.caption("仍有延后采购量　" + "、".join(plan["deferred_skus"]))
    return plan


def _history(plan: Document) -> None:
    st.text(plan["reason"])
    if chosen := plan.get("selected_option"):
        with st.expander("原始智能方案与计算依据"):
            st.caption(plan_name(chosen) + "　以下为选中方案时的估算，未计入后续人工修改。")
            st.html(
                facts(
                    [
                        ("原方案预算", _money(plan["budget"])),
                        ("保障利润", _money(chosen["total_protected_profit"])),
                        ("剩余预算", _money(chosen["remaining_budget"])),
                    ]
                )
            )
            st.html(
                grid(
                    [
                        "商品 / SKU",
                        "供应商",
                        "原计划量",
                        "延后采购量",
                        "预计缺货",
                        "补货前可售天数",
                        "补货后可售天数",
                    ],
                    [
                        (
                            line["sku_key"],
                            line["supplier_id"],
                            line["order_qty"],
                            line["deferred_qty"],
                            line["estimated_stockout_date"],
                            line["days_of_cover_before"],
                            line["days_of_cover_after"],
                        )
                        for line in chosen["lines"]
                    ],
                    products=True,
                )
            )
            for row in chosen["lines"]:
                if row["evidence"]:
                    st.text(row["sku_key"] + "　" + "　".join(row["evidence"]))
            for risk in chosen["uncovered_risk_summary"]:
                st.text(risk)
    if any(line["run_id"] for line in plan["lines"]):
        st.html(
            grid(
                [
                    "批次",
                    "采购单",
                    "审批编号",
                    "审批要求",
                    "已审批",
                    "风险",
                    "策略版本",
                    "ERP 回执",
                ],
                [
                    (
                        r["line_no"],
                        r["po_id"],
                        r["approval_id"],
                        "、".join(r["required_approvers"]),
                        "、".join(r["approved_by"]),
                        option(r["risk_level"]) if r["risk_level"] else None,
                        r["policy_version"],
                        r["erp_po_no"],
                    )
                    for r in plan["lines"]
                ],
            )
        )
        for line in plan["lines"]:
            if line["detail"]:
                st.text(f"第 {line['line_no']} 批　{line['detail']}")
    headers = ["时间（UTC）", "处理人", "动作", "说明"]
    events = [
        (e["at"][:19].replace("T", " "), e["actor"], e["action"], e["detail"])
        for e in plan["history"]
    ]
    st.html(grid(headers, events))
    download("导出操作记录", f"采购记录-{plan['plan_id']}.csv", headers, events)
    for line in plan["lines"]:
        batch = f"第 {line['line_no']} 批"
        if line["run_id"]:
            copy_field(batch + "运行编号", line["run_id"])
        if line["approval_id"]:
            copy_field(batch + "审批编号", line["approval_id"])


def plans_view(client: WorkbenchApiClient, can_write: bool) -> None:
    plans: list[Document] = client.procurement_plans()
    with panel("plans", "采购计划记录", "提交后进入采购执行，尚未下单"):
        plan = _choose(plans, "plans")
        if plan:
            if can_write and plan["status"] == "submitted":
                st.button(
                    "前往采购执行",
                    type="primary",
                    on_click=_focus,
                    args=("采购执行", plan["plan_id"]),
                )
            if plan["status"] not in {"draft", "submitted"}:
                st.button("查看采购状态", on_click=_focus, args=("采购状态", plan["plan_id"]))
            with st.expander("计划记录与决策依据"):
                _history(plan)
    screening = client.supplier_screening()
    reviews = screening.reviews
    blocked = [sku for sku, review in reviews.items() if not review.selected]
    if blocked:
        with st.expander(
            f"暂无可用供应商的商品 · {len(blocked)} 款",
            expanded=not any(r.selected for r in reviews.values()),
        ):
            st.caption("这些商品已停止推荐，无法加入采购计划。核实资质或报价后请更新采购目录。")
            st.html(
                grid(
                    ["商品 SKU", "供应商", "未参与评分的原因"],
                    [
                        (sku, f"{r.supplier_id} · {r.name}", r.reason)
                        for sku in blocked
                        for r in reviews[sku].exclusions
                    ]
                    + [(sku, "—", "未提供报价") for sku in blocked if not reviews[sku].exclusions],
                    stack_on_mobile=True,
                )
            )
    if not can_write and reviews:
        with panel("supplier_review", "按商品查看供应商"):
            selected_sku = st.selectbox("选择商品 SKU", list(reviews))
            supplier_review(reviews[selected_sku])
    if can_write:
        catalog = [q.model_dump(mode="json") for q in screening.quotes]
        if st.session_state.get("plan_prefill"):
            st.button("取消带入补货建议", on_click=_cancel_prefill)
        if (
            plan
            and plan["status"] in ("draft", "withdrawn")
            and not st.session_state.get("plan_prefill")
        ):
            with panel(
                "edit_plan", "修改已撤回计划" if plan["status"] == "withdrawn" else "编辑草稿"
            ):
                _editor(client, catalog, plan, reviews)
        if not any(q["stock_source"] != "预算示例" for q in catalog):
            st.info("暂无合规供应商报价。")
            return
        with st.expander(
            "新建采购计划", expanded=not plans or bool(st.session_state.get("plan_prefill"))
        ):
            _editor(client, catalog, None, reviews)


def _match_line(
    plan: Document, line: Document, keyword: str, state: str, span: tuple[date, ...]
) -> bool:
    return (
        state in ("", plan["status"], line["status"])
        and in_span(date.fromisoformat(line["order_date"]), span)
        and keyword
        in " ".join(
            (
                plan["name"],
                plan["plan_id"],
                plan["created_by"],
                plan.get("purpose", ""),
                line["sku_key"],
                line["supplier_id"],
                line["approval_id"] or "",
                line["po_id"] or "",
                line["erp_po_no"] or "",
            )
        ).casefold()
    )


def _plan_list(plans: list[Document], scope: str) -> Document | None:
    """Filter a whole plan by a matching batch, always show all batches before acting."""
    focus = st.session_state.get("plan_focus")
    if focus:
        clear_filters(scope)
    execution = scope == "execute"
    states = ["submitted", "withdrawn"] if execution else list(_STATES)
    a, b, c, d = st.columns([2.4, 1.15, 1.55, 0.6], vertical_alignment="bottom")
    keyword = (
        a.text_input(
            "搜索采购计划",
            placeholder="计划、SKU、供应商、单号或创建人",
            icon=":material/search:",
            key=scope + "_keyword",
        )
        .strip()
        .casefold()
    )
    state = b.selectbox(
        "计划状态" if execution else "计划或批次状态",
        ["", *states],
        format_func=lambda value: _STATES.get(value, "全部状态"),
        key=scope + "_state",
    )
    with c:
        span = date_span(scope, "计划下单日")
    d.button("重置", key=scope + "_reset", on_click=clear_filters, args=(scope,))
    matches = [p for p in plans if any(_match_line(p, r, keyword, state, span) for r in p["lines"])]
    index = next((i for i, p in enumerate(matches) if p["plan_id"] == focus), None)
    visible = paginate(matches, scope, (keyword, state, span), focus=index)
    if not visible:
        st.session_state.pop("plan_focus", None)
        if notice := st.session_state.pop("plan_notice", None):
            notify(notice)
        if plans:
            st.caption("没有匹配记录，请调整搜索条件。")
        else:
            st.button(
                "前往采购计划",
                icon=":material/arrow_forward:",
                on_click=_open_plans,
            )
        return None
    if len(visible) > 1:
        st.html(
            grid(
                [
                    "计划名称",
                    "编号尾码",
                    "创建人",
                    "最早下单日",
                    "批次",
                    "采购数量",
                    "计划金额",
                    "进度",
                ],
                [
                    (
                        p["name"],
                        p["plan_id"][-8:],
                        p["created_by"],
                        min(r["order_date"] for r in p["lines"]),
                        len(p["lines"]),
                        sum(r["order_qty"] for r in p["lines"]),
                        _money(p["total_cost"]),
                        _STATES[p["status"]],
                    )
                    for p in visible
                ],
            )
        )
    return _choose(visible, scope)


@st.dialog("撤回采购计划")
def _withdraw(client: WorkbenchApiClient, plan: Document) -> None:
    st.text(f"{plan['name']}　·　{len(plan['lines'])} 批　·　{_money(plan['total_cost'])}")
    st.caption("撤回后保留原计划、编号和操作记录，可修改或重新发起。")
    with st.form("recall_form_" + plan["plan_id"], border=False, enter_to_submit=False):
        reason = st.text_area("撤回原因（选填）", max_chars=500)
        with st.container(horizontal=True):
            confirm = st.form_submit_button("确认撤回", type="primary")
            if st.form_submit_button("取消"):
                st.rerun()
    if confirm:
        try:
            client.change_plan(
                plan["plan_id"], "withdraw", {"version": plan["version"], "reason": reason.strip()}
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 401:
                st.rerun()
            st.warning("未撤回，请关闭窗口，核对最新计划状态和操作权限。")
            return
        except httpx.RequestError:
            st.warning("连接中断，请先查看采购状态，确认本次撤回结果。")
            return
        _redirect("采购执行", plan["plan_id"], "已撤回采购计划，记录已保留。")


def execute_view(client: WorkbenchApiClient) -> None:
    with panel("submitted", "已提交的采购计划"):
        plan = _plan_list(
            [p for p in client.procurement_plans() if p["status"] in ("submitted", "withdrawn")],
            "execute",
        )
        if not plan:
            return
        ref = plan["plan_id"]
        if plan["status"] == "withdrawn":
            with st.container(horizontal=True):
                if st.button("重新发起", type="primary", key=f"restart_{ref}_{plan['version']}"):
                    try:
                        client.change_plan(ref, "submit", {"version": plan["version"]})
                    except httpx.HTTPStatusError as exc:
                        if exc.response.status_code not in (409, 422):
                            raise
                        st.warning("未重新发起，请核对计划版本、报价、交期及剩余补货量。")
                        return
                    _redirect("采购执行", ref, "已重新发起原计划，尚未下单。")
                st.button("修改计划", on_click=_focus, args=("采购计划", ref))
            with st.expander("计划操作记录"):
                _history(plan)
            return
        confirmed = st.checkbox(
            "已核对各批次的供应商、数量和金额", key=f"check_{ref}_{plan['version']}"
        )
        with st.container(horizontal=True):
            execute = st.button(
                "执行采购计划",
                type="primary",
                disabled=not confirmed,
                key=f"execute_{ref}_{plan['version']}",
            )
            if st.button("撤回", key="recall_" + ref):
                _withdraw(client, plan)
        if execute and confirmed:
            try:
                client.change_plan(ref, "execute", {"version": plan["version"]})
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code != 409:
                    raise
                st.warning("未重复执行。请核对计划版本和采购中数量，重新测算剩余缺口。")
                return
            _redirect("采购状态", ref, "已生成采购单，请按批次完成审批。")


def status_view(client: WorkbenchApiClient, grants: set[str]) -> None:
    with panel("tracking", "采购进度与到货"):
        plan = _plan_list(client.procurement_plans(), "status")
        if not plan:
            return
        _history(plan)
        if "approval:decide" in grants and any(
            r["status"] == "pending_approval" for r in plan["lines"]
        ):
            st.button("前往采购审批", on_click=go, args=(SUPPLY, "采购审批"))
        if "supply_chain:plan" not in grants:
            return
        ready = {r["run_id"]: r for r in plan["lines"] if r["status"] in {"approved", "scheduled"}}
        if not ready:
            return
        choices = {
            ref: f"第 {r['line_no']} 批　{r['sku_key']}　{_STATES[r['status']]}"
            for ref, r in ready.items()
        }
        run = st.selectbox("处理批次", list(ready), format_func=choices.__getitem__)
        selected = ready[run]
        tracking = selected["status"] == "scheduled"
        observed = None
        if tracking:
            observed = st.date_input(
                "到货观察日",
                value=max(date.today(), date.fromisoformat(selected["order_date"])),
                min_value=date.fromisoformat(selected["order_date"]),
                key="arrival_" + run,
            )
            st.caption("按观察日与预计到货日更新模拟状态，不会重复下单。")
        agreed = st.checkbox("已核对批次与当前状态", key=f"confirm_{run}_{plan['version']}")
        if (
            st.button(
                "更新到货跟踪" if tracking else "确认下单至模拟 ERP",
                type="primary",
                key=f"order_{run}_{plan['version']}",
                disabled=not agreed,
            )
            and agreed
        ):
            try:
                client.supply_chain_resume(run, as_of=observed.isoformat() if observed else None)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code != 409:
                    raise
                st.warning("采购状态或供应商报价已变化，请核对最新的批次状态、供应商资质和报价。")
                return
            _redirect("采购状态", plan["plan_id"], "已更新采购进度。")


def analysis_view(client: WorkbenchApiClient) -> str:
    plans: list[Document] = client.procurement_plans()
    with panel("plan_review", "采购计划与审批分析"):
        if not plans:
            st.caption("提交计划后可查看批次进度与采购金额。")
            return ""
        a, b, c = st.columns([2, 1, 1])
        query = a.text_input("搜索计划、商品、供应商或审批编号", key="analysis_keyword")
        keyword = query.strip().casefold()
        states = b.multiselect(
            "计划状态",
            list(_STATES),
            format_func=_STATES.__getitem__,
            placeholder="全部状态",
            key="analysis_state",
        )
        versions = c.multiselect(
            "策略版本",
            sorted({r["policy_version"] for p in plans for r in p["lines"] if r["policy_version"]}),
            placeholder="全部版本",
            key="analysis_versions",
        )
        st.button("重置筛选", on_click=clear_filters, args=("analysis",))
        filtered = [
            p
            for p in plans
            if (not states or p["status"] in states)
            and any(
                (not versions or r["policy_version"] in versions)
                and keyword
                in " ".join(
                    [
                        p["name"],
                        p["plan_id"],
                        p["created_by"],
                        r["sku_key"],
                        r["supplier_id"],
                        r["approval_id"] or "",
                    ]
                ).casefold()
                for r in p["lines"]
            )
        ]
        risks = Counter(r["risk_level"] for p in filtered for r in p["lines"] if r["risk_level"])
        st.html(
            numbers(
                [
                    ("匹配计划", len(filtered)),
                    ("已评估批次", sum(risks.values())),
                    *((option(level) + "风险", qty) for level, qty in sorted(risks.items())),
                ]
            )
        )
        if not filtered:
            st.caption("没有匹配记录，请调整查询条件。")
            return ""
        batch_analysis(filtered, _STATES)
    with st.expander("计划明细与操作记录"):
        plan = _choose(filtered, "analysis")
        if plan:
            _history(plan)
            runs = {
                r["run_id"]: f"第 {r['line_no']} 批 · {r['sku_key']} · {r['supplier_id']}"
                for r in plan["lines"]
                if r["run_id"]
            }
            if runs:
                return str(
                    st.selectbox(
                        "查看决策的批次",
                        list(runs),
                        format_func=runs.__getitem__,
                        key="decision_" + plan["plan_id"],
                    )
                )
    return ""
