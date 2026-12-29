"""Opt in with JUN_COMMERCE_WEB_TEST_BROWSER=webkit and Playwright installed.

Runs against localhost on JUN_COMMERCE_WEB_TEST_PORT (default 8501) with the seeded account.
Only changes navigation and focus. Streamlit's AppTest cannot test painted CSS.
"""

import os

import pytest

_BROWSER = os.getenv("JUN_COMMERCE_WEB_TEST_BROWSER")
pytestmark = pytest.mark.skipif(not _BROWSER, reason="requires local workbench and Playwright")


def test_workbench_controls_never_paint_a_second_frame() -> None:
    from playwright.sync_api import Locator, expect, sync_playwright

    with sync_playwright() as playwright:
        browser = playwright[_BROWSER].launch(
            headless=True, executable_path=os.getenv("JUN_COMMERCE_WEB_TEST_EXECUTABLE")
        )
        page = browser.new_page(viewport={"width": 1469, "height": 777})
        port = int(os.getenv("JUN_COMMERCE_WEB_TEST_PORT", "8501"))
        page.goto(f"http://127.0.0.1:{port}")
        page.wait_for_load_state("networkidle")
        page.get_by_placeholder("请输入用户名").fill("ops_demo")
        page.get_by_placeholder("请输入密码").fill("ops_demo-demo")
        page.get_by_role("button", name="登录", exact=True).click()
        expect(page.locator(".jc-heading h1")).to_have_text("工作台")

        def check(control: Locator, target: str = "") -> None:
            # Match the keyboard path even when the previous interaction was a click.
            page.keyboard.press("Tab")
            focus = control.locator(target) if target else control
            focus.focus()
            expect(focus).to_be_focused()
            assert focus.evaluate("el => el.matches(':focus-visible')")
            style = control.evaluate(
                """el => {
                    const s = getComputedStyle(el)
                    return [s.outlineStyle, s.boxShadow, s.borderWidth]
                }"""
            )
            assert style[:2] == ["none", "none"], (control, style)
            if target == "input[type=radio]":
                assert style[2] == "0px"
                expect(control.locator("p")).to_have_css("text-decoration-line", "underline")

        def radio(key: str, title: str) -> Locator:
            return page.locator(f".st-key-jc_{key} [data-testid=stRadioOption]").filter(
                has_text=title
            )

        check(page.locator(".st-key-jc_quick button").first)
        check(page.locator(".jc-grid").first)
        page.locator(".st-key-jc_customize button").click()
        tag = page.locator("[data-testid=stMultiSelectTagsContainer] span[tabindex]").first
        check(tag)
        page.keyboard.press("Escape")
        expect(tag).not_to_be_visible()
        research = radio("module", "选品调研")
        research.click()
        expect(page.locator(".jc-heading h1")).to_have_text("选品问答")
        expect(research).to_have_css("outline-style", "none")
        expect(research.locator("p")).to_have_css("text-decoration-line", "none")
        check(research, "input[type=radio]")
        chat = page.locator("[data-testid=stChatInput]")
        check(chat, "textarea")
        expect(chat).to_have_css("border-width", "1px")
        expect(chat.locator(":scope > div").first).to_have_css("border-width", "0px")
        expect(page.locator(".st-key-rs_tool_examples button")).to_have_count(9)
        panel = page.locator(".st-key-panel_quick_search")
        expect(panel.locator(".jc-question-start")).to_be_visible()
        expect(chat).to_be_in_viewport(ratio=1)
        assert panel.evaluate("el => el.offsetHeight >= window.innerHeight * 0.7")
        assert chat.evaluate("el => el.offsetHeight >= 100")
        check(radio("section", "选品问答"), "input[type=radio]")
        page.keyboard.press("ArrowDown")
        expect(page.locator(".jc-heading h1")).to_have_text("市场概览")
        check(radio("task", "市场概览"), "input[type=radio]")
        check(radio("section", "单项调研"), "input[type=radio]")
        page.keyboard.press("ArrowDown")
        expect(page.locator(".jc-heading h1")).to_have_text("完整调研")
        expect(page.get_by_role("button", name="开始调研", exact=True)).to_be_in_viewport()
        check(page.locator("[data-testid=stSelectbox] [role=group]").first, "input")
        check(radio("section", "完整调研"), "input[type=radio]")
        page.keyboard.press("ArrowDown")
        expect(page.locator(".jc-heading h1")).to_have_text("调研记录与报告")
        ads = radio("module", "广告与经营")
        ads.click()
        expect(page.locator(".jc-heading h1")).to_have_text("投放分析")
        expect(ads.locator("p")).to_have_css("text-decoration-line", "none")
        check(radio("section", "投放分析"), "input[type=radio]")
        filters = page.locator("[data-testid=stExpander] summary").first
        check(filters)
        filters.click()
        page.locator("[data-testid=stDateInputCalendarButton]").first.press("Enter")
        calendar = page.locator("[data-testid=stDateInputCalendar]")
        expect(calendar.locator("[role=gridcell] :focus")).to_have_css("box-shadow", "none")
        month_button = calendar.locator("header button:enabled")
        if month_button.count():
            check(month_button.first)
        else:
            # The default demo shop contains only December. Navigate inside the allowed period.
            focused = calendar.locator("[role=gridcell] :focus")
            previous = focused.get_attribute("aria-label")
            page.keyboard.press("ArrowRight")
            expect(focused).not_to_have_attribute("aria-label", previous)
            expect(focused).to_have_css("box-shadow", "none")
        page.keyboard.press("Escape")
        expect(calendar).not_to_be_visible()
        check(page.locator(".st-key-jc_home button:visible").first)
        search = page.locator(".st-key-jc_find button:visible").first
        check(search)
        search.click()
        check(page.get_by_role("dialog").locator(".stButton button").first)
        browser.close()


def test_business_drilldowns_preserve_selection_and_statement_scope() -> None:
    """No writes. Use the local demo shop, never an imported ledger."""
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as playwright:
        browser = playwright[_BROWSER].launch(
            headless=True, executable_path=os.getenv("JUN_COMMERCE_WEB_TEST_EXECUTABLE")
        )
        page = browser.new_page(viewport={"width": 1469, "height": 895})
        port = int(os.getenv("JUN_COMMERCE_WEB_TEST_PORT", "8501"))
        page.goto(f"http://127.0.0.1:{port}")
        page.get_by_placeholder("请输入用户名").fill("ops_demo")
        page.get_by_placeholder("请输入密码").fill("ops_demo-demo")
        page.get_by_role("button", name="登录", exact=True).click()

        def nav(key: str, label: str) -> None:
            page.locator(f".st-key-jc_{key} [data-testid=stRadioOption]").filter(
                has_text=label
            ).first.click()

        def click(label: str) -> None:
            page.get_by_role("button", name=label, exact=True).first.click()

        title = page.locator(".jc-heading h1")
        expect(title).to_have_text("工作台")
        nav("module", "利润与对账")
        expect(title).to_have_text("利润核算")
        source = page.locator(".op-source").first
        expect(source).to_be_visible()
        if "演示数据" not in source.inner_text():
            browser.close()
            pytest.skip("this browser check requires the demo shop")
        total = page.locator(".st-key-panel_portfolio_totals")
        expect(total).to_contain_text("1,900")
        red = page.locator(".st-key-inc_TEE-RD-S")
        red.locator("label").click()
        expect(total).to_contain_text("-200")
        page.locator(".st-key-view_TEE-RD-S button").click()
        orders = page.locator(".st-key-panel_op_orders")
        expect(orders).to_contain_text("US-1916")
        expect(orders).to_be_in_viewport()
        click("返回商品列表")
        expect(total).to_contain_text("-200")
        expect(red.locator("input")).not_to_be_checked()
        red.locator("label").click()
        expect(total).to_contain_text("1,900")

        nav("section", "结算对账")
        expect(title).to_have_text("结算对账")
        find = page.get_by_role("textbox", name="订单、单据或原因")
        find.fill("US-1916")
        find.press("Enter")
        expect(page.locator(".st-key-panel_bill_details")).to_contain_text("US-1916")
        click("查看关联订单")
        expect(title).to_have_text("利润核算")
        expect(orders).to_contain_text("ST-1211")
        click("返回结算差异")
        expect(title).to_have_text("结算对账")
        expect(find).to_have_value("US-1916")
        expect(page.locator(".st-key-panel_bill_details")).to_contain_text("US-1916")
        nav("module", "广告与经营")
        expect(title).to_have_text("投放分析")
        expect(page.locator(".st-key-panel_ad_diagnosis")).to_contain_text("campaign-A")
        expect(page.locator("[data-testid=stException]")).to_have_count(0)
        click("退出登录")
        browser.close()
