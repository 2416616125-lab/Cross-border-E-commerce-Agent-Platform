"""Unified command line for the golden scenarios."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated

import httpx
import typer
import uvicorn
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from jun_commerce.application.product_research_service import ProductResearchService
from jun_commerce.config import get_settings
from jun_commerce.domain.product_research.models import ProfitBreakdown
from jun_commerce.domain.shared.accounts import AccountStorageError
from jun_commerce.domain.shared.tools import build_default_tool_registry
from jun_commerce.infrastructure.scrapers.http_scrapers import research_request
from jun_commerce.interfaces.api.deps import (
    build_default_container,
    runtime_accounts,
    validate_workbench_erp_settings,
)
from jun_commerce.interfaces.web.api_client import WorkbenchApiClient, golden_service_key

app = typer.Typer(
    name="jun-commerce",
    help="粤衡跨境电商智荟工作台统一 CLI",
    pretty_exceptions_show_locals=False,
)
console = Console(markup=False, highlight=False)
Option = Annotated[str | None, typer.Option()]


def _cell(value: object) -> str:
    return "N/A" if value is None else str(value)


@app.command()
def tools(module: Option = None) -> None:
    registry = build_default_tool_registry()
    items = registry.list_by_module(module) if module is not None else registry.list_all()
    table = Table("名称", "模块", "副作用", "摘要", "适用场景", title=f"工具清单 · {len(items)}")
    for item in items:
        table.add_row(
            item.name, item.module, item.side_effect.value, item.summary, item.when_to_use
        )
    console.print(table)


@app.command()
def health() -> None:
    container = build_default_container()
    items = container.tool_registry.list_all()
    console.print(container.settings.safe_summary())
    console.print("模块", "、".join(dict.fromkeys(t.module for t in items)))
    console.print("工具数", len(items))


def handle_repl_command(command: str, service: ProductResearchService | None = None) -> str | None:
    """Return a display message or an action token, leaving all I/O to the loop."""
    if not command.startswith("/"):
        return None
    if command in ("/cache", "/cache stats", "/cache clear"):
        if service is None:
            return "当前会话未连接缓存"
        if command == "/cache clear":
            return f"已清空缓存 {service.clear_cache()} 条"
        stats = service.cache_stats()
        return "缓存命中统计 " + " ".join(f"{key}={value}" for key, value in stats.items())
    return {
        "/help": "/help 帮助  /tools 工具  /clear 清屏  /cache [stats|clear] 缓存  /exit 退出",
        "/tools": "tools",
        "/clear": "clear",
        "/exit": "exit",
    }.get(command, "未知命令，请输入 /help")


@app.command()
def research(
    query: Annotated[str | None, typer.Argument()] = None,
    repl: bool = False,
    use_env_llm: bool = False,
    paid_request_limit: Annotated[int, typer.Option(min=0)] = 0,
) -> None:
    try:
        container = (
            build_default_container(get_settings()) if use_env_llm else build_default_container()
        )
    except ValueError:
        console.print("调研配置无效，请检查模型配置。")
        raise typer.Exit(1) from None
    service = container.product_research_service
    if container.settings.llm_provider == "stub":
        service.llm = None

    def ask(line: str) -> None:
        with research_request(
            min(paid_request_limit, container.settings.research_max_paid_requests)
        ) as budget:
            result = service.handle_query(line)
        if budget.attempts:
            console.print(f"付费采集请求 {len(budget.attempts)}/{budget.limit} 次")
        console.print("意图", result.parsed_intent.intent.value, "模式", result.route)
        run = result.pipeline_result
        if run:
            if run.early_stop:
                console.print("早停原因", run.early_stop.reason_code, run.early_stop.message)
            console.print(Markdown(run.report_markdown))
            results = list(run.stage_results.values())
        elif result.tool_result:
            results = [result.tool_result]
            console.print(
                "来源", result.tool_result.source, "置信度", result.tool_result.confidence.value
            )
            console.print(result.tool_result.data)
        else:
            results = []
            console.print(Markdown(result.answer))
        for item in results:
            if isinstance(item.data, ProfitBreakdown):
                margin = item.data.profit_margin_pct
                console.print("利润率", f"{margin}%" if margin is not None else "N/A")

    if query is not None and not repl:
        ask(query)
        return
    while True:
        try:
            line = input("选品 /help > ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not line:
            continue
        action = handle_repl_command(line, service)
        if action == "exit":
            return
        if action == "clear":
            console.clear()
        elif action == "tools":
            tools("product_research")
        elif action is not None:
            console.print(action)
        else:
            ask(line)


@contextmanager
def _offline() -> Iterator[WorkbenchApiClient]:
    try:
        with WorkbenchApiClient() as client:
            yield client
    except AccountStorageError:
        console.print("PostgreSQL 不可用，请检查 DATABASE_URL。")
        raise typer.Exit(1) from None
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 403:
            console.print("无权限，请检查访问凭据。")
        else:
            console.print("请求失败，请检查金样参数。")
        raise typer.Exit(1) from None
    except ValueError:
        console.print("输入参数无效。")
        raise typer.Exit(1) from None


@app.command()
def supply_chain(sku: Option = None, api_key: str = "planner-key") -> None:
    with _offline() as client:
        plan = client.supply_chain_replenish(sku, api_key=api_key)
    console.print(
        "SKU",
        plan["sku"],
        "净缺口",
        _cell(plan["net_gap"]),
        "建议补货量",
        _cell(plan["suggested_qty"]),
    )
    console.print(
        "停止原因",
        plan["stop_reason"] or "无",
        "需要审批",
        "是" if plan["requires_approval"] else "否",
    )


@app.command()
def profit(order_no: Option = None) -> None:
    with _offline() as client:
        bridge = client.profit_bridge(order_no)
    console.print(
        bridge["order_no"],
        bridge["currency"],
        "净实收",
        bridge["net_sales"],
        "贡献利润",
        _cell(bridge["contribution_profit"]),
        "贡献率",
        _cell(bridge["contribution_rate_display"]),
    )
    if bridge["stop_reason"] or bridge["note"]:
        console.print(bridge["stop_reason"] or "", bridge["note"] or "")
    table = Table("项目", "状态", "金额", "币种", "来源", "备注", title="扣费范围表")
    for row in bridge["deduction_scope"]["items"]:
        fields = ("item_name", "status", "amount", "currency", "source", "note")
        table.add_row(*(_cell(row[k]) for k in fields))
    console.print(table)


@app.command()
def ads() -> None:
    with _offline() as client:
        funnel = client.ads_funnel()
    table = Table("币种", "窗口(天)", "花费", "归因销售", "CTR", "CPC", "CVR", "ACOS", "ROAS")
    for row in funnel["groups"]:
        fields = (
            "currency",
            "attribution_window_days",
            "spend",
            "attributed_sales",
            "ctr",
            "cpc",
            "cvr",
            "acos_display",
            "roas",
        )
        table.add_row(*(_cell(row[k]) for k in fields))
    console.print(table)
    if funnel["blocked_records"]:
        console.print("阻断记录", funnel["blocked_records"])


@app.command()
def service(query: str, api_key: Option = None) -> None:
    with _offline() as client:
        result = client.service_inquiry(query, golden_service_key() if api_key is None else api_key)
    console.print(
        "消息已隔离", bool(result["isolated_message"]), "检测到注入", result["injection_detected"]
    )
    console.print("3C 安全升级", result["safety_escalated"], "命中规则数", result["hits_count"])
    console.print(
        "规则冲突",
        result["rule_conflicts"] or "无",
        "人工转交",
        result["handoff_required"],
        result["handoff_reason"] or "",
    )


def _prepare_database(service_only: bool = False) -> None:
    try:
        runtime_accounts("service" if service_only else "workbench")
    except AccountStorageError:
        console.print("PostgreSQL 初始化失败，请检查 DATABASE_URL、迁移和初始账号配置。")
        raise typer.Exit(1) from None


@app.command()
def init_db() -> None:
    """应用数据库迁移并初始化缺失的账号。"""
    _prepare_database()
    console.print("PostgreSQL 初始化完成。")


@app.command()
def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    service_from_env: Annotated[
        bool,
        typer.Option("--service-from-env", help="仅客服模块使用环境配置，需要 SERVICE_API_KEY"),
    ] = False,
) -> None:
    if not service_from_env:
        try:
            validate_workbench_erp_settings(get_settings())
        except ValueError:
            console.print("工作台配置无效，请检查 ERP 连接配置和演示账号设置。")
            raise typer.Exit(1) from None
    _prepare_database(service_from_env)
    if service_from_env:
        uvicorn.run(
            "jun_commerce.interfaces.api.app:create_service_app", factory=True, host=host, port=port
        )
        return
    uvicorn.run("jun_commerce.interfaces.api.app:app", host=host, port=port)


if __name__ == "__main__":
    app()
