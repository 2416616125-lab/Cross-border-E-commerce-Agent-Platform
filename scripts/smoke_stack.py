"""Run selected read-only probes. Never emit remote data or exception details."""

import argparse
import json
import os
from collections.abc import Sequence

import httpx

from jun_commerce.infrastructure.erp.jun_commerce_erp import ERP_ENDPOINTS, JunCommerceERPAdapter
from jun_commerce.infrastructure.repositories import open_postgres_connection
from jun_commerce.interfaces.web.api_client import validate_remote_base_url

TABLES = {
    "runtime_config",
    "procurement_stock",
    "purchase_plans",
    "purchase_runs",
    "standalone_purchase_executions",
    "procurement_previews",
    "operations_events",
    "support_cases",
    "support_events",
    "support_orders",
    "research_history",
    "knowledge_rules",
    "accounts",
    "account_sessions",
    "account_audit_entries",
    "account_login_attempts",
    "supply_chain_drafts",
    "purchase_orders",
    "control_plane_ledger",
    "rma_records",
    "service_conversation_turns",
}
READS = ("list_products", "list_inventory", "list_suppliers", "get_sales_report")


def check_database(url: str) -> bool:
    with open_postgres_connection(url) as db:
        db.set_read_only(True)
        if db.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector'").fetchone() != (1,):
            return False
        rows = db.execute(
            """SELECT relname FROM pg_class
               WHERE relkind IN ('r','p') AND pg_table_is_visible(oid)
               AND relname::text = ANY(%s::text[])""",
            (sorted(TABLES),),
        ).fetchall()
        return {row[0] for row in rows} == TABLES


def get_json(client: httpx.Client, path: str) -> dict[str, object]:
    response = client.get(path)
    if response.status_code != 200:
        raise ValueError
    body = response.json()
    if not isinstance(body, dict):
        raise ValueError
    return body


def check_api(client: httpx.Client) -> bool:
    health = get_json(client, "health")
    count = health.get("tools_count")
    if (
        health.get("status") != "ok"
        or health.get("golden_ready") is not True
        or type(count) is not int
        or count < 25
    ):
        return False
    tools = get_json(client, "api/v1/tools").get("tools")
    return (
        isinstance(tools, list)
        and len(tools) == count
        and all(
            isinstance(tool, dict) and isinstance(tool.get("name"), str) and tool["name"].strip()
            for tool in tools
        )
    )


class ReadOnlyERP(JunCommerceERPAdapter):
    def authenticate(self) -> str:
        # Token issuance requires POST. Only reuse a separately issued token.
        token = os.getenv("ERP_ACCESS_TOKEN", "").strip()
        if not token:
            raise ValueError
        return token


def check_erp(client: httpx.Client) -> bool:
    base = str(client.base_url).rstrip("/")
    allowed = {base + ERP_ENDPOINTS[name][1] for name in READS}

    def send(
        method: str,
        url: str,
        headers: dict[str, str],
        body: dict[str, object] | None,
        timeout: float,
    ) -> tuple[int, str]:
        if method != "GET" or body is not None or url.partition("?")[0] not in allowed:
            raise ValueError
        response = client.get(url, headers=headers, timeout=timeout)
        return response.status_code, response.text

    erp = ReadOnlyERP(base, app_id="", app_secret="", transport=send)
    for read in (erp.list_products, erp.list_inventory, erp.list_suppliers):
        items = read(limit=1).get("items")
        if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
            return False
    erp.get_sales_report()
    return True


class SafeParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.exit(1, None)


def main(argv: Sequence[str] | None = None, *, transport: httpx.BaseTransport | None = None) -> int:
    parser = SafeParser(allow_abbrev=False, description=__doc__)
    parser.add_argument("--api-url")
    parser.add_argument("--check-database", action="store_true")
    parser.add_argument("--erp-url")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        if exc.code == 0:
            return 0
        print(json.dumps({"ok": False, "checks": []}))
        raise

    def probe(name: str, url: str) -> bool:
        if name == "database":
            return bool(url.strip()) and check_database(url)
        base, _ = validate_remote_base_url(url)
        with httpx.Client(
            base_url=base, transport=transport, trust_env=False, follow_redirects=False, timeout=10
        ) as client:
            return check_api(client) if name == "api" else check_erp(client)

    checks = []
    for name, url in (
        ("api", args.api_url),
        ("database", (os.getenv("DATABASE_URL") or "") if args.check_database else None),
        ("erp", args.erp_url),
    ):
        if url is None:
            continue
        try:
            passed = probe(name, url)
        except Exception:
            passed = False
        checks.append({"name": name, "ok": passed})
    ok = bool(checks) and all(row["ok"] for row in checks)
    print(json.dumps({"ok": ok, "checks": checks}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
