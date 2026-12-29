"""Import read-only procurement data into a local Jun Commerce workbench."""

import argparse
import json
import os
import sqlite3
from collections import Counter
from datetime import date
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlsplit

import psycopg

from jun_commerce.config import get_settings
from jun_commerce.domain.shared.money import Money
from jun_commerce.infrastructure.erp import ERPAdapterError, JunCommerceERPAdapter
from jun_commerce.infrastructure.erp.procurement_snapshot import normalize, read_erp
from jun_commerce.infrastructure.repositories.purchase_plans import (
    PostgresPlanStore,
    SQLitePlanStore,
)


class _TokenReader(JunCommerceERPAdapter):
    """Use an existing short-lived read token without requesting a new one."""

    def authenticate(self) -> str:
        return os.environ["ERP_ACCESS_TOKEN"].strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="将商品、补货建议、供应商和报价同步至采购库")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--erp", action="store_true", help="从已配置的 ERP 只读拉取")
    group.add_argument("--file", type=Path, help="从四张表的 JSON 导出文件导入")
    parser.add_argument(
        "--database",
        default=os.environ.get("JUN_COMMERCE_PROCUREMENT_DB"),
    )
    parser.add_argument("--dry-run", action="store_true", help="仅检查，不入库")
    args = parser.parse_args()
    if args.database == ":memory:":
        parser.error("请指定本地采购数据库文件。")
    try:
        settings = get_settings()
        if args.erp:
            base, app_id, secret = (
                settings.erp_base_url,
                settings.erp_app_id,
                settings.erp_app_secret,
            )
            if not base:
                parser.error("请按接口文档在本机配置 ERP_BASE_URL。")
            url = urlsplit(base)
            if (
                url.scheme != "https"
                or not url.hostname
                or url.username
                or url.password
                or url.query
                or url.fragment
            ):
                parser.error("请使用受信任的 HTTPS 服务地址。")
            if os.environ.get("ERP_ACCESS_TOKEN", "").strip():
                data = read_erp(_TokenReader(base, "", ""))
            elif app_id and secret:
                data = read_erp(JunCommerceERPAdapter(base, app_id, secret.get_secret_value()))
            else:
                parser.error("请配置 ERP_APP_ID 与 ERP_APP_SECRET，或提供只读 ERP_ACCESS_TOKEN。")
        else:
            data = json.loads(args.file.read_text(encoding="utf-8-sig"), parse_float=Decimal)
            if not isinstance(data, dict) or not all(
                isinstance(data.get(k), list) and all(isinstance(row, dict) for row in data[k])
                for k in ("products", "replenishment", "suppliers", "supplier_quotes")
            ):
                parser.error(
                    "请提供 products、replenishment、suppliers 和 supplier_quotes 四个数组。"
                )
        stock = normalize(
            data,
            source="ERP 接口" if args.erp else "ERP 导出",
            as_of=date.today(),
            budget=Money.from_decimal(settings.erp_budget_cny, "CNY"),
            safety_days=settings.erp_safety_days,
        )
        products = stock.products
        print(
            f"原始商品 {len(data['products'])} 款，匹配库存 {len(products)} 款，"
            f"可用报价 {sum(len(p.offers) for p in products)} 条，"
            f"无有效报价 {sum(not p.offers for p in products)} 款。"
        )
        exclusions = Counter(row.reason for item in products for row in item.excluded_suppliers)
        for reason, count in exclusions.most_common():
            print(f"未参与评分 {count} 条（按商品和供应商统计）　{reason}")
        if not args.dry_run:
            if args.database:
                store: SQLitePlanStore | PostgresPlanStore = SQLitePlanStore(args.database)
            elif settings.database_url:
                store = PostgresPlanStore(settings.required_database().get_secret_value())
            else:
                parser.error("请配置 DATABASE_URL 或指定 --database。")
            try:
                store.import_stock(stock)
            finally:
                store.close()
            print("已更新库存快照。重启 API 后生效，原采购计划与审批记录保留。")
    except ERPAdapterError as exc:
        parser.error(f"ERP 请求未完成（{exc}），请核对证书、地址和授权。")
    except (
        ValueError,
        TypeError,
        KeyError,
        ArithmeticError,
        OSError,
        sqlite3.Error,
        psycopg.Error,
        RuntimeError,
    ):
        parser.error("导入失败。请检查导出格式、商品与补货建议的关联、报价和数据库权限。")


if __name__ == "__main__":
    main()
