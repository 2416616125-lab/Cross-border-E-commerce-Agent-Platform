from collections.abc import Sequence
from datetime import date
from typing import Protocol

from jun_commerce.domain.shared.fx import ExchangeRate

from .models import SkuCrossModuleFact, ToolInvestigationRecord


class ProcurementV2DataPort(Protocol):
    def list_sku_facts(
        self, as_of: date, sku_keys: Sequence[str] | None = None
    ) -> tuple[SkuCrossModuleFact, ...]: ...
    def investigate_sales_spike(
        self, sku_key: str, as_of: date
    ) -> tuple[ToolInvestigationRecord, ...]: ...


class ExchangeRatePort(Protocol):
    def get_rate(
        self, base_currency: str, quote_currency: str, as_of: date | None = None
    ) -> ExchangeRate | None: ...
