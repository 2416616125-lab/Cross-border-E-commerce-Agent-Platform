from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from typing import Protocol

from jun_commerce.domain.shared import ExchangeRate, FeeSchedulePort

from .models import OrderEconomicRecord, ReconciliationLine


class OrderEconomicsRepository(Protocol):
    def by_order_no(self, order_no: str) -> Sequence[OrderEconomicRecord]: ...

    def by_period(self, period: str, store_id: str) -> Sequence[OrderEconomicRecord]: ...


class SettlementRepository(Protocol):
    def expected_lines(self, period: str, store_id: str) -> Sequence[ReconciliationLine]: ...

    def actual_lines(self, period: str, store_id: str) -> Sequence[ReconciliationLine]: ...


class ExchangeRateRepository(Protocol):
    def by_date(self, fx_date: date) -> ExchangeRate | None: ...


class ReconciliationFeeRatePort(FeeSchedulePort, Protocol):
    def is_valid(self, version: str, business_date: date) -> bool: ...
