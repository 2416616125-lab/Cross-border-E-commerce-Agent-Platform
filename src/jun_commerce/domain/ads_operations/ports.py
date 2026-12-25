from collections.abc import Sequence
from datetime import date
from typing import Protocol

from .models import AdTrafficFact


class AdTrafficRepository(Protocol):
    def list_facts(
        self,
        store_id: str,
        *,
        start_date: date | None = None,
        end_date: date | None = None,
        campaign_id: str | None = None,
        sku: str | None = None,
        attribution_window_days: int | None = None,
    ) -> Sequence[AdTrafficFact]: ...
