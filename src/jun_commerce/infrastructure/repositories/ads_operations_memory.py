from collections.abc import Iterable
from datetime import date

from ...domain.ads_operations import AdTrafficFact, AdTrafficRepository


class InMemoryAdTrafficRepository(AdTrafficRepository):
    def __init__(self, facts: Iterable[AdTrafficFact] = ()) -> None:
        self._facts: dict[str, AdTrafficFact] = {}
        self.add_facts(facts)

    def add_facts(self, facts: Iterable[AdTrafficFact]) -> None:
        batch: dict[str, AdTrafficFact] = {}
        for fact in facts:
            if fact.fact_id in self._facts or fact.fact_id in batch:
                raise ValueError("duplicate fact_id")
            batch[fact.fact_id] = fact
        self._facts.update(batch)

    def list_facts(
        self,
        store_id: str,
        *,
        start_date: date | None = None,
        end_date: date | None = None,
        campaign_id: str | None = None,
        sku: str | None = None,
        attribution_window_days: int | None = None,
    ) -> tuple[AdTrafficFact, ...]:
        return tuple(
            fact
            for fact in self._facts.values()
            if fact.store_id == store_id
            and (start_date is None or fact.business_date >= start_date)
            and (end_date is None or fact.business_date <= end_date)
            and (campaign_id is None or fact.campaign_id == campaign_id)
            and (sku is None or fact.sku == sku)
            and (
                attribution_window_days is None
                or fact.attribution_window_days == attribution_window_days
            )
        )
