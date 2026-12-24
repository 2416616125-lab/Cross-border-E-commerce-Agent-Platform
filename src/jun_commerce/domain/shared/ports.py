from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol


@dataclass(frozen=True)
class LLMMessage:
    role: str
    content: str


@dataclass(frozen=True)
class LLMResponse:
    content: str
    model: str = "stub"


class LLMPort(Protocol):
    def complete(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.3,
        max_tokens: int | None = None,
    ) -> LLMResponse: ...


class FeeSchedulePort(Protocol):
    def rates(self, version: str) -> Mapping[str, Decimal]: ...


class ComplianceCatalogPort(Protocol):
    def checklist(self, category: str, version: str) -> Sequence[str]: ...
