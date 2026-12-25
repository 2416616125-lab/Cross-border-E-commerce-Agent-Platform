from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from jun_commerce.domain.shared.ports import LLMMessage, LLMPort, LLMResponse


@dataclass(frozen=True)
class StubCall:
    messages: tuple[LLMMessage, ...]
    temperature: float
    max_tokens: int | None


class StubLLMAdapter(LLMPort):
    """Consume queued replies first, then the first matching keyword, then the default."""

    def __init__(
        self,
        default_response: str = "",
        responses: Sequence[str] = (),
        keyword_responses: Mapping[str, str] | None = None,
        record_calls: bool = True,
    ) -> None:
        self._record_calls = record_calls
        self.default_response = default_response
        self._queue = deque(responses)
        self._keywords = dict(keyword_responses or {})
        self.calls: list[StubCall] = []

    def complete(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.3,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        if self._record_calls:
            self.calls.append(StubCall(tuple(messages), temperature, max_tokens))
        if self._queue:
            return LLMResponse(self._queue.popleft())
        for word, reply in self._keywords.items():
            if any(word in message.content for message in messages):
                return LLMResponse(reply)
        return LLMResponse(self.default_response)
