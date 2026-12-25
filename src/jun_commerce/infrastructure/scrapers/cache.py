from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence, Set
from dataclasses import replace
from math import isfinite
from threading import Lock
from time import monotonic

from jun_commerce.domain.product_research.models import SnapshotLimit, ToolResult
from jun_commerce.domain.shared.evidence import Confidence


def make_cache_key(tool_name: str, marketplace: str, params: Mapping[str, object]) -> str:
    return json.dumps(
        [tool_name, marketplace, dict(params)],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=repr,
    )


class ResearchTTLCache:
    make_cache_key = staticmethod(make_cache_key)

    def __init__(
        self, ttl_seconds: float = 6 * 3600, clock: Callable[[], float] | None = None
    ) -> None:
        if not isfinite(ttl_seconds) or ttl_seconds < 0:
            raise ValueError("invalid TTL")
        self.ttl_seconds = ttl_seconds
        self._clock = clock or monotonic
        self._lock = Lock()
        self._entries: dict[str, tuple[float, ToolResult[object]]] = {}
        self._hits = self._misses = 0

    def _expire(self) -> None:
        # 固定 TTL，按写入顺序清理，包括已不再查询的键。
        now = self._clock()
        while self._entries:
            key = next(iter(self._entries))
            if self._entries[key][0] > now:
                break
            del self._entries[key]

    def get(self, key: str) -> ToolResult[object] | None:
        with self._lock:
            self._expire()
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None
            self._hits += 1
        return replace(entry[1], cached=True)

    @staticmethod
    def is_cacheable(result: ToolResult[object]) -> bool:
        data = result.data
        if data is None or isinstance(data, SnapshotLimit):
            return False
        if isinstance(data, (str, bytes, Sequence, Mapping, Set)) and len(data) == 0:
            return False
        flags = ("failed", "used_fallback", "partial_failure")
        return (
            result.error is None
            and not result.partial_failure
            and result.confidence is not Confidence.LOW
            and not any(getattr(data, flag, False) for flag in flags)
            and not (isinstance(data, Mapping) and any(data.get(flag) for flag in flags))
        )

    def set(self, key: str, result: ToolResult[object]) -> None:
        if not self.is_cacheable(result):
            return
        with self._lock:
            self._expire()
            self._entries.pop(key, None)
            self._entries[key] = (self._clock() + self.ttl_seconds, result)

    def clear(self) -> int:
        with self._lock:
            count = len(self._entries)
            self._entries.clear()
            return count

    def stats(self) -> dict[str, int]:
        with self._lock:
            self._expire()
            return dict(
                entries=len(self._entries),
                hits=self._hits,
                misses=self._misses,
                ttl_seconds=int(self.ttl_seconds),
            )
