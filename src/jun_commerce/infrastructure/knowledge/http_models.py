from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from decimal import Decimal
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from pydantic import SecretStr

from jun_commerce.domain.service_compliance import RerankerPort, SearchHit, SearchQuery

Transport = Callable[[Request, float], bytes]


def _send(request: Request, timeout: float) -> bytes:
    with urlopen(request, timeout=timeout) as response:
        return bytes(response.read())


class _TransportError(RuntimeError):
    pass


def _number(value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError("Expected numeric model output")
    number = Decimal(str(value))
    if not number.is_finite():
        raise ValueError("Expected finite model output")
    return number


class _Client:
    def __init__(
        self,
        base_url: str,
        endpoint: str,
        api_key: str | SecretStr | None,
        timeout: float,
        transport: Transport,
    ) -> None:
        base = base_url.strip().rstrip("/")
        parts = urlsplit(base)
        if (
            parts.scheme not in ("http", "https")
            or not parts.hostname
            or parts.username is not None
            or parts.query
            or parts.fragment
        ):
            raise ValueError("Invalid model endpoint")
        self.url = base.removesuffix("/" + endpoint) + "/" + endpoint
        self._key = SecretStr(api_key) if isinstance(api_key, str) else api_key
        self._transport = transport
        self._timeout = timeout

    def post(self, payload: dict[str, object]) -> dict[str, object]:
        try:
            request = Request(
                self.url,
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            if self._key:
                request.add_unredirected_header(
                    "Authorization", "Bearer " + self._key.get_secret_value()
                )
            raw: bytes | None = self._transport(request, self._timeout)
        except Exception:
            raw = None
        if raw is None:
            raise _TransportError("Model request failed")
        try:
            result = json.loads(raw, parse_float=Decimal)
        except (ValueError, ArithmeticError):
            raise ValueError("Invalid model response") from None
        if not isinstance(result, dict):
            raise ValueError("Invalid model response")
        return result


class HttpEmbeddingAdapter:
    def __init__(
        self,
        base_url: str,
        api_key: str | SecretStr | None = None,
        *,
        model: str = "bge-m3",
        timeout: float = 15,
        transport: Transport = _send,
    ) -> None:
        self.model_name = model
        self._client = _Client(base_url, "embeddings", api_key, timeout, transport)

    def embed_dense(self, text: str) -> tuple[Decimal, ...]:
        data = self._client.post({"model": self.model_name, "input": text}).get("data")
        if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
            raise ValueError("Invalid embedding response")
        vector = data[0].get("embedding")
        if not isinstance(vector, list) or not vector:
            raise ValueError("Invalid embedding vector")
        return tuple(map(_number, vector))

    def embed(self, text: str) -> dict[str, Decimal]:
        return {str(i): v for i, v in enumerate(self.embed_dense(text))}


class HttpRerankerAdapter:
    def __init__(
        self,
        base_url: str,
        api_key: str | SecretStr | None = None,
        *,
        model: str = "bge-reranker-v2-m3",
        timeout: float = 15,
        transport: Transport = _send,
        fallback: RerankerPort | None = None,
    ) -> None:
        self.name = model
        self._client = _Client(base_url, "rerank", api_key, timeout, transport)
        self._fallback = fallback

    def rerank(
        self, query: SearchQuery, hits: Sequence[SearchHit], *, top_k: int
    ) -> tuple[SearchHit, ...]:
        if not hits or top_k <= 0:
            return ()
        try:
            results = self._client.post(
                {
                    "model": self.name,
                    "query": query.semantic_query,
                    "documents": [hit.rule.text for hit in hits],
                    "top_n": min(top_k, len(hits)),
                    "return_documents": False,
                }
            ).get("results")
        except _TransportError:
            if self._fallback is None:
                raise
            ranked = self._fallback.rerank(query, hits, top_k=top_k)
            allowed = {hit.rule.rule_id: hit for hit in hits}
            for hit in ranked:
                original = allowed.pop(hit.rule.rule_id, None)
                if original is None or replace(original, rerank_score=hit.rerank_score) != hit:
                    raise ValueError("Invalid fallback candidate") from None
            return ranked[:top_k]
        if not isinstance(results, list):
            raise ValueError("Invalid rerank response")
        seen: set[int] = set()
        output = []
        for result in results:
            if not isinstance(result, dict):
                raise ValueError("Invalid rerank result")
            index = result.get("index")
            if type(index) is not int or not 0 <= index < len(hits) or index in seen:
                raise ValueError("Invalid rerank index")
            seen.add(index)
            output.append(replace(hits[index], rerank_score=_number(result.get("relevance_score"))))
        return tuple(output[:top_k])
