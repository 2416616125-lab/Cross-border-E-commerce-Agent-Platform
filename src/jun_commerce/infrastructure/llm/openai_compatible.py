from __future__ import annotations

import errno
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from http.client import IncompleteRead
from socket import EAI_AGAIN, gaierror
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from jun_commerce.config import Settings
from jun_commerce.domain.shared.ports import LLMMessage, LLMPort, LLMResponse

from .stub import StubLLMAdapter

Transport = Callable[[str, dict[str, str], dict[str, object], float], tuple[int, str]]


class LLMProviderError(RuntimeError):
    """Only expose local diagnostics, never upstream text."""


@dataclass(frozen=True)
class ChatResponse(LLMResponse):
    usage: dict[str, object] = field(default_factory=dict, hash=False)


def _endpoint(base_url: str) -> str:
    base = base_url.strip().rstrip("/")
    parts = urlsplit(base)
    if parts.query or parts.fragment or parts.username is not None:
        raise ValueError("Expected a base URL without credentials, query or fragment")
    if base.endswith("/chat/completions"):
        return base
    if not parts.path:
        base += "/v1"
    return base + "/chat/completions"


def _post(
    url: str, headers: dict[str, str], payload: dict[str, object], timeout: float
) -> tuple[int, str]:
    request = Request(url, data=json.dumps(payload).encode(), method="POST")
    for name, value in headers.items():
        request.add_unredirected_header(name, value)
    with urlopen(request, timeout=timeout) as response:
        return response.status, response.read().decode("utf-8")


def _parse(body: str, model: str) -> ChatResponse:
    try:
        data = json.loads(body)
        choices = data["choices"]
        if isinstance(choices, list):
            content = choices[0]["message"]["content"]
            usage = data.get("usage") or {}
            if isinstance(content, str) and content.strip() and isinstance(usage, dict):
                return ChatResponse(content, str(data.get("model") or model), usage)
    except (ValueError, IndexError, KeyError, TypeError, RecursionError):
        pass
    raise LLMProviderError("Invalid JSON or missing chat completion content")


def _transient(error: OSError | IncompleteRead) -> bool:
    reason = error.reason if isinstance(error, URLError) else error
    if isinstance(reason, gaierror):
        return bool(reason.errno == EAI_AGAIN)
    if isinstance(reason, (TimeoutError, ConnectionError, IncompleteRead)):
        return True
    if isinstance(reason, OSError):
        return reason.errno in {errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN}
    return isinstance(reason, str) and any(
        token in reason.lower()
        for token in ("temporary", "timed out", "timeout", "connection reset")
    )


class OpenAICompatibleLLMAdapter(LLMPort):
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        provider: str = "deepseek",
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        transport: Transport | None = None,
    ) -> None:
        if max_retries < 0 or timeout_seconds <= 0:
            raise ValueError("Invalid retry count or timeout")
        self._api_key = api_key
        self.base_url = base_url.rstrip("/")
        self._url = _endpoint(base_url)
        self.model = model
        self.provider = provider
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._transport = transport or _post

    def complete(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.3,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        payload: dict[str, object] = {
            "model": self.model,
            "temperature": temperature,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        headers = {"Authorization": "Bearer " + self._api_key, "Content-Type": "application/json"}
        failure = "Transport failure"
        for _ in range(self.max_retries + 1):
            try:
                status, body = self._transport(self._url, headers, payload, self.timeout_seconds)
            except HTTPError as error:
                status, body = error.code, ""
                error.close()
            except (OSError, IncompleteRead) as error:
                failure = "Network failure"
                if not _transient(error):
                    break
                continue
            except Exception:
                failure = "Transport failure"
                break
            if 200 <= status < 300:
                return _parse(body, self.model)
            failure = f"HTTP {status}"
            if status != 429 and not 500 <= status < 600:
                break
        raise LLMProviderError(failure)


def build_llm_adapter(settings: Settings) -> LLMPort:
    provider = settings.llm_provider
    if provider == "stub":
        return StubLLMAdapter()
    if provider == "deepseek":
        key = settings.deepseek_api_key
        base = settings.deepseek_base_url or "https://api.deepseek.com/v1"
        model = settings.deepseek_model
    elif provider == "openai":
        key = settings.openai_api_key
        base = settings.openai_base_url or "https://api.openai.com/v1"
        model = settings.openai_model or "gpt-4o-mini"
    elif provider == "local_sft":
        from .local_sft import LocalSFTAdapter

        if settings.cs_sft_base_model_path is None:
            raise ValueError("CS_SFT_BASE_MODEL_PATH is required")
        return LocalSFTAdapter(settings.cs_sft_base_model_path, settings.cs_sft_lora_adapter_path)
    else:
        raise NotImplementedError("anthropic 接入尚未实现")
    token = key.get_secret_value().strip() if key else ""
    if not token:
        raise ValueError(f"{provider.upper()}_API_KEY is required")
    return OpenAICompatibleLLMAdapter(token, base, model, provider)
