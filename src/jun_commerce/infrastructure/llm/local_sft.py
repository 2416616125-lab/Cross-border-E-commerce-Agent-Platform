from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

from jun_commerce.domain.shared.ports import LLMMessage, LLMPort, LLMResponse

from .openai_compatible import LLMProviderError

_Generator = Callable[[Sequence[dict[str, str]], int], str]


@dataclass(frozen=True)
class _LocalResponse(LLMResponse):
    model: str = "local_sft"
    provider: str = "local_sft"


class LocalSFTAdapter(LLMPort):
    def __init__(
        self,
        base_model_path: Path,
        lora_adapter_path: Path | None = None,
        max_new_tokens: int = 256,
        generator: _Generator | None = None,
    ) -> None:
        try:
            valid = (
                base_model_path.is_dir()
                and any(base_model_path.iterdir())
                and (lora_adapter_path is None or lora_adapter_path.is_dir())
            )
        except OSError:
            valid = False
        if not valid:
            raise LLMProviderError("Local SFT model path unavailable")
        if max_new_tokens <= 0:
            raise ValueError("Invalid token limit")
        self._base = base_model_path
        self._lora = lora_adapter_path
        self._limit = max_new_tokens
        self._generator = generator

    def _load_generator(self) -> _Generator:
        try:
            transformers = import_module("transformers")
            peft = import_module("peft") if self._lora else None
            tokenizer = transformers.AutoTokenizer.from_pretrained(
                self._base, local_files_only=True, trust_remote_code=False
            )
            model = transformers.AutoModelForCausalLM.from_pretrained(
                self._base, local_files_only=True, trust_remote_code=False
            )
            if peft is not None:
                model = peft.PeftModel.from_pretrained(
                    model, str(self._lora), local_files_only=True
                )
            model.eval()
        except ImportError:
            raise LLMProviderError("Local SFT optional dependencies not installed") from None
        except Exception:
            raise LLMProviderError("Local SFT loading failed") from None

        def generate(messages: Sequence[dict[str, str]], limit: int) -> str:
            inputs = tokenizer.apply_chat_template(
                list(messages),
                add_generation_prompt=True,
                tokenize=True,
                return_tensors="pt",
                return_dict=True,
            ).to(model.device)
            output = model.generate(**inputs, max_new_tokens=limit, do_sample=False)
            return str(
                tokenizer.decode(
                    output[0, inputs["input_ids"].shape[-1] :], skip_special_tokens=True
                )
            )

        return generate

    def complete(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        response_format: object = None,
    ) -> _LocalResponse:
        if self._generator is None:
            self._generator = self._load_generator()
        payload = [{"role": m.role, "content": m.content} for m in messages]
        try:
            content = self._generator(payload, self._limit if max_tokens is None else max_tokens)
            if not isinstance(content, str):
                raise TypeError
        except Exception:
            raise LLMProviderError("Local SFT generation failed") from None
        return _LocalResponse(content)
