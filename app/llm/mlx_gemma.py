from __future__ import annotations
from typing import Iterator, Mapping
from mlx_lm import generate, load, stream_generate
from mlx_lm.sample_utils import make_sampler

class MLXGemma:

    def __init__(self, model_dir: str):
        self.model, self.tokenizer = load(model_dir)


    def _to_gemma_prompt(self, messages: list[dict[str, str]]) -> str:
        parts: list[str] = []

        for m in messages:
            role = m.get("role", "").strip()
            content = (m.get("content") or "").strip()
            if role not in ("system", "user", "assistant"):
                continue

            parts.append(f"<start_of_turn>{role}\n{content}<end_of_turn>\n")

        parts.append("<start_of_turn>assistant\n")

        return "".join(parts)


    # Create a sampler with temperature across mlx-lm versions
    def _make_sampler_compat(self, temperature: float):
        try:
            return make_sampler(temp=temperature)
        except TypeError:
            return make_sampler(temperature)


    # Call mlx_lm.generate with compatibility across mlx-lm versions
    def _generate_compat(self, prompt: str, max_tokens: int, temperature: float, context_size: int) -> str:
        sampler = self._make_sampler_compat(temperature)
        base_kwargs: dict[str, object] = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "sampler": sampler,
        }

        context_kwargs_variants: list[Mapping[str, object]] = [
            {"max_kv_size": context_size},
            {"max_context": context_size},
            {},
        ]

        last_err: Exception | None = None

        for ctx_kwargs in context_kwargs_variants:
            try:
                out = generate(
                    self.model,
                    self.tokenizer,
                    **base_kwargs,
                    **dict(ctx_kwargs),
                )
                return (out or "").strip()
            except TypeError as e:
                last_err = e
                continue

        raise last_err or RuntimeError("MLX generate failed with unknown error")


    # Run MLX generate with a Gemma-compatible prompt
    def chat(self, messages: list[dict[str, str]], max_tokens: int, temperature: float, context_size: int) -> str:
        prompt = self._to_gemma_prompt(messages)

        return self._generate_compat(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            context_size=context_size,
        )

    # Stream tokens using mlx_lm.stream_generate
    def stream_chat(self, messages: list[dict[str, str]], max_tokens: int, temperature: float, context_size: int) -> Iterator[str]:    
        prompt = self._to_gemma_prompt(messages)
        sampler = self._make_sampler_compat(temperature)
        context_kwargs_variants: list[Mapping[str, object]] = [
            {"max_kv_size": context_size},
            {"max_context": context_size},
            {},
        ]

        last_err: Exception | None = None

        for ctx_kwargs in context_kwargs_variants:
            try:
                for response in stream_generate(
                    self.model,
                    self.tokenizer,
                    prompt,
                    max_tokens=max_tokens,
                    sampler=sampler,
                    **dict(ctx_kwargs),
                ):
                    yield response.text
                return
            except TypeError as e:
                last_err = e
                continue

        raise last_err or RuntimeError("MLX stream_generate failed with unknown error")
