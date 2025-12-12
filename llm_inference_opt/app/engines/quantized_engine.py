"""Quantized engine mock that simulates 4-bit optimized behavior."""

import asyncio
from random import random

from ..core.timing import measure_time
from .base import InferenceEngine, InferenceResult


class QuantizedEngine:
    """Simulated quantized engine highlighting reduced latency."""

    backend_name = "quantized"

    def __init__(self) -> None:
        self._min_latency_ms = 70.0

    async def generate(
        self,
        prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> InferenceResult:
        await asyncio.sleep(0)
        prompt_tokens = len(prompt.split())
        generated_tokens = max_tokens or 48
        with measure_time() as timing:
            simulated_latency_ms = self._min_latency_ms + random() * 30
            await asyncio.sleep(simulated_latency_ms / 1000)
            text = self._build_output(prompt, generated_tokens, temperature)
        return InferenceResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=generated_tokens,
            latency_ms=timing.elapsed_ms,
        )

    async def shutdown(self) -> None:
        """No-op for quantized mock."""

    def _build_output(
        self, prompt: str, generated_tokens: int, temperature: float | None
    ) -> str:
        suffix = f" [temp={temperature}]" if temperature is not None else ""
        completion = " ".join(["quantized-response"] * generated_tokens)
        return f"{prompt}{suffix} [quantized]\n{completion}"
