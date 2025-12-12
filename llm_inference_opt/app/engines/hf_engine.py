"""Naive Hugging Face style engine implementation."""

import asyncio
from random import random

from ..core.timing import measure_time
from .base import InferenceEngine, InferenceResult


class HuggingFaceEngine:
    """Simplified Hugging Face style engine for demonstration."""

    backend_name = "naive"

    def __init__(self) -> None:
        self._min_latency_ms = 120.0

    async def generate(
        self,
        prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> InferenceResult:
        """Simulate a single-shot model generation without batching."""

        await asyncio.sleep(0)  # allow context switch
        prompt_tokens = len(prompt.split())
        generated_tokens = max_tokens or 32
        with measure_time() as timing:
            simulated_latency_ms = self._min_latency_ms + random() * 50
            await asyncio.sleep(simulated_latency_ms / 1000)
            text = self._build_output(prompt, generated_tokens, temperature)
        return InferenceResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=generated_tokens,
            latency_ms=timing.elapsed_ms,
        )

    async def shutdown(self) -> None:
        """No-op for the demo engine."""

    def _build_output(
        self, prompt: str, generated_tokens: int, temperature: float | None
    ) -> str:
        suffix = f" [temp={temperature}]" if temperature is not None else ""
        completion = " ".join(["response"] * generated_tokens)
        return f"{prompt}{suffix}\n{completion}"
