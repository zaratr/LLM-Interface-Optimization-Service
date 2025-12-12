"""Optimized engine that uses batching to simulate higher throughput."""

import asyncio
from random import random
from typing import Sequence

from ..core.timing import measure_time
from ..services.batching import BatchingService, InferenceRequest
from .base import InferenceEngine, InferenceResult


class OptimizedEngine:
    """Engine that batches requests to simulate optimized throughput."""

    backend_name = "optimized"

    def __init__(self, max_batch_size: int, max_batch_wait_ms: int) -> None:
        self._min_latency_ms = 40.0
        self._batch_service = BatchingService(
            max_batch_size=max_batch_size,
            max_batch_wait_ms=max_batch_wait_ms,
            processor=self._process_batch,
        )

    async def generate(
        self,
        prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> InferenceResult:
        """Submit a request to the batching queue."""

        future = await self._batch_service.submit(prompt, max_tokens, temperature)
        return await future

    async def _process_batch(self, batch: Sequence[InferenceRequest]) -> None:
        """Process a batch of requests with a shared simulation cost."""

        concatenated_prompts = "\n".join(req.prompt for req in batch)
        prompt_tokens = len(concatenated_prompts.split())
        generated_tokens = [req.max_tokens or 64 for req in batch]
        batch_size = len(batch)
        shared_overhead_ms = self._min_latency_ms + random() * 20
        per_request_ms = 10.0
        with measure_time() as timing:
            await asyncio.sleep((shared_overhead_ms + per_request_ms * batch_size) / 1000)
            for req, tokens in zip(batch, generated_tokens):
                text = self._build_output(req.prompt, tokens, req.temperature, batch_size)
                result = InferenceResult(
                    text=text,
                    prompt_tokens=len(req.prompt.split()),
                    completion_tokens=tokens,
                    latency_ms=timing.elapsed_ms,
                )
                req.future.set_result(result)

    async def shutdown(self) -> None:
        """Shutdown the batching worker."""

        await self._batch_service.shutdown()

    @property
    def queue_length(self) -> int:
        """Return the current size of the batching queue."""

        return self._batch_service.queue.qsize()

    def _build_output(
        self, prompt: str, generated_tokens: int, temperature: float | None, batch_size: int
    ) -> str:
        suffix = f" [temp={temperature}]" if temperature is not None else ""
        batch_note = f"[batched={batch_size}]"
        completion = " ".join(["fast-response"] * generated_tokens)
        return f"{prompt}{suffix} {batch_note}\n{completion}"
