"""Simple batching service to aggregate inference requests."""

import asyncio
import uuid
from contextlib import suppress
from dataclasses import dataclass
from typing import Awaitable, Callable, Sequence

from ..core.logging import logger


@dataclass
class InferenceRequest:
    """Represents a single inference request scheduled for batching."""

    id: str
    prompt: str
    max_tokens: int | None
    temperature: float | None
    future: asyncio.Future


class BatchingService:
    """Collects inference requests and processes them in batches."""

    def __init__(
        self,
        max_batch_size: int,
        max_batch_wait_ms: int,
        processor: Callable[[Sequence[InferenceRequest]], Awaitable[None]],
    ) -> None:
        self.max_batch_size = max_batch_size
        self.max_batch_wait_ms = max_batch_wait_ms
        self.processor = processor
        self.queue: asyncio.Queue[InferenceRequest] = asyncio.Queue()
        self._worker: asyncio.Task | None = None
        self._shutdown = asyncio.Event()

    def start(self) -> None:
        """Start the background worker if not already running."""

        if self._worker is None:
            self._worker = asyncio.create_task(self._run())
            logger.info("Batching worker started")

    async def submit(
        self, prompt: str, max_tokens: int | None, temperature: float | None
    ) -> asyncio.Future:
        """Submit an inference request and return a future for the result."""

        future: asyncio.Future = asyncio.get_event_loop().create_future()
        request = InferenceRequest(
            id=str(uuid.uuid4()),
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            future=future,
        )
        await self.queue.put(request)
        self.start()
        return future

    async def _run(self) -> None:
        """Background task that drains the queue into batches."""

        while not self._shutdown.is_set():
            try:
                first = await asyncio.wait_for(
                    self.queue.get(), timeout=self.max_batch_wait_ms / 1000
                )
            except asyncio.TimeoutError:
                continue

            batch = [first]
            while len(batch) < self.max_batch_size:
                try:
                    batch.append(self.queue.get_nowait())
                except asyncio.QueueEmpty:
                    break

            logger.debug("Processing batch of size %s", len(batch))
            try:
                await self.processor(batch)
            except Exception as exc:  # pragma: no cover - defensive logging
                logger.exception("Batch processor failed: %s", exc)
                for item in batch:
                    if not item.future.done():
                        item.future.set_exception(exc)

    async def shutdown(self) -> None:
        """Shutdown the worker and wait for completion."""

        self._shutdown.set()
        if self._worker:
            self._worker.cancel()
            with suppress(asyncio.CancelledError):
                await self._worker
