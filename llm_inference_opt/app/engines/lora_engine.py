"""Dynamic LoRA routing engine — hot-swaps fine-tuned adapters per request.

Simulates the 2026 standard for high-throughput LLM backends: one base model
resident in GPU memory with hundreds of LoRA adapters loaded on demand via
a weighted least-recently-used cache.  The router inspects the request's
adapter_id (or infers a task category from the prompt) and merges the
appropriate adapter weights before generation.

Real integrations: vLLM LoRA endpoint, S-LoRA, Punica kernel.
"""

import asyncio
from random import random, choice
from typing import Optional

from ..core.timing import measure_time
from .base import InferenceEngine, InferenceResult

# Simulated adapter registry — maps adapter_id to (task_label, latency_overhead_ms)
_ADAPTER_REGISTRY: dict[str, tuple[str, float]] = {
    "code-python":    ("code-generation",   8.0),
    "code-sql":       ("sql-generation",    9.0),
    "summarization":  ("summarization",    10.0),
    "classification": ("classification",    5.0),
    "translation":    ("translation",      11.0),
    "qa-extractive":  ("question-answering", 7.0),
}

_DEFAULT_ADAPTER = "summarization"

# LRU cache capacity (mirrors a real GPU adapter cache)
_CACHE_CAPACITY = 4


class _LRUAdapterCache:
    """Minimal LRU cache tracking which adapters are warm on-device."""

    def __init__(self, capacity: int) -> None:
        self._capacity = capacity
        self._cache: dict[str, None] = {}  # insertion-ordered dict as LRU

    def access(self, adapter_id: str) -> bool:
        """Return True if cache hit; evict LRU entry on miss."""
        hit = adapter_id in self._cache
        if hit:
            self._cache.pop(adapter_id)
        elif len(self._cache) >= self._capacity:
            evicted = next(iter(self._cache))
            del self._cache[evicted]
        self._cache[adapter_id] = None
        return hit

    @property
    def warm_adapters(self) -> list[str]:
        return list(self._cache.keys())


class LoRAEngine:
    """Engine that simulates dynamic LoRA adapter routing on a shared base model."""

    backend_name = "lora"

    def __init__(self) -> None:
        self._base_latency_ms = 35.0
        self._swap_penalty_ms = 15.0   # cold-load penalty when adapter not cached
        self._cache = _LRUAdapterCache(capacity=_CACHE_CAPACITY)

    def _resolve_adapter(self, adapter_id: Optional[str], prompt: str) -> str:
        """Pick adapter by explicit ID or infer from prompt keywords."""
        if adapter_id and adapter_id in _ADAPTER_REGISTRY:
            return adapter_id
        prompt_lower = prompt.lower()
        if any(k in prompt_lower for k in ("def ", "class ", "import ", "function")):
            return "code-python"
        if any(k in prompt_lower for k in ("select", "from", "where", "join")):
            return "code-sql"
        if any(k in prompt_lower for k in ("summarize", "tldr", "summary")):
            return "summarization"
        if any(k in prompt_lower for k in ("classify", "category", "label")):
            return "classification"
        if any(k in prompt_lower for k in ("translate", "in french", "in spanish")):
            return "translation"
        return _DEFAULT_ADAPTER

    async def generate(
        self,
        prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
        adapter_id: str | None = None,
    ) -> InferenceResult:
        resolved = self._resolve_adapter(adapter_id, prompt)
        cache_hit = self._cache.access(resolved)
        task_label, task_overhead_ms = _ADAPTER_REGISTRY[resolved]

        swap_cost_ms = 0.0 if cache_hit else self._swap_penalty_ms
        total_latency_ms = (
            self._base_latency_ms
            + task_overhead_ms
            + swap_cost_ms
            + random() * 10
        )

        with measure_time() as timing:
            await asyncio.sleep(total_latency_ms / 1000)

        prompt_tokens = len(prompt.split())
        generated_tokens = max_tokens or 64

        return InferenceResult(
            text=self._build_output(
                prompt, resolved, task_label, generated_tokens,
                temperature, cache_hit, self._cache.warm_adapters,
            ),
            prompt_tokens=prompt_tokens,
            completion_tokens=generated_tokens,
            latency_ms=timing.elapsed_ms,
        )

    async def shutdown(self) -> None:
        """No persistent resources to release."""

    def _build_output(
        self,
        prompt: str,
        adapter_id: str,
        task_label: str,
        generated_tokens: int,
        temperature: float | None,
        cache_hit: bool,
        warm_adapters: list[str],
    ) -> str:
        suffix = f" [temp={temperature}]" if temperature is not None else ""
        hit_str = "cache-hit" if cache_hit else "cold-load"
        meta = (
            f"[adapter={adapter_id} task={task_label} {hit_str} "
            f"warm={warm_adapters}]"
        )
        completion = " ".join([f"{task_label}-token"] * generated_tokens)
        return f"{prompt}{suffix} {meta}\n{completion}"

    @property
    def available_adapters(self) -> list[str]:
        return list(_ADAPTER_REGISTRY.keys())

    @property
    def warm_adapters(self) -> list[str]:
        return self._cache.warm_adapters
