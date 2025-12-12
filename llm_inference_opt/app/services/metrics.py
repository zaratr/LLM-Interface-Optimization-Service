"""Metrics utilities for tracking backend performance."""

import time
from collections import defaultdict, deque
from typing import Deque, Dict, Iterable

from ..core.logging import logger


class MetricsTracker:
    """Tracks latencies, token counts, and requests per backend."""

    def __init__(self, window_size: int = 200) -> None:
        self.window_size = window_size
        self.latencies_ms: Dict[str, Deque[float]] = defaultdict(
            lambda: deque(maxlen=window_size)
        )
        self.tokens: Dict[str, Deque[int]] = defaultdict(lambda: deque(maxlen=window_size))
        self.request_counts: Dict[str, int] = defaultdict(int)
        self.timestamps: Dict[str, Deque[float]] = defaultdict(
            lambda: deque(maxlen=window_size)
        )

    def record(
        self, backend: str, latency_ms: float, completion_tokens: int, prompt_tokens: int
    ) -> None:
        """Record a completed request."""

        self.latencies_ms[backend].append(latency_ms)
        self.tokens[backend].append(completion_tokens + prompt_tokens)
        self.request_counts[backend] += 1
        self.timestamps[backend].append(time.time())
        logger.debug(
            "Recorded metrics backend=%s latency=%.2f tokens=%s",
            backend,
            latency_ms,
            completion_tokens + prompt_tokens,
        )

    def percentile(self, values: Iterable[float], percentile: float) -> float:
        """Compute percentile using simple sorting."""

        sorted_values = sorted(values)
        if not sorted_values:
            return 0.0
        k = (len(sorted_values) - 1) * percentile
        f = int(k)
        c = min(f + 1, len(sorted_values) - 1)
        if f == c:
            return sorted_values[int(k)]
        return sorted_values[f] + (sorted_values[c] - sorted_values[f]) * (k - f)

    def latency_summary(self, backend: str) -> dict:
        """Return p50, p90, p99 latency metrics for a backend."""

        values = list(self.latencies_ms.get(backend, []))
        return {
            "p50": self.percentile(values, 0.50),
            "p90": self.percentile(values, 0.90),
            "p99": self.percentile(values, 0.99),
        }

    def throughput(self, backend: str) -> float:
        """Calculate average tokens per second over recorded window."""

        tokens = list(self.tokens.get(backend, []))
        timestamps = list(self.timestamps.get(backend, []))
        if len(tokens) < 2:
            return 0.0
        duration = max(timestamps) - min(timestamps)
        if duration <= 0:
            return 0.0
        return sum(tokens) / duration

    def serialize(self) -> dict:
        """Return metrics across all backends."""

        backends = set(
            list(self.latencies_ms.keys())
            + list(self.tokens.keys())
            + list(self.request_counts.keys())
        )
        return {
            backend: {
                "requests": self.request_counts.get(backend, 0),
                "latency_ms": self.latency_summary(backend),
                "tokens_per_second_avg": self.throughput(backend),
                "total_tokens": sum(self.tokens.get(backend, [])),
            }
            for backend in backends
        }


metrics_tracker = MetricsTracker()
