"""Timing utilities."""

import time
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass
class TimerResult:
    """Stores elapsed time measurements."""

    elapsed_ms: float


@contextmanager
def measure_time() -> TimerResult:
    """Context manager to measure execution time in milliseconds."""

    start = time.perf_counter()
    result = TimerResult(elapsed_ms=0.0)
    try:
        yield result
    finally:
        end = time.perf_counter()
        result.elapsed_ms = (end - start) * 1000
