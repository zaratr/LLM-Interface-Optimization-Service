"""Simple load generator to compare backends."""

import asyncio
from statistics import mean
from typing import Any, Dict, List

import httpx

API_URL = "http://localhost:8000/infer"


def percentile(values: List[float], pct: float) -> float:
    values_sorted = sorted(values)
    if not values_sorted:
        return 0.0
    k = (len(values_sorted) - 1) * pct
    f = int(k)
    c = min(f + 1, len(values_sorted) - 1)
    if f == c:
        return values_sorted[int(k)]
    return values_sorted[f] + (values_sorted[c] - values_sorted[f]) * (k - f)


async def worker(backend: str, prompt: str, results: List[float]) -> None:
    async with httpx.AsyncClient() as client:
        response = await client.post(API_URL, json={"prompt": prompt, "model_backend": backend})
        response.raise_for_status()
        payload = response.json()
        results.append(payload["latency_ms"])


async def run_benchmark(backend: str, concurrency: int, requests: int) -> Dict[str, Any]:
    latencies: List[float] = []
    prompt = "Benchmark prompt for backend testing"
    tasks = [
        worker(backend, f"{prompt} #{i}", latencies) for i in range(requests)
    ]
    for chunk_start in range(0, len(tasks), concurrency):
        chunk = tasks[chunk_start : chunk_start + concurrency]
        await asyncio.gather(*chunk)
    return {
        "p50": percentile(latencies, 0.5),
        "p90": percentile(latencies, 0.9),
        "p99": percentile(latencies, 0.99),
        "avg": mean(latencies) if latencies else 0.0,
    }


async def main() -> None:
    configs = [
        ("naive", 2, 6),
        ("optimized", 4, 12),
        ("quantized", 3, 9),
    ]
    for backend, concurrency, requests in configs:
        result = await run_benchmark(backend, concurrency, requests)
        print(f"Backend: {backend} -> p50={result['p50']:.1f} p90={result['p90']:.1f} p99={result['p99']:.1f} avg={result['avg']:.1f}")


if __name__ == "__main__":
    asyncio.run(main())
