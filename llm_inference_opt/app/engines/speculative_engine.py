"""Speculative decoding engine simulation.

Speculative decoding uses a small draft model to propose K tokens in a single
forward pass; the large target model verifies all K in parallel.  When the
draft matches the target distribution the latency is K× lower than sequential
decoding.  Rejected tokens require a single correction step.

This module simulates that dynamic: the draft model is fast but occasionally
wrong; the acceptance rate controls how many tokens are kept per speculation
round and therefore the realised throughput gain.

Real integrations: vLLM speculative decoding, Medusa heads, EAGLE.
"""

import asyncio
from dataclasses import dataclass
from random import random, betavariate

from ..core.timing import measure_time
from .base import InferenceEngine, InferenceResult

# Draft model speed (cheaper, faster)
_DRAFT_LATENCY_MS = 8.0
# Target model verification latency per round (parallel over K tokens)
_VERIFY_LATENCY_MS = 20.0
# Tokens proposed per speculation round
_SPECULATION_WIDTH = 4


@dataclass
class _SpecStats:
    total_rounds: int
    accepted_tokens: int
    rejected_tokens: int

    @property
    def acceptance_rate(self) -> float:
        total = self.accepted_tokens + self.rejected_tokens
        return self.accepted_tokens / total if total else 0.0

    @property
    def speedup(self) -> float:
        """Effective token throughput multiplier vs. sequential decoding."""
        # Each round produces accepted_tokens instead of 1
        avg_accepted = self.accepted_tokens / max(self.total_rounds, 1)
        return max(avg_accepted, 1.0)


class SpeculativeEngine:
    """Engine that simulates speculative decoding for lower tail latency.

    The draft model acceptance rate is sampled from a Beta distribution so
    the simulation shows realistic variance — easy prompts accept more tokens,
    hard ones have more rejections.
    """

    backend_name = "speculative"

    def __init__(
        self,
        speculation_width: int = _SPECULATION_WIDTH,
        mean_acceptance_rate: float = 0.75,
    ) -> None:
        self._width = speculation_width
        # Beta distribution parameters tuned to hit mean_acceptance_rate
        alpha = mean_acceptance_rate * 5
        beta = (1 - mean_acceptance_rate) * 5
        self._alpha = alpha
        self._beta = beta

    def _sample_acceptance_rate(self) -> float:
        return betavariate(self._alpha, self._beta)

    async def generate(
        self,
        prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> InferenceResult:
        target_tokens = max_tokens or 64
        acceptance_rate = self._sample_acceptance_rate()

        stats = _SpecStats(total_rounds=0, accepted_tokens=0, rejected_tokens=0)
        generated = 0

        with measure_time() as timing:
            while generated < target_tokens:
                # Draft phase: propose K tokens
                await asyncio.sleep(_DRAFT_LATENCY_MS / 1000)
                # Verify phase: target model checks all K in one pass
                await asyncio.sleep(_VERIFY_LATENCY_MS / 1000)

                # Determine how many of the K proposed tokens are accepted
                accepted_this_round = 0
                for _ in range(self._width):
                    if random() < acceptance_rate:
                        accepted_this_round += 1
                    else:
                        break  # rejection stops the run for this round

                # At minimum 1 token is always produced (correction step)
                accepted_this_round = max(accepted_this_round, 1)
                rejected_this_round = self._width - accepted_this_round

                stats.total_rounds += 1
                stats.accepted_tokens += accepted_this_round
                stats.rejected_tokens += rejected_this_round
                generated += accepted_this_round

        prompt_tokens = len(prompt.split())
        return InferenceResult(
            text=self._build_output(prompt, generated, temperature, stats),
            prompt_tokens=prompt_tokens,
            completion_tokens=generated,
            latency_ms=timing.elapsed_ms,
        )

    async def shutdown(self) -> None:
        """No persistent resources."""

    def _build_output(
        self,
        prompt: str,
        generated_tokens: int,
        temperature: float | None,
        stats: _SpecStats,
    ) -> str:
        suffix = f" [temp={temperature}]" if temperature is not None else ""
        meta = (
            f"[speculative width={self._width} "
            f"accept_rate={stats.acceptance_rate:.0%} "
            f"speedup={stats.speedup:.1f}x "
            f"rounds={stats.total_rounds}]"
        )
        completion = " ".join(["spec-token"] * generated_tokens)
        return f"{prompt}{suffix} {meta}\n{completion}"
