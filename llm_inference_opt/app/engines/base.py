"""Base classes and data structures for inference engines."""

from dataclasses import dataclass
from typing import Protocol


@dataclass
class InferenceResult:
    """Represents the result from an inference request."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


class InferenceEngine(Protocol):
    """Protocol that all inference engines must follow."""

    backend_name: str

    async def generate(
        self,
        prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> InferenceResult:
        """Generate a completion for the given prompt."""

    async def shutdown(self) -> None:
        """Gracefully release resources for the engine."""
