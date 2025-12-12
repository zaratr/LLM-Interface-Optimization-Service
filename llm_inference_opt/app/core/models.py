"""Pydantic models for request and response payloads."""

from pydantic import BaseModel, Field


class InferenceRequest(BaseModel):
    """Schema for inference requests."""

    model_backend: str | None = Field(
        None, description="Backend to use: naive, optimized, or quantized."
    )
    prompt: str = Field(..., description="Prompt text to generate a completion for.")
    max_tokens: int | None = Field(
        None, description="Maximum number of tokens to generate in the completion."
    )
    temperature: float | None = Field(
        None, description="Sampling temperature controlling creativity."
    )
    stream: bool = Field(
        False, description="Whether the response should be streamed incrementally."
    )


class InferenceResponse(BaseModel):
    """Schema for inference responses."""

    backend: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    tokens_per_second: float
    output: str


class MetricsResponse(BaseModel):
    """Schema representing aggregated metrics for all backends."""

    metrics: dict[str, dict]

