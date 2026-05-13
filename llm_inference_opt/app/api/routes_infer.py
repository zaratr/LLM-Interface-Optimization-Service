"""Routes for inference endpoints."""

from fastapi import APIRouter, HTTPException

from ..core.models import InferenceRequest, InferenceResponse
from ..core.timing import measure_time
from ..engines import get_engine
from ..services.metrics import metrics_tracker

router = APIRouter()


@router.post("/infer", response_model=InferenceResponse)
async def infer(request: InferenceRequest) -> InferenceResponse:
    """Run inference using the requested backend and return metrics."""

    engine = get_engine(request.model_backend)
    if request.stream:
        raise HTTPException(status_code=400, detail="Streaming not implemented yet")

    with measure_time() as timer:
        generate_kwargs: dict = dict(
            prompt=request.prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
        )
        # Forward adapter_id only to the LoRA engine; other engines ignore it.
        if request.adapter_id is not None and engine.backend_name == "lora":
            generate_kwargs["adapter_id"] = request.adapter_id
        result = await engine.generate(**generate_kwargs)

    total_tokens = result.prompt_tokens + result.completion_tokens
    latency_ms = timer.elapsed_ms
    tokens_per_second = (total_tokens / latency_ms * 1000) if latency_ms else 0.0

    metrics_tracker.record(
        backend=engine.backend_name,
        latency_ms=result.latency_ms,
        completion_tokens=result.completion_tokens,
        prompt_tokens=result.prompt_tokens,
    )

    return InferenceResponse(
        backend=engine.backend_name,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        total_tokens=total_tokens,
        latency_ms=result.latency_ms,
        tokens_per_second=tokens_per_second,
        output=result.text,
    )
