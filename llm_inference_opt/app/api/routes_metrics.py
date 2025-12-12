"""Metrics endpoint."""

from fastapi import APIRouter

from ..core.models import MetricsResponse
from ..engines import get_engine
from ..services.metrics import metrics_tracker

router = APIRouter()


@router.get("/metrics", response_model=MetricsResponse)
async def metrics() -> MetricsResponse:
    """Return aggregated metrics for each backend."""

    data = metrics_tracker.serialize()
    optimized_engine = get_engine("optimized")
    if hasattr(optimized_engine, "queue_length"):
        data.setdefault("optimized", {}).update({"queue_length": optimized_engine.queue_length})
    return MetricsResponse(metrics=data)
