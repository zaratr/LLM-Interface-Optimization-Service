"""FastAPI entrypoint for LLM inference optimization service."""

from fastapi import FastAPI

from .api import routes_infer, routes_metrics
from .core.logging import logger
from .engines.router import list_backends

app = FastAPI(title="LLM Inference Optimization Service")
app.include_router(routes_infer.router)
app.include_router(routes_metrics.router)


@app.on_event("startup")
async def startup_event() -> None:
    """Log available backends on startup."""

    logger.info("Starting service with backends: %s", ", ".join(list_backends()))


@app.get("/", tags=["health"])
async def healthcheck() -> dict:
    """Simple health endpoint."""

    return {"status": "ok", "backends": list_backends()}
