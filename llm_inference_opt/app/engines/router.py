"""Router to select the correct inference engine."""

from functools import lru_cache

from ..config import settings
from ..core.logging import logger
from .base import InferenceEngine
from .hf_engine import HuggingFaceEngine
from .lora_engine import LoRAEngine
from .optimized_engine import OptimizedEngine
from .quantized_engine import QuantizedEngine
from .speculative_engine import SpeculativeEngine


@lru_cache(maxsize=1)
def _engine_registry() -> dict[str, InferenceEngine]:
    logger.info("Initializing engines")
    return {
        "naive": HuggingFaceEngine(),
        "optimized": OptimizedEngine(
            max_batch_size=settings.max_batch_size,
            max_batch_wait_ms=settings.max_batch_wait_ms,
        ),
        "quantized": QuantizedEngine(),
        "lora": LoRAEngine(),
        "speculative": SpeculativeEngine(),
    }


def get_engine(backend_name: str | None) -> InferenceEngine:
    """Return the engine for the requested backend name."""

    registry = _engine_registry()
    backend = backend_name or settings.default_backend
    if backend not in registry:
        raise ValueError(f"Unknown backend '{backend}'")
    return registry[backend]


def list_backends() -> list[str]:
    """List available backend keys."""

    return list(_engine_registry().keys())
