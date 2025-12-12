"""Application configuration using environment variables."""

from pydantic import BaseSettings, Field


class Settings(BaseSettings):
    """Runtime configuration for the inference service."""

    default_backend: str = Field(
        "naive",
        description="Default backend to use when a request does not specify one.",
    )
    max_batch_size: int = Field(4, description="Maximum requests to batch together.")
    max_batch_wait_ms: int = Field(
        50, description="Maximum time to wait before processing a batch in milliseconds."
    )
    enable_streaming: bool = Field(
        False, description="Whether streaming responses should be enabled."
    )
    hf_model_name: str = Field(
        "sshleifer/tiny-gpt2",
        description="Placeholder Hugging Face model used by the naive backend.",
    )
    quantized_model_path: str = Field(
        "models/quantized-model.gguf",
        description="Path to a quantized GGUF model used by the quantized backend.",
    )
    log_level: str = Field("INFO", description="Logging level for the application.")

    class Config:
        env_prefix = "LLM_OPT_"
        case_sensitive = False


def get_settings() -> Settings:
    """Return cached settings instance."""

    return Settings()


settings = get_settings()
