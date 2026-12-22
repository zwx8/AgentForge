from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    # Automated audit verification
    audit_scheduler_enabled: bool = False
    audit_scheduler_interval_seconds: int = Field(
        default=300,
        ge=1,
        le=86400,
    )

    model_config = SettingsConfigDict(
        env_prefix="AGENTFORGE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AgentForge API"
    app_version: str = "0.2.0"
    api_v1_prefix: str = "/api/v1"
    database_url: str = (
        "postgresql+psycopg://agentforge:agentforge_dev_password@localhost:5432/agentforge"
    )
    api_key: SecretStr | None = None
    approval_admin_api_key: SecretStr | None = None
    approval_admin_id: str = "admin"

    # Target Agent runtime model used in generated projects and acceptance gateway.
    target_model_provider: Literal[
        "openai_compatible",
        "qwen",
        "deepseek",
        "huawei_maas",
        "ollama",
    ] = "ollama"
    target_model_name: str = "qwen3:4b-instruct"
    target_model_base_url: str = "http://127.0.0.1:11434/v1"
    target_model_temperature: float = Field(default=0.2, ge=0, le=2)
    target_model_max_output_tokens: int = Field(default=2048, ge=1, le=8192)
    # Embedding label advertised by ModelGateway mocks / tags (RAG acceptance).
    target_embedding_model_name: str = "nomic-embed-text"

    # Sandbox dependency install
    pip_index_url: str | None = None
    pip_install_retries: int = Field(default=3, ge=1, le=8)
    pip_trusted_host: str | None = None
    wheelhouse_dir: str | None = None

    # Long-stage LLM timeout floor (seconds) for planning/codegen.
    # Keep aligned with AGENTFORGE_LLM_TIMEOUT_SECONDS default (fail hung calls
    # in ~3 minutes instead of appearing frozen for 10).
    llm_long_timeout_seconds: int = Field(default=180, ge=60, le=3600)


@lru_cache
def get_settings() -> Settings:
    """Return one cached settings instance."""
    return Settings()


def get_target_model_config():
    """ModelConfig for generated agents / acceptance sandbox."""
    from backend.app.schemas.agent_spec import ModelConfig

    settings = get_settings()
    return ModelConfig(
        provider=settings.target_model_provider,
        model=settings.target_model_name,
        base_url=settings.target_model_base_url,
        temperature=settings.target_model_temperature,
        max_output_tokens=settings.target_model_max_output_tokens,
    )
