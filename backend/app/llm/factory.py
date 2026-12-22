from backend.app.llm.base import LLMClient
from backend.app.llm.config import LLMSettings
from backend.app.llm.openai_compatible import OpenAICompatibleLLM


def create_llm_client(settings: LLMSettings | None = None) -> LLMClient:
    """Create an LLM client for the configured provider."""
    config = settings or LLMSettings.from_env()
    if config.provider in {"ollama", "dashscope"}:
        return OpenAICompatibleLLM(config)
    raise ValueError(f"Unsupported LLM provider: {config.provider}")
