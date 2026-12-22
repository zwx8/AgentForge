import os
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from dotenv import load_dotenv


@dataclass(frozen=True, slots=True)
class LLMSettings:
    """Configuration for local and cloud LLM providers."""

    provider: str = "ollama"

    base_url: str = "http://localhost:11434/v1"

    model: str = "qwen3:4b-instruct"

    timeout_seconds: float = 120.0

    max_retries: int = 1

    retry_delay_seconds: float = 0.5

    temperature: float = 0.2

    max_tokens: int = 2048

    api_key: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        normalized_url = self.base_url.rstrip("/")
        object.__setattr__(self, "base_url", normalized_url)

        self.validate()

    def validate(self) -> None:
        if self.provider not in {"ollama", "dashscope"}:
            raise ValueError("Unsupported LLM provider.")

        if not self.model.strip():
            raise ValueError("LLM model cannot be empty.")

        parsed = urlsplit(self.base_url)

        if self.provider == "ollama" and (
            parsed.scheme != "http"
            or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
            or parsed.path != "/v1"
        ):
            raise ValueError(
                "Ollama base_url must use a local HTTP endpoint such as http://localhost:11434/v1."
            )

        if self.provider == "dashscope":
            if (
                parsed.scheme != "https"
                or parsed.hostname
                not in {
                    "dashscope.aliyuncs.com",
                    "dashscope-intl.aliyuncs.com",
                }
                or parsed.path != "/compatible-mode/v1"
                or parsed.username is not None
                or parsed.password is not None
                or parsed.query
                or parsed.fragment
                or parsed.port not in {None, 443}
            ):
                raise ValueError("DashScope requires an approved HTTPS endpoint.")
            if not self.api_key or not self.api_key.strip():
                raise ValueError("DashScope API key is required.")

        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")

        if not 0 <= self.max_retries <= 5:
            raise ValueError("max_retries must be between 0 and 5.")

        if self.retry_delay_seconds < 0:
            raise ValueError("retry_delay_seconds cannot be negative.")

        if not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be between 0 and 2.")

        if self.max_tokens < 1:
            raise ValueError("max_tokens must be positive.")

    @classmethod
    def from_env(cls) -> "LLMSettings":
        """Load settings from environment variables and project .env."""

        load_dotenv(override=False)

        return cls(
            api_key=os.getenv("AGENTFORGE_LLM_API_KEY"),
            provider=os.getenv(
                "AGENTFORGE_LLM_PROVIDER",
                "ollama",
            ),
            base_url=os.getenv(
                "AGENTFORGE_LLM_BASE_URL",
                "http://localhost:11434/v1",
            ),
            model=os.getenv(
                "AGENTFORGE_LLM_MODEL",
                "qwen3:4b-instruct",
            ),
            # Default 180s: long enough for planning JSON, short enough that a
            # hung DashScope socket fails instead of freezing the UI for ~10min.
            timeout_seconds=float(
                os.getenv(
                    "AGENTFORGE_LLM_TIMEOUT_SECONDS",
                    os.getenv("AGENTFORGE_LLM_LONG_TIMEOUT_SECONDS", "180"),
                )
            ),
            max_retries=int(
                os.getenv(
                    "AGENTFORGE_LLM_MAX_RETRIES",
                    "1",
                )
            ),
            retry_delay_seconds=float(
                os.getenv(
                    "AGENTFORGE_LLM_RETRY_DELAY_SECONDS",
                    "0.5",
                )
            ),
            temperature=float(
                os.getenv(
                    "AGENTFORGE_LLM_TEMPERATURE",
                    "0.2",
                )
            ),
            max_tokens=int(
                os.getenv(
                    "AGENTFORGE_LLM_MAX_TOKENS",
                    "2048",
                )
            ),
        )
