from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypedDict


class LLMMessage(TypedDict):
    """A message sent to an LLM."""

    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True, slots=True)
class LLMResult:
    """Normalized response returned by an LLM provider."""

    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    finish_reason: str | None = None


class LLMError(RuntimeError):
    """Base exception for LLM integration."""


class LLMConnectionError(LLMError):
    """Raised when the LLM provider cannot be reached."""


class LLMResponseError(LLMError):
    """Raised when the LLM response is invalid."""


class LLMClient(Protocol):
    """
    Provider-independent LLM interface.

    Agent nodes depend on this protocol instead of
    depending directly on Ollama or OpenAI.
    """

    def chat(
            self,
            messages: list[LLMMessage],
            *,
            temperature: float | None = None,
            max_tokens: int | None = None,
            json_mode: bool = False,
            json_schema: dict[str, Any] | None = None,
    ) -> LLMResult: ...

    def chat_json(
            self,
            messages: list[LLMMessage],
            *,
            temperature: float | None = None,
            max_tokens: int | None = None,
            json_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...
