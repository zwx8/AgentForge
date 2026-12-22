import json
import time
from typing import Any

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from backend.app.llm.base import (
    LLMConnectionError,
    LLMMessage,
    LLMResponseError,
    LLMResult,
)
from backend.app.llm.config import LLMSettings
from backend.app.llm.telemetry import current_metrics


def _api_status_error_text(exc: APIStatusError) -> str:
    parts = [str(exc)]
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            for key in ("message", "code", "type"):
                value = err.get(key)
                if value is not None:
                    parts.append(str(value))
        elif err is not None:
            parts.append(str(err))
        message = body.get("message")
        if message is not None:
            parts.append(str(message))
    elif body is not None:
        parts.append(str(body))
    return " ".join(parts)


def is_transient_json_format_error(exc: BaseException) -> bool:
    """True when a provider aborted structured JSON mid-generation (retryable).

    DashScope often returns HTTP 400 with wording like "Model output became
    abnormal while generating a JSON response for response_format" — not a
    permanent credential/model-name failure.
    """
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, APIStatusError):
            if getattr(current, "status_code", None) == 400:
                text = _api_status_error_text(current).casefold()
                needles = (
                    "json response",
                    "response_format",
                    "json_schema",
                    "invalid json",
                    "abnormal",
                    "partial output",
                    "structured",
                )
                if any(token in text for token in needles):
                    return True
        current = current.__cause__ or current.__context__
    return False


class OpenAICompatibleLLM:
    """
    OpenAI-compatible client for Ollama and DashScope.

    The OpenAI SDK is used as an HTTP client.
    The local Ollama server does not require a real API key.
    """

    def __init__(
        self,
        settings: LLMSettings | None = None,
        *,
        client: Any | None = None,
    ) -> None:
        self.settings = settings or LLMSettings.from_env()

        self._owns_client = client is None

        if client is not None:
            self._client = client
        else:
            # Bind the same budget on both the OpenAI wrapper and the underlying
            # httpx client. A custom httpx.Client without timeout can otherwise
            # leave read waits unbounded even when OpenAI(timeout=...) is set.
            request_timeout = httpx.Timeout(self.settings.timeout_seconds)
            self._client = OpenAI(
                base_url=self.settings.base_url,
                api_key=(
                    self.settings.api_key if self.settings.provider == "dashscope" else "ollama"
                ),
                timeout=self.settings.timeout_seconds,
                max_retries=0,
                http_client=httpx.Client(
                    trust_env=False,
                    timeout=request_timeout,
                ),
            )

    def close(self) -> None:
        """Release resources owned by this adapter."""

        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "OpenAICompatibleLLM":
        return self

    def __exit__(
        self,
        exc_type: Any,
        exc_value: Any,
        traceback: Any,
    ) -> None:
        self.close()

    def chat(
            self,
            messages: list[LLMMessage],
            *,
            temperature: float | None = None,
            max_tokens: int | None = None,
            json_mode: bool = False,
            json_schema: dict[str, Any] | None = None,
    ) -> LLMResult:
        """Send a chat completion request."""

        if not messages:
            raise ValueError("messages cannot be empty.")

        request_temperature = self.settings.temperature if temperature is None else temperature

        request_max_tokens = self.settings.max_tokens if max_tokens is None else max_tokens

        if not 0 <= request_temperature <= 2:
            raise ValueError("temperature must be between 0 and 2.")

        if request_max_tokens < 1:
            raise ValueError("max_tokens must be positive.")

        kwargs: dict[str, Any] = {
            "model": self.settings.model,
            "messages": [dict(message) for message in messages],
            "temperature": request_temperature,
            "max_tokens": request_max_tokens,
        }

        if self.settings.provider == "dashscope" and (
            self.settings.model == "qwen4-max"
            or self.settings.model.startswith("qwen4-max-")
        ):
            kwargs.pop("max_tokens")
            kwargs["max_completion_tokens"] = request_max_tokens
            kwargs["extra_body"] = {"enable_thinking": False}

        if json_schema is not None:
            # DashScope strict json_schema aborts mid-generation more often than
            # OpenAI; keep schema guidance but avoid strict mode there.
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_response",
                    "strict": self.settings.provider != "dashscope",
                    "schema": json_schema,
                },
            }
        elif json_mode:
            kwargs["response_format"] = {
                "type": "json_object",
            }

        started_at = time.perf_counter()

        retryable_errors = (
            APIConnectionError,
            APITimeoutError,
            RateLimitError,
            InternalServerError,
        )

        for attempt in range(self.settings.max_retries + 1):
            metrics = current_metrics.get()
            response = None
            succeeded = False
            attempt_started = time.perf_counter()
            if metrics is not None:
                metrics.begin_call(attempt > 0, self.settings.model)
            try:
                response = self._client.chat.completions.create(**kwargs)

                if not response.choices:
                    raise LLMResponseError("LLM returned an empty choices list.")

                choice = response.choices[0]
                content = choice.message.content

                if choice.finish_reason == "length":
                    usage = getattr(response, "usage", None)
                    completion_tokens = getattr(usage, "completion_tokens", 0) or 0
                    error = LLMResponseError(
                        ("JSON" if json_mode else "Text") + " output truncated (finish_reason=length; "
                        f"completion_tokens={completion_tokens}; "
                        f"max_tokens={request_max_tokens}; "
                        f"content_length={len(content) if isinstance(content, str) else 0})."
                    )
                    # Preserve truncated output for bounded domain-level repair.
                    # Never include model content in logs or exception text.
                    error.response_content = content if isinstance(content, str) else ""
                    error.finish_reason = choice.finish_reason
                    error.completion_tokens = completion_tokens
                    error.actual_root_type = "truncated"
                    raise error

                if not isinstance(content, str) or not content.strip():
                    reasoning = getattr(choice.message, "reasoning_content", None)
                    error = LLMResponseError(
                        "LLM returned an empty or invalid response. "
                        f"finish_reason={choice.finish_reason}; "
                        f"reasoning_present={bool(reasoning)}."
                    )
                    error.response_content = content if isinstance(content, str) else ""
                    error.finish_reason = choice.finish_reason
                    error.actual_root_type = "empty"
                    raise error

                usage = getattr(response, "usage", None)

                succeeded = True
                return LLMResult(
                    content=content.strip(),
                    model=getattr(
                        response,
                        "model",
                        self.settings.model,
                    ),
                    prompt_tokens=(
                        getattr(usage, "prompt_tokens", 0) or 0 if usage is not None else 0
                    ),
                    completion_tokens=(
                        getattr(usage, "completion_tokens", 0) or 0 if usage is not None else 0
                    ),
                    total_tokens=(
                        getattr(usage, "total_tokens", 0) or 0 if usage is not None else 0
                    ),
                    latency_ms=round(
                        (time.perf_counter() - started_at) * 1000,
                        2,
                    ),
                    finish_reason=choice.finish_reason,
                )

            except retryable_errors as exc:
                if attempt >= self.settings.max_retries:
                    raise LLMConnectionError(
                        f"Unable to communicate with {self.settings.provider}. "
                        "Check connectivity and model availability."
                    ) from exc

                delay = self.settings.retry_delay_seconds * (2**attempt)

                if metrics is not None:
                    metrics.end_call(
                        response,
                        succeeded,
                        time.perf_counter() - attempt_started,
                        self.settings.model,
                    )
                    metrics = None
                time.sleep(delay)

            except APIStatusError as exc:
                # Provider aborted structured JSON mid-flight — retryable noise.
                if (
                    is_transient_json_format_error(exc)
                    and attempt < self.settings.max_retries
                ):
                    delay = self.settings.retry_delay_seconds * (2**attempt)
                    if metrics is not None:
                        metrics.end_call(
                            response,
                            succeeded,
                            time.perf_counter() - attempt_started,
                            self.settings.model,
                        )
                        metrics = None
                    time.sleep(delay)
                    continue
                raise LLMConnectionError(
                    f"{self.settings.provider} returned HTTP {exc.status_code}. "
                    "Check the model name, credentials and endpoint."
                ) from exc

            finally:
                if metrics is not None:
                    metrics.end_call(
                        response,
                        succeeded,
                        time.perf_counter() - attempt_started,
                        self.settings.model,
                    )

        raise LLMConnectionError("LLM request failed after all retry attempts.")

    def chat_json(
            self,
            messages: list[LLMMessage],
            *,
            temperature: float | None = None,
            max_tokens: int | None = None,
            json_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Request and parse a JSON object from the model."""

        try:
            result = self.chat(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=True,
                **(
                    {"json_schema": json_schema}
                    if json_schema is not None
                    else {}
                ),
            )
        except LLMConnectionError as exc:
            # Strict/schema mode aborted: fall back to plain json_object once.
            if json_schema is None or not is_transient_json_format_error(exc):
                raise
            result = self.chat(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=True,
            )

        try:
            parsed = json.loads(result.content)

        except json.JSONDecodeError as exc:
            error = LLMResponseError(
                "The model returned invalid JSON. "
                f"finish_reason={result.finish_reason}; "
                f"completion_tokens={result.completion_tokens}; "
                f"max_tokens={self.settings.max_tokens if max_tokens is None else max_tokens}; "
                f"content_length={len(result.content)}; "
                f"line={exc.lineno}; column={exc.colno}; char={exc.pos}."
            )
            # Keep the exact response available to the Planner repair layer. Do
            # not put response text in logs or in the exception message.
            error.response_content = result.content
            error.finish_reason = result.finish_reason
            error.completion_tokens = result.completion_tokens
            raise error from exc

        if not isinstance(parsed, dict):
            # The generic LLM adapter must not guess how domain objects should
            # be merged. In particular, never silently discard all but the
            # first item of a model-produced array. The caller owns recovery.
            error = LLMResponseError(
                "The model must return a JSON object. "
                f"actual_root_type={type(parsed).__name__}; "
                f"finish_reason={result.finish_reason}; "
                f"completion_tokens={result.completion_tokens}; "
                f"content_length={len(result.content)}."
            )
            error.response_content = result.content
            error.finish_reason = result.finish_reason
            error.completion_tokens = result.completion_tokens
            error.actual_root_type = type(parsed).__name__
            raise error

        return parsed

    def list_models(self) -> list[str]:
        """Return models visible to the configured provider."""

        try:
            response = self._client.models.list()

        except (APIConnectionError, APITimeoutError) as exc:
            raise LLMConnectionError(
                f"Unable to connect to {self.settings.provider}. Check endpoint and service status."
            ) from exc

        except APIStatusError as exc:
            raise LLMConnectionError(
                f"{self.settings.provider} returned HTTP {exc.status_code} while listing models."
            ) from exc

        return [model.id for model in response.data]
