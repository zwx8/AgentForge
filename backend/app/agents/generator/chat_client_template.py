from __future__ import annotations

CHAT_CLIENT_TEMPLATE = '''from __future__ import annotations

import json
import math
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from config import AgentSettings


class ChatClientError(RuntimeError):
    """Raised when model communication fails."""


class ChatClient:
    """OpenAI-compatible chat completion client."""

    MAX_RESPONSE_BYTES = 4 * 1024 * 1024

    def __init__(
        self,
        settings: AgentSettings,
    ) -> None:
        self.settings = settings

    def complete(
    self,
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    timeout_seconds: float,
) -> dict[str, Any]:
        timeout = float(self.settings.timeout_seconds)

        if timeout_seconds is not None:
            timeout = min(
                timeout,
                float(timeout_seconds),
            )

        if not math.isfinite(timeout) or timeout <= 0:
            raise ChatClientError(
                "Model request timeout must be positive."
            )

        payload = {
            "model": self.settings.model,
            "messages": messages,
            "temperature": self.settings.temperature,
            "max_tokens": self.settings.max_output_tokens,
            "stream": False,
        }

        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        if self.settings.api_key:
            headers["Authorization"] = (
                f"Bearer {self.settings.api_key}"
            )

        try:
            request = Request(
                url=(
                    f"{self.settings.base_url}"
                    "/chat/completions"
                ),
                data=json.dumps(
                    payload,
                    ensure_ascii=False,
                    allow_nan=False,
                ).encode("utf-8"),
                headers=headers,
                method="POST",
            )

            with urlopen(
                request,
                timeout=timeout,
            ) as response:
                raw = response.read(
                    self.MAX_RESPONSE_BYTES + 1
                )

            if len(raw) > self.MAX_RESPONSE_BYTES:
                raise ChatClientError(
                    "Model response exceeds size limit."
                )

            result = json.loads(
                raw.decode("utf-8")
            )

        except HTTPError as exc:
            exc.close()

            raise ChatClientError(
                f"Model provider returned HTTP {exc.code}."
            ) from exc

        except (URLError, TimeoutError, OSError) as exc:
            raise ChatClientError(
                "Unable to communicate with model provider."
            ) from exc

        except (ValueError, TypeError) as exc:
            raise ChatClientError(
                "Invalid model request or response."
            ) from exc

        if not isinstance(result, dict):
            raise ChatClientError(
                "Model response must be a JSON object."
            )

        return result
'''
