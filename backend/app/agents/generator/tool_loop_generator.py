from __future__ import annotations

from backend.app.agents.generator.context import GenerationContext

TOOL_LOOP_TEMPLATE = '''
"""Bounded LLM tool-calling loop for generated Agents."""

from __future__ import annotations

import json
import time
from copy import deepcopy
from typing import Any, Protocol

from tool_runtime import ToolRuntime, ToolRuntimeError


MAX_TOOL_ARGUMENT_BYTES = 64 * 1024
MAX_RESPONSE_BYTES = 1024 * 1024
MAX_CALLS_PER_RESPONSE = 20


class ToolLoopError(RuntimeError):
    """Base error for the tool-calling loop."""


class ToolLoopLimitError(ToolLoopError):
    """The configured step or time budget was exhausted."""


class ModelResponseError(ToolLoopError):
    """The model returned an invalid response."""


class ChatClient(Protocol):
    """Transport interface for OpenAI-compatible chat requests."""

    def complete(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        timeout_seconds: float,
    ) -> dict[str, Any]:
        ...


def _reject_constant(value: str) -> None:
    raise ValueError("Non-finite JSON number.")


def _unique_object(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    result = {}

    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key.")

        result[key] = value

    return result


class ToolCallingLoop:
    """Coordinate model responses and trusted tool dispatch."""

    def __init__(
        self,
        client: ChatClient,
        runtime: ToolRuntime,
        *,
        max_steps: int = 20,
        timeout_seconds: float = 60,
    ) -> None:
        if (
            type(max_steps) is not int
            or not 1 <= max_steps <= 100
        ):
            raise ValueError("Invalid maximum steps.")

        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(
                timeout_seconds, (int, float)
            )
            or not 0 < timeout_seconds <= 600
        ):
            raise ValueError("Invalid loop timeout.")

        self._client = client
        self._runtime = runtime
        self._max_steps = max_steps
        self._timeout_seconds = timeout_seconds
        self._used = False

    @staticmethod
    def _remaining_time(deadline: float) -> float:
        remaining = deadline - time.monotonic()

        if remaining <= 0:
            raise ToolLoopLimitError(
                "Tool loop timeout exceeded."
            )

        return remaining

    def run(
        self,
        messages: list[dict[str, Any]],
    ) -> str:
        if self._used:
            raise ToolLoopError(
                "Create a new loop and runtime for each task."
            )

        if not isinstance(messages, list) or not messages:
            raise ValueError(
                "Messages must be a non-empty list."
            )

        if not all(
            isinstance(message, dict)
            for message in messages
        ):
            raise ValueError("Invalid message history.")

        self._used = True

        history = deepcopy(messages)
        seen_call_ids: set[str] = set()

        deadline = (
            time.monotonic() + self._timeout_seconds
        )

        for step in range(self._max_steps):
            remaining = self._remaining_time(deadline)

            # Reserve the final model step for a final answer.
            tools = (
                self._runtime.model_tools()
                if step < self._max_steps - 1
                else []
            )

            allowed_names = {
                item["function"]["name"]
                for item in tools
            }

            try:
                response = self._client.complete(
                    messages=deepcopy(history),
                    tools=deepcopy(tools),
                    timeout_seconds=remaining,
                )
            except Exception as exc:
                raise ToolLoopError(
                    "Model request failed."
                ) from exc

            self._remaining_time(deadline)

            message = self._parse_response(response)

            tool_calls = message.get("tool_calls") or []

            if not tool_calls:
                content = message.get("content")

                if (
                    not isinstance(content, str)
                    or not content.strip()
                ):
                    raise ModelResponseError(
                        "Model returned no final answer."
                    )

                return content

            if not tools:
                raise ModelResponseError(
                    "Model requested tools when none "
                    "were available."
                )

            calls = self._validate_calls(
                tool_calls,
                allowed_names,
                seen_call_ids,
            )

            if len(calls) > self._runtime.remaining_calls:
                raise ToolLoopLimitError(
                    "Tool call budget exceeded."
                )

            history.append(
                {
                    "role": "assistant",
                    "content": message.get("content"),
                    "tool_calls": deepcopy(tool_calls),
                }
            )

            for call_id, name, arguments in calls:
                self._remaining_time(deadline)

                result = self._execute_call(
                    name,
                    arguments,
                )

                self._remaining_time(deadline)

                history.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json.dumps(
                            result,
                            ensure_ascii=False,
                            allow_nan=False,
                        ),
                    }
                )

        raise ToolLoopLimitError(
            "Maximum model steps exceeded."
        )

    @staticmethod
    def _parse_response(
        response: dict[str, Any],
    ) -> dict[str, Any]:
        if not isinstance(response, dict):
            raise ModelResponseError(
                "Model response must be an object."
            )

        try:
            encoded = json.dumps(
                response,
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ModelResponseError(
                "Model response is not valid JSON."
            ) from exc

        if len(encoded) > MAX_RESPONSE_BYTES:
            raise ModelResponseError(
                "Model response exceeds size limit."
            )

        try:
            choices = response["choices"]

            if (
                not isinstance(choices, list)
                or not choices
            ):
                raise TypeError("Invalid choices.")

            choice = choices[0]
            message = choice["message"]

            if choice.get("finish_reason") in {
                "length",
                "content_filter",
            }:
                raise ValueError(
                    "Incomplete model response."
                )

        except (
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
            ValueError,
        ) as exc:
            raise ModelResponseError(
                "Invalid model response structure."
            ) from exc

        if not isinstance(message, dict):
            raise ModelResponseError(
                "Invalid assistant message."
            )

        if message.get("role") != "assistant":
            raise ModelResponseError(
                "Invalid assistant role."
            )

        content = message.get("content")

        if (
            content is not None
            and not isinstance(content, str)
        ):
            raise ModelResponseError(
                "Invalid assistant content."
            )

        calls = message.get("tool_calls")

        if calls is not None and not isinstance(
            calls, list
        ):
            raise ModelResponseError(
                "Invalid tool calls."
            )

        return message

    @staticmethod
    def _validate_calls(
        tool_calls: list[dict[str, Any]],
        allowed_names: set[str],
        seen_call_ids: set[str],
    ) -> list[tuple[str, str, dict[str, Any]]]:
        if len(tool_calls) > MAX_CALLS_PER_RESPONSE:
            raise ModelResponseError(
                "Too many tool calls in one response."
            )

        validated = []
        batch_ids: set[str] = set()

        for call in tool_calls:
            if not isinstance(call, dict):
                raise ModelResponseError(
                    "Invalid tool call."
                )

            if call.get("type") != "function":
                raise ModelResponseError(
                    "Unsupported tool call type."
                )

            call_id = call.get("id")

            if (
                not isinstance(call_id, str)
                or not call_id.strip()
                or len(call_id) > 256
                or call_id in seen_call_ids
                or call_id in batch_ids
            ):
                raise ModelResponseError(
                    "Invalid or duplicate tool call ID."
                )

            function = call.get("function")

            if not isinstance(function, dict):
                raise ModelResponseError(
                    "Invalid tool function."
                )

            name = function.get("name")

            if (
                not isinstance(name, str)
                or name not in allowed_names
            ):
                raise ModelResponseError(
                    "Model requested an unavailable tool."
                )

            raw_arguments = function.get("arguments")

            if not isinstance(raw_arguments, str):
                raise ModelResponseError(
                    "Tool arguments must be a JSON string."
                )

            if (
                len(raw_arguments.encode("utf-8"))
                > MAX_TOOL_ARGUMENT_BYTES
            ):
                raise ModelResponseError(
                    "Tool arguments exceed size limit."
                )

            try:
                arguments = json.loads(
                    raw_arguments,
                    parse_constant=_reject_constant,
                    object_pairs_hook=_unique_object,
                )
            except (
                ValueError,
                RecursionError,
            ) as exc:
                raise ModelResponseError(
                    "Invalid tool argument JSON."
                ) from exc

            if not isinstance(arguments, dict):
                raise ModelResponseError(
                    "Tool arguments must be an object."
                )

            batch_ids.add(call_id)

            validated.append(
                (call_id, name, arguments)
            )

        seen_call_ids.update(batch_ids)

        return validated

    def _execute_call(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            result = self._runtime.call(
                name,
                arguments,
            )

            return {
                "ok": True,
                "result": result,
            }

        except ToolRuntimeError as exc:
            # Do not expose internal exception details
            # or executor diagnostics to the model.
            return {
                "ok": False,
                "error": type(exc).__name__,
            }
'''.lstrip()


class ToolLoopGenerator:
    """Generate the target Agent tool-calling coordinator."""

    def generate(
        self,
        context: GenerationContext,
    ) -> dict[str, str]:
        if not context.tools:
            return {}

        return {
            "tool_loop.py": TOOL_LOOP_TEMPLATE,
        }
