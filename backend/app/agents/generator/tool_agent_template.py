from __future__ import annotations

TOOL_AGENT_TEMPLATE = '''from __future__ import annotations

from copy import deepcopy
from typing import Any

from chat_client import ChatClient
from config import AgentSettings
from tool_loop import ToolCallingLoop
from tool_runtime import (
    ToolExecutor,
    ToolRegistry,
    ToolRuntime,
)


class Agent:
    """Standalone Agent with bounded tool-calling support.

    Generated business tools are never imported directly
    by this Agent.

    Tool execution requires an explicitly supplied trusted
    executor and enabled tool metadata.
    """

    def __init__(
        self,
        settings: AgentSettings,
        *,
        client: ChatClient | None = None,
        registry: ToolRegistry | None = None,
        executor: ToolExecutor | None = None,
    ) -> None:
        self.settings = settings

        self._client = (
            client
            if client is not None
            else ChatClient(settings)
        )

        self._registry = (
            registry
            if registry is not None
            else ToolRegistry.from_file()
        )

        self._executor = executor

        self.messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": settings.goal,
            }
        ]

    def run(self, user_input: str) -> str:
        """Execute one task with a fresh runtime budget."""

        if not isinstance(user_input, str):
            raise TypeError(
                "User input must be a string."
            )

        user_input = user_input.strip()

        if not user_input:
            raise ValueError(
                "User input cannot be empty."
            )

        user_message = {
            "role": "user",
            "content": user_input,
        }

        if self.settings.conversation_memory:
            messages = deepcopy(self.messages)
        else:
            messages = [
                {
                    "role": "system",
                    "content": self.settings.goal,
                }
            ]

        messages.append(user_message)

        runtime = ToolRuntime(
            self._registry,
            executor=self._executor,
            max_tool_calls=(
                self.settings.max_tool_calls
            ),
            timeout_seconds=(
                self.settings.timeout_seconds
            ),
        )

        loop = ToolCallingLoop(
            self._client,
            runtime,
            max_steps=self.settings.max_steps,
            timeout_seconds=(
                self.settings.timeout_seconds
            ),
        )

        answer = loop.run(messages)

        if not isinstance(answer, str):
            raise RuntimeError(
                "Agent response must be a string."
            )

        if self.settings.conversation_memory:
            self.messages.extend(
                [
                    user_message,
                    {
                        "role": "assistant",
                        "content": answer,
                    },
                ]
            )

        return answer
'''
