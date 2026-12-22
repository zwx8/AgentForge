from __future__ import annotations

import subprocess
import sys

import pytest

from backend.app.agents.generator.exporter import (
    export_project_to_directory,
)
from backend.app.agents.generator.tool_project_assembler import (
    ToolProjectAssembler,
)

pytest_plugins = ("backend.tests.test_tool_project_assembler",)


@pytest.fixture
def generated_project(
    context,
    project_files,
    tmp_path,
):
    files = ToolProjectAssembler().assemble(
        context,
        project_files,
    )

    project_dir = tmp_path / "generated_agent"

    export_project_to_directory(
        files,
        project_dir,
    )

    return project_dir


def run_generated_script(
    project_dir,
    source,
):
    result = subprocess.run(
        [sys.executable, "-c", source],
        cwd=project_dir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"

    return result.stdout


def test_generated_modules_can_import(
    generated_project,
):
    run_generated_script(
        generated_project,
        """
from agent import Agent
from config import load_settings
from chat_client import ChatClient
from tool_runtime import ToolRegistry, ToolRuntime
from tool_loop import ToolCallingLoop

settings = load_settings()

assert settings.max_steps == 20
assert settings.max_tool_calls == 5
assert settings.timeout_seconds == 30

assert callable(ChatClient.complete)

registry = ToolRegistry.from_file()

assert registry.names == ("numerical_statistics",)
assert registry.model_tools() == []
""",
    )


def test_generated_manifest_disabled_by_default(
    generated_project,
):
    run_generated_script(
        generated_project,
        """
from tool_runtime import ToolRegistry, ToolRuntime

registry = ToolRegistry.from_file()

tool = registry.get("numerical_statistics")

assert tool["execution_enabled"] is False

runtime = ToolRuntime(registry)

assert runtime.model_tools() == []
assert runtime.call_count == 0
""",
    )


def test_generated_agent_without_executor(
    generated_project,
):
    run_generated_script(
        generated_project,
        """
from agent import Agent
from config import load_settings


class FakeClient:
    def complete(
        self,
        *,
        messages,
        tools,
        timeout_seconds,
    ):
        assert tools == []

        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Tools are unavailable.",
                    },
                    "finish_reason": "stop",
                }
            ]
        }


agent = Agent(
    load_settings(),
    client=FakeClient(),
)

answer = agent.run("Calculate the mean.")

assert answer == "Tools are unavailable."
""",
    )


def test_generated_agent_tool_call_roundtrip(
    generated_project,
):
    run_generated_script(
        generated_project,
        """
import json
import statistics
import sys

from agent import Agent
from config import load_settings
from tool_runtime import ToolRegistry


class TrustedExecutor:
    def __init__(self):
        self.calls = []

    def execute(
        self,
        *,
        module,
        entry_point,
        arguments,
        timeout_seconds,
    ):
        assert module == "tools.numerical_statistics"
        assert entry_point == "execute"

        self.calls.append(arguments)

        return {
            "mean": statistics.mean(
                arguments["numbers"]
            )
        }


class FakeClient:
    def __init__(self):
        self.calls = 0

    def complete(
        self,
        *,
        messages,
        tools,
        timeout_seconds,
    ):
        self.calls += 1

        if self.calls == 1:
            assert len(tools) == 1

            assert (
                tools[0]["function"]["name"]
                == "numerical_statistics"
            )

            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "numerical_statistics",
                                        "arguments": json.dumps({
                                            "numbers": [10, 20, 30]
                                        }),
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            }

        assert messages[-1]["role"] == "tool"

        assert (
            messages[-1]["tool_call_id"]
            == "call_1"
        )

        payload = json.loads(
            messages[-1]["content"]
        )

        assert payload["ok"] is True
        assert payload["result"]["mean"] == 20

        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "The mean is 20.",
                    },
                    "finish_reason": "stop",
                }
            ]
        }


original_registry = ToolRegistry.from_file()

tool = original_registry.get(
    "numerical_statistics"
)

# Enable only the trusted test implementation,
# using an in-memory registry.
tool["execution_enabled"] = True

registry = ToolRegistry([tool])

executor = TrustedExecutor()
client = FakeClient()

agent = Agent(
    load_settings(),
    client=client,
    registry=registry,
    executor=executor,
)

answer = agent.run(
    "Calculate the mean of 10, 20 and 30."
)

assert answer == "The mean is 20."
assert client.calls == 2
assert len(executor.calls) == 1

assert executor.calls[0] == {
    "numbers": [10, 20, 30]
}

# Generated business source was never imported.
assert "tools.numerical_statistics" not in sys.modules

# The original on-disk manifest remains disabled.
assert (
    ToolRegistry.from_file()
    .get("numerical_statistics")
    ["execution_enabled"]
    is False
)
""",
    )


def test_generated_agent_fresh_task_budget(
    generated_project,
):
    run_generated_script(
        generated_project,
        """
import json
import statistics

from dataclasses import replace

from agent import Agent
from config import load_settings
from tool_runtime import ToolRegistry


class TrustedExecutor:
    def __init__(self):
        self.calls = 0

    def execute(
        self,
        *,
        module,
        entry_point,
        arguments,
        timeout_seconds,
    ):
        self.calls += 1

        return {
            "mean": statistics.mean(
                arguments["numbers"]
            )
        }


class FakeClient:
    def complete(
        self,
        *,
        messages,
        tools,
        timeout_seconds,
    ):
        if messages[-1]["role"] == "user":
            assert len(tools) == 1

            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "numerical_statistics",
                                        "arguments": json.dumps({
                                            "numbers": [10, 20, 30]
                                        }),
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            }

        assert messages[-1]["role"] == "tool"

        # Each task has a one-call budget.
        assert tools == []

        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "20",
                    },
                    "finish_reason": "stop",
                }
            ]
        }


tool = ToolRegistry.from_file().get(
    "numerical_statistics"
)

tool["execution_enabled"] = True

settings = replace(
    load_settings(),
    max_tool_calls=1,
)

executor = TrustedExecutor()

agent = Agent(
    settings,
    client=FakeClient(),
    registry=ToolRegistry([tool]),
    executor=executor,
)

assert agent.run("First task") == "20"
assert agent.run("Second task") == "20"

assert executor.calls == 2
""",
    )


def test_generated_agent_approval_tool_hidden(
    generated_project,
):
    run_generated_script(
        generated_project,
        """
from agent import Agent
from config import load_settings
from tool_runtime import ToolRegistry


class TrustedExecutor:
    def execute(self, **kwargs):
        raise AssertionError(
            "Approval-required tool must not execute."
        )


class FakeClient:
    def complete(
        self,
        *,
        messages,
        tools,
        timeout_seconds,
    ):
        assert tools == []

        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Approval required.",
                    },
                    "finish_reason": "stop",
                }
            ]
        }


tool = ToolRegistry.from_file().get(
    "numerical_statistics"
)

tool["execution_enabled"] = True
tool["requires_approval"] = True

agent = Agent(
    load_settings(),
    client=FakeClient(),
    registry=ToolRegistry([tool]),
    executor=TrustedExecutor(),
)

assert agent.run("Execute tool") == "Approval required."
""",
    )


def test_generated_agent_conversation_memory(
    generated_project,
):
    run_generated_script(
        generated_project,
        """
from dataclasses import replace

from agent import Agent
from config import load_settings


class FakeClient:
    def __init__(self):
        self.calls = 0

    def complete(
        self,
        *,
        messages,
        tools,
        timeout_seconds,
    ):
        self.calls += 1

        if self.calls == 2:
            assert messages[-3] == {
                "role": "user",
                "content": "First question",
            }

            assert messages[-2] == {
                "role": "assistant",
                "content": "Answer 1",
            }

        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": f"Answer {self.calls}",
                    },
                    "finish_reason": "stop",
                }
            ]
        }


settings = replace(
    load_settings(),
    conversation_memory=True,
)

agent = Agent(
    settings,
    client=FakeClient(),
)

assert agent.run("First question") == "Answer 1"
assert agent.run("Second question") == "Answer 2"

assert len(agent.messages) == 5
""",
    )


def test_generated_agent_failed_task_not_remembered(
    generated_project,
):
    run_generated_script(
        generated_project,
        """
from dataclasses import replace

from agent import Agent
from config import load_settings


class FailingClient:
    def complete(self, **kwargs):
        raise RuntimeError("Model unavailable.")


settings = replace(
    load_settings(),
    conversation_memory=True,
)

agent = Agent(
    settings,
    client=FailingClient(),
)

try:
    agent.run("Failed question")
except Exception:
    pass
else:
    raise AssertionError(
        "The task should have failed."
    )

assert len(agent.messages) == 1
assert agent.messages[0]["role"] == "system"
""",
    )


def test_generated_http_client_request(
    generated_project,
):
    run_generated_script(
        generated_project,
        """
import json

from unittest.mock import patch

from chat_client import ChatClient
from config import load_settings


class FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, size):
        return json.dumps({
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "OK",
                    },
                    "finish_reason": "stop",
                }
            ]
        }).encode("utf-8")


settings = load_settings()
client = ChatClient(settings)

with patch(
    "chat_client.urlopen",
    return_value=FakeResponse(),
) as mock_urlopen:

    response = client.complete(
        messages=[
            {
                "role": "user",
                "content": "Hello",
            }
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "example",
                    "parameters": {
                        "type": "object",
                    },
                },
            }
        ],
        timeout_seconds=5,
    )

    request = mock_urlopen.call_args.args[0]

    payload = json.loads(
        request.data.decode("utf-8")
    )

    assert request.get_method() == "POST"

    assert request.full_url.endswith(
        "/chat/completions"
    )

    assert payload["model"] == settings.model
    assert payload["stream"] is False
    assert payload["tool_choice"] == "auto"
    assert len(payload["tools"]) == 1

    assert (
        mock_urlopen.call_args.kwargs["timeout"]
        == 5
    )

    assert (
        response["choices"][0]["message"]["content"]
        == "OK"
    )
""",
    )
