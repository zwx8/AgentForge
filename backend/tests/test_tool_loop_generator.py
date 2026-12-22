from __future__ import annotations

import json
import sys
import types
from copy import deepcopy

import pytest

from backend.app.agents.generator.context import GenerationContext
from backend.app.agents.generator.tool_loop_generator import (
    ToolLoopGenerator,
)
from backend.app.agents.generator.tool_runtime_generator import (
    ToolRuntimeGenerator,
)


@pytest.fixture
def spec():
    return {
        "schema_version": "1.1",
        "name": "statistics_agent",
        "goal": "Calculate numerical statistics.",
        "model": {
            "provider": "ollama",
            "model": "qwen3:4b-instruct",
            "temperature": 0.2,
            "max_output_tokens": 2048,
        },
        "tools": [
            {
                "name": "numerical_statistics",
                "description": "Calculate numerical statistics.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "numbers": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 1,
                        }
                    },
                    "required": ["numbers"],
                    "additionalProperties": False,
                },
                "status": "available",
                "requires_approval": False,
            }
        ],
        "retrieval": {
            "enabled": False,
            "top_k": 5,
            "rerank": False,
        },
        "memory": {
            "conversation_memory": False,
            "long_term_memory": False,
        },
        "runtime": {
            "max_steps": 20,
            "max_tool_calls": 5,
            "timeout_seconds": 30,
            "require_approval_for_side_effects": True,
        },
    }


@pytest.fixture
def modules(spec, tmp_path, monkeypatch):
    context = GenerationContext.create(spec)

    runtime_source = ToolRuntimeGenerator().generate(context)["tool_runtime.py"]

    loop_source = ToolLoopGenerator().generate(context)["tool_loop.py"]

    runtime_module = types.ModuleType("tool_runtime")

    runtime_module.__file__ = str(tmp_path / "tool_runtime.py")

    monkeypatch.setitem(
        sys.modules,
        "tool_runtime",
        runtime_module,
    )

    exec(
        compile(
            runtime_source,
            runtime_module.__file__,
            "exec",
        ),
        runtime_module.__dict__,
    )

    loop_module = types.ModuleType("tool_loop")

    loop_module.__file__ = str(tmp_path / "tool_loop.py")

    exec(
        compile(
            loop_source,
            loop_module.__file__,
            "exec",
        ),
        loop_module.__dict__,
    )

    return runtime_module, loop_module


class FakeExecutor:
    def __init__(self, error=None):
        self.calls = []
        self.error = error

    def execute(self, **kwargs):
        self.calls.append(deepcopy(kwargs))

        if self.error is not None:
            raise self.error

        numbers = kwargs["arguments"]["numbers"]

        return {"mean": sum(numbers) / len(numbers)}


class FakeChatClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def complete(
        self,
        *,
        messages,
        tools,
        timeout_seconds,
    ):
        self.calls.append(
            {
                "messages": deepcopy(messages),
                "tools": deepcopy(tools),
                "timeout_seconds": timeout_seconds,
            }
        )

        if not self.responses:
            raise RuntimeError("No response available.")

        response = self.responses.pop(0)

        if isinstance(response, Exception):
            raise response

        return response


def answer(content="The mean is 20."):
    return {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": content,
                },
            }
        ]
    }


def tool_call(
    call_id="call_1",
    name="numerical_statistics",
    arguments='{"numbers": [10, 20, 30]}',
):
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments,
        },
    }


def tool_response(*calls):
    return {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": list(calls),
                },
            }
        ]
    }


@pytest.fixture
def messages():
    return [
        {
            "role": "system",
            "content": "Calculate statistics.",
        },
        {
            "role": "user",
            "content": "Calculate the mean of 10, 20, 30.",
        },
    ]


@pytest.fixture
def make_loop(modules, spec):
    runtime_module, loop_module = modules

    def factory(
        responses,
        *,
        enabled=True,
        approval=False,
        executor=True,
        executor_error=None,
        max_tool_calls=5,
        max_steps=20,
        timeout_seconds=60,
    ):
        tool = spec["tools"][0]

        manifest = [
            {
                "name": tool["name"],
                "description": tool["description"],
                "input_schema": tool["input_schema"],
                "module": "tools.numerical_statistics",
                "entry_point": "execute",
                "requires_approval": approval,
                "execution_enabled": enabled,
            }
        ]

        fake_executor = FakeExecutor(error=executor_error) if executor else None

        runtime = runtime_module.ToolRuntime(
            runtime_module.ToolRegistry(manifest),
            executor=fake_executor,
            max_tool_calls=max_tool_calls,
        )

        client = FakeChatClient(responses)

        loop = loop_module.ToolCallingLoop(
            client,
            runtime,
            max_steps=max_steps,
            timeout_seconds=timeout_seconds,
        )

        return loop, client, fake_executor, runtime

    return factory


def test_generate_loop_file(spec):
    files = ToolLoopGenerator().generate(GenerationContext.create(spec))

    assert set(files) == {"tool_loop.py"}

    compile(
        files["tool_loop.py"],
        "tool_loop.py",
        "exec",
    )


def test_no_tools_returns_empty_files(spec):
    spec["tools"] = []
    spec["runtime"]["max_tool_calls"] = 0

    context = GenerationContext.create(spec)

    assert ToolLoopGenerator().generate(context) == {}


def test_direct_final_answer(make_loop, messages):
    loop, client, executor, _ = make_loop([answer()])

    assert loop.run(messages) == "The mean is 20."
    assert len(client.calls) == 1
    assert executor.calls == []


def test_single_tool_call(make_loop, messages):
    loop, client, executor, runtime = make_loop(
        [
            tool_response(tool_call()),
            answer(),
        ]
    )

    assert loop.run(messages) == "The mean is 20."
    assert len(client.calls) == 2
    assert len(executor.calls) == 1
    assert runtime.call_count == 1


def test_tool_result_feedback(make_loop, messages):
    loop, client, _, _ = make_loop(
        [
            tool_response(tool_call()),
            answer(),
        ]
    )

    loop.run(messages)

    history = client.calls[1]["messages"]

    assert history[-2]["role"] == "assistant"
    assert history[-1]["role"] == "tool"
    assert history[-1]["tool_call_id"] == "call_1"

    assert json.loads(history[-1]["content"]) == {
        "ok": True,
        "result": {"mean": 20.0},
    }


def test_multiple_tools_in_one_response(
    make_loop,
    messages,
):
    loop, client, executor, runtime = make_loop(
        [
            tool_response(
                tool_call("call_1"),
                tool_call("call_2"),
            ),
            answer(),
        ]
    )

    loop.run(messages)

    assert len(executor.calls) == 2
    assert runtime.call_count == 2

    history = client.calls[1]["messages"]

    assert history[-2]["tool_call_id"] == "call_1"
    assert history[-1]["tool_call_id"] == "call_2"


def test_multiple_tool_rounds(make_loop, messages):
    loop, client, executor, _ = make_loop(
        [
            tool_response(tool_call("call_1")),
            tool_response(tool_call("call_2")),
            answer(),
        ]
    )

    loop.run(messages)

    assert len(client.calls) == 3
    assert len(executor.calls) == 2


def test_original_messages_are_not_modified(
    make_loop,
    messages,
):
    original = deepcopy(messages)

    loop, _, _, _ = make_loop(
        [
            tool_response(tool_call()),
            answer(),
        ]
    )

    loop.run(messages)

    assert messages == original


@pytest.mark.parametrize(
    "options",
    [
        {"enabled": False},
        {"approval": True},
        {"executor": False},
        {"max_tool_calls": 0},
    ],
)
def test_unavailable_tools_are_not_exposed(
    make_loop,
    messages,
    options,
):
    loop, client, _, _ = make_loop(
        [answer()],
        **options,
    )

    loop.run(messages)

    assert client.calls[0]["tools"] == []


def test_unavailable_tool_call_is_rejected(
    modules,
    make_loop,
    messages,
):
    _, loop_module = modules

    loop, _, executor, _ = make_loop(
        [tool_response(tool_call())],
        enabled=False,
    )

    with pytest.raises(loop_module.ModelResponseError):
        loop.run(messages)

    assert executor.calls == []


def test_unknown_tool_is_rejected(
    modules,
    make_loop,
    messages,
):
    _, loop_module = modules

    loop, _, executor, _ = make_loop([tool_response(tool_call(name="unknown_tool"))])

    with pytest.raises(
        loop_module.ModelResponseError,
        match="unavailable tool",
    ):
        loop.run(messages)

    assert executor.calls == []


@pytest.mark.parametrize(
    "arguments",
    [
        "{invalid",
        "[]",
        "null",
        '{"numbers": [NaN]}',
        '{"numbers": [Infinity]}',
        '{"numbers": [1], "numbers": [2]}',
        {"numbers": [1]},
    ],
)
def test_invalid_argument_json(
    modules,
    make_loop,
    messages,
    arguments,
):
    _, loop_module = modules

    loop, _, executor, _ = make_loop([tool_response(tool_call(arguments=arguments))])

    with pytest.raises(loop_module.ModelResponseError):
        loop.run(messages)

    assert executor.calls == []


def test_schema_error_is_returned_to_model(
    make_loop,
    messages,
):
    loop, client, executor, runtime = make_loop(
        [
            tool_response(tool_call(arguments="{}")),
            answer("Please provide numbers."),
        ]
    )

    result = loop.run(messages)

    assert result == "Please provide numbers."
    assert executor.calls == []
    assert runtime.call_count == 1

    feedback = json.loads(client.calls[1]["messages"][-1]["content"])

    assert feedback == {
        "ok": False,
        "error": "ToolArgumentError",
    }


def test_executor_error_is_sanitized(
    make_loop,
    messages,
):
    loop, client, _, _ = make_loop(
        [
            tool_response(tool_call()),
            answer("Unable to calculate."),
        ],
        executor_error=RuntimeError("Internal confidential diagnostic."),
    )

    loop.run(messages)

    feedback = client.calls[1]["messages"][-1]["content"]

    assert "confidential" not in feedback

    assert json.loads(feedback) == {
        "ok": False,
        "error": "ToolExecutionError",
    }


def test_duplicate_call_ids_in_batch(
    modules,
    make_loop,
    messages,
):
    _, loop_module = modules

    loop, _, executor, _ = make_loop(
        [
            tool_response(
                tool_call("same_id"),
                tool_call("same_id"),
            )
        ]
    )

    with pytest.raises(
        loop_module.ModelResponseError,
        match="duplicate",
    ):
        loop.run(messages)

    assert executor.calls == []


def test_duplicate_call_ids_across_rounds(
    modules,
    make_loop,
    messages,
):
    _, loop_module = modules

    loop, _, executor, _ = make_loop(
        [
            tool_response(tool_call("same_id")),
            tool_response(tool_call("same_id")),
        ]
    )

    with pytest.raises(
        loop_module.ModelResponseError,
        match="duplicate",
    ):
        loop.run(messages)

    assert len(executor.calls) == 1


def test_batch_exceeding_budget_is_rejected(
    modules,
    make_loop,
    messages,
):
    _, loop_module = modules

    loop, _, executor, _ = make_loop(
        [
            tool_response(
                tool_call("call_1"),
                tool_call("call_2"),
            )
        ],
        max_tool_calls=1,
    )

    with pytest.raises(loop_module.ToolLoopLimitError):
        loop.run(messages)

    assert executor.calls == []


def test_exhausted_budget_removes_tools(
    make_loop,
    messages,
):
    loop, client, _, runtime = make_loop(
        [
            tool_response(tool_call()),
            answer(),
        ],
        max_tool_calls=1,
    )

    loop.run(messages)

    assert runtime.remaining_calls == 0
    assert client.calls[1]["tools"] == []


def test_last_step_reserved_for_answer(
    make_loop,
    messages,
):
    loop, client, _, _ = make_loop(
        [
            tool_response(tool_call()),
            answer(),
        ],
        max_steps=2,
    )

    loop.run(messages)

    assert len(client.calls) == 2
    assert client.calls[1]["tools"] == []


def test_single_step_disables_tools(
    make_loop,
    messages,
):
    loop, client, _, _ = make_loop(
        [answer()],
        max_steps=1,
    )

    loop.run(messages)

    assert client.calls[0]["tools"] == []


def test_model_cannot_exceed_step_budget(
    modules,
    make_loop,
    messages,
):
    _, loop_module = modules

    loop, client, executor, _ = make_loop(
        [
            tool_response(tool_call("call_1")),
            tool_response(tool_call("call_2")),
        ],
        max_steps=2,
    )

    with pytest.raises(loop_module.ModelResponseError):
        loop.run(messages)

    assert len(client.calls) == 2
    assert len(executor.calls) == 1


@pytest.mark.parametrize(
    "response",
    [
        None,
        {},
        {"choices": []},
        {"choices": [{"message": None}]},
        answer(""),
        answer("   "),
        answer(123),
        {
            "choices": [
                {
                    "message": {
                        "role": "user",
                        "content": "Invalid role.",
                    }
                }
            ]
        },
    ],
)
def test_invalid_model_response(
    modules,
    make_loop,
    messages,
    response,
):
    _, loop_module = modules

    loop, _, _, _ = make_loop([response])

    with pytest.raises(loop_module.ModelResponseError):
        loop.run(messages)


def test_provider_error_is_wrapped(
    modules,
    make_loop,
    messages,
):
    _, loop_module = modules

    loop, _, _, _ = make_loop([RuntimeError("Provider unavailable.")])

    with pytest.raises(
        loop_module.ToolLoopError,
        match="Model request failed",
    ) as exc:
        loop.run(messages)

    assert isinstance(
        exc.value.__cause__,
        RuntimeError,
    )


def test_loop_cannot_be_reused(
    modules,
    make_loop,
    messages,
):
    _, loop_module = modules

    loop, _, _, _ = make_loop([answer()])

    loop.run(messages)

    with pytest.raises(
        loop_module.ToolLoopError,
        match="new loop",
    ):
        loop.run(messages)


def test_timeout_before_model_call(
    modules,
    make_loop,
    messages,
    monkeypatch,
):
    _, loop_module = modules

    loop, client, _, _ = make_loop(
        [answer()],
        timeout_seconds=1,
    )

    clock = iter([100.0, 102.0])

    monkeypatch.setattr(
        loop_module.time,
        "monotonic",
        lambda: next(clock),
    )

    with pytest.raises(loop_module.ToolLoopLimitError):
        loop.run(messages)

    assert client.calls == []


def test_timeout_after_model_call(
    modules,
    make_loop,
    messages,
    monkeypatch,
):
    _, loop_module = modules

    loop, client, executor, _ = make_loop(
        [tool_response(tool_call())],
        timeout_seconds=1,
    )

    clock = iter([100.0, 100.1, 102.0])

    monkeypatch.setattr(
        loop_module.time,
        "monotonic",
        lambda: next(clock),
    )

    with pytest.raises(loop_module.ToolLoopLimitError):
        loop.run(messages)

    assert len(client.calls) == 1
    assert executor.calls == []


@pytest.mark.parametrize(
    "options",
    [
        {"max_steps": 0},
        {"max_steps": 101},
        {"timeout_seconds": 0},
        {"timeout_seconds": 601},
    ],
)
def test_invalid_loop_configuration(
    make_loop,
    options,
):
    with pytest.raises(ValueError):
        make_loop([], **options)


def test_incomplete_model_response(
    modules,
    make_loop,
    messages,
):
    _, loop_module = modules

    response = answer()
    response["choices"][0]["finish_reason"] = "length"

    loop, _, _, _ = make_loop([response])

    with pytest.raises(loop_module.ModelResponseError):
        loop.run(messages)


def test_oversized_tool_arguments(
    modules,
    make_loop,
    messages,
):
    _, loop_module = modules

    arguments = json.dumps({"numbers": "x" * (64 * 1024)})

    loop, _, executor, _ = make_loop([tool_response(tool_call(arguments=arguments))])

    with pytest.raises(
        loop_module.ModelResponseError,
        match="size limit",
    ):
        loop.run(messages)

    assert executor.calls == []
