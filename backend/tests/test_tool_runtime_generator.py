from __future__ import annotations

import json
import types

import pytest

from backend.app.agents.generator.context import GenerationContext
from backend.app.agents.generator.tool_runtime_generator import (
    ToolRuntimeGenerator,
)


@pytest.fixture
def spec():
    return {
        "schema_version": "1.1",
        "name": "statistics_agent",
        "goal": "Calculate descriptive statistics.",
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
def manifest(spec):
    tool = spec["tools"][0]

    return [
        {
            "name": tool["name"],
            "description": tool["description"],
            "input_schema": tool["input_schema"],
            "requires_approval": False,
            "module": "tools.numerical_statistics",
            "entry_point": "execute",
            "generation_status": "generated",
            "execution_enabled": True,
        }
    ]


@pytest.fixture
def runtime_module(spec, tmp_path):
    context = GenerationContext.create(spec)

    files = ToolRuntimeGenerator().generate(context)

    source = files["tool_runtime.py"]

    module = types.ModuleType("generated_tool_runtime")

    module.__file__ = str(tmp_path / "tool_runtime.py")

    # Execute only the trusted, deterministic runtime template.
    # Never execute LLM-generated business source in these tests.
    exec(
        compile(
            source,
            module.__file__,
            "exec",
        ),
        module.__dict__,
    )

    return module


class FakeExecutor:
    def __init__(self, result=None, error=None):
        self.result = {"mean": 20} if result is None else result

        self.error = error
        self.calls = []

    def execute(
        self,
        *,
        module,
        entry_point,
        arguments,
        timeout_seconds,
    ):
        self.calls.append(
            {
                "module": module,
                "entry_point": entry_point,
                "arguments": arguments,
                "timeout_seconds": timeout_seconds,
            }
        )

        if self.error is not None:
            raise self.error

        return self.result


def test_generate_runtime_file(spec):
    context = GenerationContext.create(spec)

    files = ToolRuntimeGenerator().generate(context)

    assert set(files) == {"tool_runtime.py"}

    compile(
        files["tool_runtime.py"],
        "tool_runtime.py",
        "exec",
    )


def test_no_tools_returns_empty_files(spec):
    spec["tools"] = []
    spec["runtime"]["max_tool_calls"] = 0

    context = GenerationContext.create(spec)

    assert ToolRuntimeGenerator().generate(context) == {}


def test_required_dependencies():
    assert ToolRuntimeGenerator().required_dependencies == ("jsonschema>=4.23,<5.0",)


def test_registry_loads_manifest(
    runtime_module,
    manifest,
):
    registry = runtime_module.ToolRegistry(manifest)

    assert registry.names == ("numerical_statistics",)


def test_registry_loads_manifest_file(
    runtime_module,
    manifest,
    tmp_path,
):
    path = tmp_path / "manifest.json"

    path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    registry = runtime_module.ToolRegistry.from_file(path)

    assert len(registry.names) == 1


def test_unknown_tool_is_rejected(
    runtime_module,
    manifest,
):
    registry = runtime_module.ToolRegistry(manifest)

    with pytest.raises(
        runtime_module.ToolNotFoundError,
    ):
        registry.get("unknown")


def test_duplicate_tool_is_rejected(
    runtime_module,
    manifest,
):
    manifest.append(manifest[0].copy())

    with pytest.raises(
        runtime_module.ToolRuntimeError,
        match="Duplicate tool",
    ):
        runtime_module.ToolRegistry(manifest)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("module", "os"),
        ("entry_point", "other"),
        ("execution_enabled", "true"),
        ("requires_approval", 1),
        ("name", "../unsafe"),
        ("input_schema", {"type": "invalid"}),
    ],
)
def test_invalid_manifest_is_rejected(
    runtime_module,
    manifest,
    field,
    value,
):
    manifest[0][field] = value

    with pytest.raises(
        runtime_module.ToolRuntimeError,
    ):
        runtime_module.ToolRegistry(manifest)


def test_schema_reference_is_rejected(
    runtime_module,
    manifest,
):
    manifest[0]["input_schema"]["properties"] = {
        "numbers": {"$ref": "https://example.com/schema.json"}
    }

    with pytest.raises(
        runtime_module.ToolRuntimeError,
        match="references",
    ):
        runtime_module.ToolRegistry(manifest)


def test_valid_arguments(
    runtime_module,
    manifest,
):
    registry = runtime_module.ToolRegistry(manifest)

    registry.validate_arguments(
        "numerical_statistics",
        {"numbers": [10, 20, 30]},
    )


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"numbers": []},
        {"numbers": "invalid"},
        {"numbers": [10, "20"]},
        {"numbers": [True]},
        {"numbers": [float("nan")]},
        {"numbers": [float("inf")]},
        {"numbers": [1], "extra": True},
    ],
)
def test_invalid_arguments_are_rejected(
    runtime_module,
    manifest,
    arguments,
):
    registry = runtime_module.ToolRegistry(manifest)

    with pytest.raises(
        runtime_module.ToolArgumentError,
    ):
        registry.validate_arguments(
            "numerical_statistics",
            arguments,
        )


def test_model_tool_schema(
    runtime_module,
    manifest,
):
    registry = runtime_module.ToolRegistry(manifest)

    tools = registry.model_tools()

    assert len(tools) == 1
    assert tools[0]["type"] == "function"

    assert tools[0]["function"]["name"] == ("numerical_statistics")


def test_disabled_tool_not_exposed(
    runtime_module,
    manifest,
):
    manifest[0]["execution_enabled"] = False

    registry = runtime_module.ToolRegistry(manifest)

    assert registry.model_tools() == []


def test_approval_tool_not_exposed(
    runtime_module,
    manifest,
):
    manifest[0]["requires_approval"] = True

    registry = runtime_module.ToolRegistry(manifest)

    assert registry.model_tools() == []


def test_disabled_tool_cannot_execute(
    runtime_module,
    manifest,
):
    manifest[0]["execution_enabled"] = False

    executor = FakeExecutor()

    runtime = runtime_module.ToolRuntime(
        runtime_module.ToolRegistry(manifest),
        executor=executor,
    )

    with pytest.raises(
        runtime_module.ToolDisabledError,
    ):
        runtime.call(
            "numerical_statistics",
            {"numbers": [10, 20]},
        )

    assert executor.calls == []


def test_approval_required_tool_cannot_execute(
    runtime_module,
    manifest,
):
    manifest[0]["requires_approval"] = True

    executor = FakeExecutor()

    runtime = runtime_module.ToolRuntime(
        runtime_module.ToolRegistry(manifest),
        executor=executor,
    )

    with pytest.raises(
        runtime_module.ToolApprovalRequiredError,
    ):
        runtime.call(
            "numerical_statistics",
            {"numbers": [10, 20]},
        )

    assert executor.calls == []


def test_missing_executor_disables_execution(
    runtime_module,
    manifest,
):
    runtime = runtime_module.ToolRuntime(
        runtime_module.ToolRegistry(manifest),
    )

    assert runtime.model_tools() == []

    with pytest.raises(
        runtime_module.ToolDisabledError,
        match="No trusted",
    ):
        runtime.call(
            "numerical_statistics",
            {"numbers": [10, 20]},
        )


def test_dispatch_to_trusted_executor(
    runtime_module,
    manifest,
):
    executor = FakeExecutor(result={"mean": 20})

    runtime = runtime_module.ToolRuntime(
        runtime_module.ToolRegistry(manifest),
        executor=executor,
        timeout_seconds=15,
    )

    result = runtime.call(
        "numerical_statistics",
        {"numbers": [10, 20, 30]},
    )

    assert result == {"mean": 20}
    assert runtime.call_count == 1

    assert executor.calls == [
        {
            "module": "tools.numerical_statistics",
            "entry_point": "execute",
            "arguments": {"numbers": [10, 20, 30]},
            "timeout_seconds": 15,
        }
    ]


def test_tool_call_limit(
    runtime_module,
    manifest,
):
    executor = FakeExecutor()

    runtime = runtime_module.ToolRuntime(
        runtime_module.ToolRegistry(manifest),
        executor=executor,
        max_tool_calls=1,
    )

    runtime.call(
        "numerical_statistics",
        {"numbers": [10]},
    )

    assert runtime.remaining_calls == 0
    assert runtime.model_tools() == []

    with pytest.raises(
        runtime_module.ToolLimitError,
    ):
        runtime.call(
            "numerical_statistics",
            {"numbers": [20]},
        )

    assert len(executor.calls) == 1


def test_invalid_call_consumes_budget(
    runtime_module,
    manifest,
):
    executor = FakeExecutor()

    runtime = runtime_module.ToolRuntime(
        runtime_module.ToolRegistry(manifest),
        executor=executor,
        max_tool_calls=1,
    )

    with pytest.raises(
        runtime_module.ToolArgumentError,
    ):
        runtime.call(
            "numerical_statistics",
            {},
        )

    assert runtime.remaining_calls == 0
    assert executor.calls == []


def test_executor_error_is_wrapped(
    runtime_module,
    manifest,
):
    runtime = runtime_module.ToolRuntime(
        runtime_module.ToolRegistry(manifest),
        executor=FakeExecutor(error=RuntimeError("Execution failed.")),
    )

    with pytest.raises(
        runtime_module.ToolExecutionError,
    ):
        runtime.call(
            "numerical_statistics",
            {"numbers": [10]},
        )


@pytest.mark.parametrize(
    "result",
    [
        ["invalid"],
        {"value": float("nan")},
        {"value": object()},
        {"value": "x" * (64 * 1024)},
    ],
)
def test_invalid_result_is_rejected(
    runtime_module,
    manifest,
    result,
):
    runtime = runtime_module.ToolRuntime(
        runtime_module.ToolRegistry(manifest),
        executor=FakeExecutor(result=result),
    )

    with pytest.raises(
        runtime_module.ToolExecutionError,
    ):
        runtime.call(
            "numerical_statistics",
            {"numbers": [10]},
        )


def test_registry_metadata_is_isolated(
    runtime_module,
    manifest,
):
    registry = runtime_module.ToolRegistry(manifest)

    tool = registry.get("numerical_statistics")
    tool["execution_enabled"] = False

    assert registry.get("numerical_statistics")["execution_enabled"] is True
