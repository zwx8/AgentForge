import pytest
from pydantic import ValidationError

from backend.app.tools import (
    BaseTool,
    ToolDefinition,
    ToolExecutionError,
    ToolLimitExceededError,
    ToolNotFoundError,
    ToolPermissionError,
    ToolRegistrationError,
    ToolResult,
    ToolTimeoutError,
    ToolValidationError,
)


def test_tool_definition_has_secure_defaults():
    definition = ToolDefinition(
        name="demo_tool",
        description="A demonstration tool.",
        input_schema={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    )

    assert definition.requires_approval is True
    assert definition.timeout_seconds == 30


def test_tool_definition_rejects_invalid_name():
    with pytest.raises(ValidationError):
        ToolDefinition(
            name="Invalid Tool",
            description="Invalid tool.",
            input_schema={"type": "object"},
        )


def test_tool_definition_rejects_extra_fields():
    with pytest.raises(ValidationError):
        ToolDefinition(
            name="demo_tool",
            description="Demo.",
            input_schema={"type": "object"},
            api_key="secret",
        )


def test_tool_definition_is_immutable():
    definition = ToolDefinition(
        name="demo_tool",
        description="Demo.",
        input_schema={"type": "object"},
    )

    with pytest.raises(ValidationError):
        definition.requires_approval = False


def test_tool_definition_rejects_invalid_timeout():
    with pytest.raises(ValidationError):
        ToolDefinition(
            name="demo_tool",
            description="Demo.",
            input_schema={"type": "object"},
            timeout_seconds=0,
        )


def test_tool_result_success():
    result = ToolResult(
        tool_name="demo_tool",
        output={"message": "success"},
    )

    assert result.succeeded is True
    assert result.status == "success"
    assert result.output["message"] == "success"


def test_tool_result_failure():
    result = ToolResult(
        tool_name="demo_tool",
        status="failure",
        error="Execution failed.",
    )

    assert result.succeeded is False
    assert result.error == "Execution failed."


def test_tool_result_rejects_negative_latency():
    with pytest.raises(ValidationError):
        ToolResult(
            tool_name="demo_tool",
            execution_time_ms=-1,
        )


@pytest.mark.parametrize(
    "exception_class",
    [
        ToolExecutionError,
        ToolLimitExceededError,
        ToolNotFoundError,
        ToolPermissionError,
        ToolRegistrationError,
        ToolTimeoutError,
        ToolValidationError,
    ],
)
def test_tool_exceptions_inherit_from_tool_error(exception_class):
    from backend.app.tools import ToolError

    assert issubclass(exception_class, ToolError)


def test_base_tool_is_abstract():
    with pytest.raises(TypeError):
        BaseTool()
