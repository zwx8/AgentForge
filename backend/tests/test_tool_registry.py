from typing import Any

import pytest

from backend.app.tools import (
    BaseTool,
    ToolDefinition,
    ToolNotFoundError,
    ToolRegistrationError,
    ToolRegistry,
)


class DemoTool(BaseTool):
    """Test-only tool."""

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="demo_tool",
            description="A demonstration tool.",
            input_schema={
                "type": "object",
                "properties": {
                    "message": {"type": "string"},
                },
                "required": ["message"],
                "additionalProperties": False,
            },
        )

    def execute(self, arguments: dict[str, Any]) -> dict[str, str]:
        return {"message": arguments["message"]}


class InvalidSchemaTool(BaseTool):
    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="invalid_schema_tool",
            description="Invalid schema.",
            input_schema={
                "type": "unknown_schema_type",
            },
        )

    def execute(self, arguments: dict[str, Any]) -> None:
        return None


class WrongDefinitionTool(BaseTool):
    @property
    def definition(self) -> Any:
        return {"name": "wrong_definition"}

    def execute(self, arguments: dict[str, Any]) -> None:
        return None


def test_register_and_get_tool():
    registry = ToolRegistry()
    tool = DemoTool()

    registry.register(tool)

    assert registry.get("demo_tool") is tool
    assert registry.contains("demo_tool")
    assert len(registry) == 1


def test_register_rejects_duplicate_names():
    registry = ToolRegistry()

    registry.register(DemoTool())

    with pytest.raises(ToolRegistrationError):
        registry.register(DemoTool())

    assert len(registry) == 1


def test_register_rejects_non_base_tool():
    registry = ToolRegistry()

    with pytest.raises(ToolRegistrationError):
        registry.register(object())  # type: ignore[arg-type]


def test_register_rejects_invalid_json_schema():
    registry = ToolRegistry()

    with pytest.raises(ToolRegistrationError):
        registry.register(InvalidSchemaTool())

    assert len(registry) == 0


def test_register_rejects_wrong_definition_type():
    registry = ToolRegistry()

    with pytest.raises(ToolRegistrationError):
        registry.register(WrongDefinitionTool())


def test_get_unknown_tool_raises_error():
    registry = ToolRegistry()

    with pytest.raises(ToolNotFoundError):
        registry.get("missing_tool")


def test_get_definition_returns_correct_metadata():
    registry = ToolRegistry()
    registry.register(DemoTool())

    definition = registry.get_definition("demo_tool")

    assert definition.name == "demo_tool"
    assert definition.requires_approval is True
    assert definition.input_schema["type"] == "object"


def test_get_definition_returns_defensive_copy():
    registry = ToolRegistry()
    registry.register(DemoTool())

    definition = registry.get_definition("demo_tool")
    definition.input_schema["properties"]["injected"] = {"type": "string"}

    original = registry.get_definition("demo_tool")

    assert "injected" not in original.input_schema["properties"]


def test_get_definitions_returns_all_tools():
    registry = ToolRegistry()

    registry.register(DemoTool())

    definitions = registry.get_definitions()

    assert len(definitions) == 1
    assert definitions[0].name == "demo_tool"


def test_list_tools_is_sorted():
    registry = ToolRegistry()

    class AnotherTool(BaseTool):
        @property
        def definition(self) -> ToolDefinition:
            return ToolDefinition(
                name="another_tool",
                description="Another tool.",
                input_schema={"type": "object"},
            )

        def execute(self, arguments: dict[str, Any]) -> None:
            return None

    registry.register(DemoTool())
    registry.register(AnotherTool())

    assert registry.list_tools() == [
        "another_tool",
        "demo_tool",
    ]


def test_contains_unknown_tool():
    registry = ToolRegistry()

    assert registry.contains("missing_tool") is False


def test_registry_is_empty_initially():
    registry = ToolRegistry()

    assert len(registry) == 0
    assert registry.list_tools() == []


def test_registered_tool_can_execute():
    registry = ToolRegistry()
    registry.register(DemoTool())

    tool = registry.get("demo_tool")

    result = tool.execute({"message": "Hello AgentForge"})

    assert result == {"message": "Hello AgentForge"}
