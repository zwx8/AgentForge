from copy import deepcopy
from threading import RLock

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from backend.app.tools.base import BaseTool, ToolDefinition
from backend.app.tools.exceptions import (
    ToolNotFoundError,
    ToolRegistrationError,
)


class ToolRegistry:
    """Thread-safe registry for trusted runtime tools."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}
        self._definitions: dict[str, ToolDefinition] = {}
        self._lock = RLock()

    def register(self, tool: BaseTool) -> None:
        """Register a trusted tool after validating its schema."""

        if not isinstance(tool, BaseTool):
            raise ToolRegistrationError("Only BaseTool instances can be registered.")

        try:
            definition = tool.definition

            if not isinstance(definition, ToolDefinition):
                raise ToolRegistrationError("Tool definition must be a ToolDefinition instance.")

            # Validate the JSON Schema itself, not tool arguments.
            schema = deepcopy(definition.input_schema)
            Draft202012Validator.check_schema(schema)

            # Deep copy prevents external mutation of registry metadata.
            snapshot = definition.model_copy(deep=True)

        except SchemaError as exc:
            raise ToolRegistrationError(f"Invalid JSON Schema: {exc.message}") from exc
        except ToolRegistrationError:
            raise
        except Exception as exc:
            raise ToolRegistrationError("Unable to register tool.") from exc

        with self._lock:
            if definition.name in self._tools:
                raise ToolRegistrationError(f"Tool already registered: {definition.name}")

            self._tools[definition.name] = tool
            self._definitions[definition.name] = snapshot

    def get(self, name: str) -> BaseTool:
        """Return a registered tool instance."""

        with self._lock:
            tool = self._tools.get(name)

        if tool is None:
            raise ToolNotFoundError(f"Tool not found: {name}")

        return tool

    def get_definition(self, name: str) -> ToolDefinition:
        """Return a defensive copy of one tool definition."""

        with self._lock:
            definition = self._definitions.get(name)

            if definition is None:
                raise ToolNotFoundError(f"Tool not found: {name}")

            return definition.model_copy(deep=True)

    def get_definitions(self) -> list[ToolDefinition]:
        """Return defensive copies of all registered definitions."""

        with self._lock:
            return [
                definition.model_copy(deep=True)
                for _, definition in sorted(self._definitions.items())
            ]

    def list_tools(self) -> list[str]:
        """Return registered tool names in deterministic order."""

        with self._lock:
            return sorted(self._tools.keys())

    def contains(self, name: str) -> bool:
        """Check whether a tool is registered."""

        with self._lock:
            return name in self._tools

    def __len__(self) -> int:
        with self._lock:
            return len(self._tools)
