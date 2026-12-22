from __future__ import annotations

from backend.app.agents.generator.context import GenerationContext

TOOL_RUNTIME_TEMPLATE = '''
"""Trusted runtime infrastructure for generated Agent tools."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Protocol

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError


PROJECT_ROOT = Path(__file__).resolve().parent
MAX_MANIFEST_BYTES = 512 * 1024
MAX_ARGUMENT_BYTES = 64 * 1024
MAX_RESULT_BYTES = 64 * 1024
MAX_TOOLS = 20


class ToolRuntimeError(RuntimeError):
    """Base error for target Agent tool execution."""


class ToolNotFoundError(ToolRuntimeError):
    """Requested tool is not registered."""


class ToolDisabledError(ToolRuntimeError):
    """Requested tool is not enabled."""


class ToolApprovalRequiredError(ToolRuntimeError):
    """Requested tool requires trusted approval."""


class ToolArgumentError(ToolRuntimeError):
    """Tool arguments do not match the declared schema."""


class ToolLimitError(ToolRuntimeError):
    """Tool call budget has been exhausted."""


class ToolExecutionError(ToolRuntimeError):
    """Tool execution failed."""


class ToolExecutor(Protocol):
    """Execution boundary implemented by a trusted executor."""

    def execute(
        self,
        *,
        module: str,
        entry_point: str,
        arguments: dict[str, Any],
        timeout_seconds: int,
    ) -> dict[str, Any]:
        ...


class ToolRegistry:
    """Load tool metadata without importing generated code."""

    def __init__(
        self,
        manifest: list[dict[str, Any]],
    ) -> None:
        if not isinstance(manifest, list):
            raise ToolRuntimeError(
                "Tool manifest must be a list."
            )

        if len(manifest) > MAX_TOOLS:
            raise ToolRuntimeError(
                "Too many registered tools."
            )

        self._tools: dict[str, dict[str, Any]] = {}
        self._validators = {}

        for item in manifest:
            self._register(item)

    @classmethod
    def from_file(
        cls,
        path: Path | None = None,
    ) -> ToolRegistry:
        manifest_path = (
            path
            if path is not None
            else PROJECT_ROOT / "tools" / "manifest.json"
        )

        try:
            with manifest_path.open("rb") as file:
                content = file.read(MAX_MANIFEST_BYTES + 1)

            if len(content) > MAX_MANIFEST_BYTES:
                raise ToolRuntimeError(
                    "Tool manifest exceeds size limit."
                )

            manifest = json.loads(content.decode("utf-8"))

        except (OSError, ValueError) as exc:
            raise ToolRuntimeError(
                "Unable to load tool manifest."
            ) from exc

        return cls(manifest)

    def _register(
        self,
        item: dict[str, Any],
    ) -> None:
        if not isinstance(item, dict):
            raise ToolRuntimeError(
                "Invalid tool manifest entry."
            )

        name = item.get("name")

        if not isinstance(name, str) or not re.fullmatch(
            r"[a-z][a-z0-9_]{0,63}",
            name,
        ):
            raise ToolRuntimeError("Invalid tool name.")

        if name in self._tools:
            raise ToolRuntimeError(
                f"Duplicate tool: {name}"
            )

        if item.get("module") != f"tools.{name}":
            raise ToolRuntimeError(
                "Invalid tool module."
            )

        if item.get("entry_point") != "execute":
            raise ToolRuntimeError(
                "Invalid tool entry point."
            )

        if not isinstance(item.get("description"), str):
            raise ToolRuntimeError(
                "Invalid tool description."
            )

        for field in (
            "requires_approval",
            "execution_enabled",
        ):
            if type(item.get(field)) is not bool:
                raise ToolRuntimeError(
                    f"Invalid tool flag: {field}"
                )

        schema = item.get("input_schema")

        if (
            not isinstance(schema, dict)
            or schema.get("type") != "object"
        ):
            raise ToolRuntimeError(
                "Tool input schema must describe an object."
            )

        self._reject_schema_references(schema)

        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as exc:
            raise ToolRuntimeError(
                "Invalid tool input schema."
            ) from exc

        normalized = deepcopy(item)

        self._tools[name] = normalized
        self._validators[name] = Draft202012Validator(
            normalized["input_schema"]
        )

    @classmethod
    def _reject_schema_references(
        cls,
        value: Any,
    ) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if key in {
                    "$ref",
                    "$dynamicRef",
                    "$recursiveRef",
                }:
                    raise ToolRuntimeError(
                        "Schema references are not supported."
                    )

                cls._reject_schema_references(child)

        elif isinstance(value, list):
            for child in value:
                cls._reject_schema_references(child)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    def get(
        self,
        name: str,
    ) -> dict[str, Any]:
        if name not in self._tools:
            raise ToolNotFoundError(
                f"Unknown tool: {name}"
            )

        return deepcopy(self._tools[name])

    def validate_arguments(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> None:
        self.get(name)

        if not isinstance(arguments, dict):
            raise ToolArgumentError(
                "Tool arguments must be an object."
            )

        try:
            serialized = json.dumps(
                arguments,
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ToolArgumentError(
                "Arguments must be JSON serializable."
            ) from exc

        if len(serialized) > MAX_ARGUMENT_BYTES:
            raise ToolArgumentError(
                "Tool arguments exceed size limit."
            )

        try:
            self._validators[name].validate(arguments)
        except ValidationError as exc:
            raise ToolArgumentError(
                f"Invalid arguments for tool: {name}"
            ) from exc

    def model_tools(self) -> list[dict[str, Any]]:
        """Expose only tools permitted for automatic selection."""

        result = []

        for tool in self._tools.values():
            if not tool["execution_enabled"]:
                continue

            if tool["requires_approval"]:
                continue

            result.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool["description"],
                        "parameters": deepcopy(
                            tool["input_schema"]
                        ),
                    },
                }
            )

        return result


class ToolRuntime:
    """Validate and dispatch calls through a trusted executor.

    Generated business modules are never imported here.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        executor: ToolExecutor | None = None,
        max_tool_calls: int = 5,
        timeout_seconds: int = 30,
    ) -> None:
        if (
            type(max_tool_calls) is not int
            or max_tool_calls < 0
        ):
            raise ValueError("Invalid tool call limit.")

        if (
            type(timeout_seconds) is not int
            or timeout_seconds <= 0
        ):
            raise ValueError("Invalid execution timeout.")

        self._registry = registry
        self._executor = executor
        self._max_tool_calls = max_tool_calls
        self._timeout_seconds = timeout_seconds
        self._call_count = 0

    @property
    def call_count(self) -> int:
        return self._call_count

    @property
    def remaining_calls(self) -> int:
        return max(
            0,
            self._max_tool_calls - self._call_count,
        )

    def model_tools(self) -> list[dict[str, Any]]:
        if self._executor is None:
            return []

        if self.remaining_calls == 0:
            return []

        return self._registry.model_tools()

    def call(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        if self.remaining_calls == 0:
            raise ToolLimitError(
                "Maximum tool calls exceeded."
            )

        # Failed attempts also consume the call budget.
        self._call_count += 1

        tool = self._registry.get(name)

        if not tool["execution_enabled"]:
            raise ToolDisabledError(
                f"Tool is disabled: {name}"
            )

        if tool["requires_approval"]:
            raise ToolApprovalRequiredError(
                f"Trusted approval required: {name}"
            )

        self._registry.validate_arguments(
            name,
            arguments,
        )

        if self._executor is None:
            raise ToolDisabledError(
                "No trusted tool executor configured."
            )

        try:
            result = self._executor.execute(
                module=tool["module"],
                entry_point=tool["entry_point"],
                arguments=deepcopy(arguments),
                timeout_seconds=self._timeout_seconds,
            )

            if not isinstance(result, dict):
                raise TypeError(
                    "Tool result must be a dictionary."
                )

            serialized = json.dumps(
                result,
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")

            if len(serialized) > MAX_RESULT_BYTES:
                raise ValueError(
                    "Tool result exceeds size limit."
                )

            return json.loads(serialized)

        except Exception as exc:
            raise ToolExecutionError(
                f"Tool execution failed: {name}"
            ) from exc
'''.lstrip()


class ToolRuntimeGenerator:
    """Generate deterministic target Agent tool infrastructure."""

    REQUIRED_DEPENDENCIES = ("jsonschema>=4.23,<5.0",)

    def generate(
        self,
        context: GenerationContext,
    ) -> dict[str, str]:
        if not context.tools:
            return {}

        return {
            "tool_runtime.py": TOOL_RUNTIME_TEMPLATE,
        }

    @property
    def required_dependencies(self) -> tuple[str, ...]:
        return self.REQUIRED_DEPENDENCIES
