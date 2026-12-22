from copy import deepcopy
import re
from typing import Any

from backend.app.agents.planner.schemas import ToolRequirement
from backend.app.schemas.agent_spec import ToolSpec

# Reviewed design presets, not a whitelist and not executable implementations.
# A target Agent may use any new tool requirement; tools absent from this
# mapping receive a schema derived from the Planner's structured requirements.
TOOL_CATALOG: dict[str, dict[str, Any]] = {
    "pdf_parser": {
        "description": "Parse an approved PDF document and extract its text content.",
        "input_schema": {
            "type": "object",
            "properties": {
                "document_id": {
                    "type": "string",
                    "description": "Authorized document identifier.",
                },
                "max_pages": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 500,
                },
            },
            "required": ["document_id"],
            "additionalProperties": False,
        },
    },
    "word_parser": {
        "description": "Parse an approved Word document and extract its text content.",
        "input_schema": {
            "type": "object",
            "properties": {
                "document_id": {
                    "type": "string",
                    "description": "Authorized document identifier.",
                },
            },
            "required": ["document_id"],
            "additionalProperties": False,
        },
    },
    "order_query": {
        "description": (
            "Read-only enterprise order lookup. "
            "Requires server-side identity and authorization checks."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 100,
                },
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
}


# Explicit aliases for Planner terminology. No fuzzy matching.
TOOL_ALIASES: dict[str, str] = {
    "pdf_extraction": "pdf_parser",
    "word_extraction": "word_parser",
}


def normalize_tool_name(name: str) -> str:
    """Resolve an explicitly approved design-preset alias."""
    return TOOL_ALIASES.get(name, name)


def _normalize_input_name(value: str) -> str:
    """Convert a Planner field label to a portable JSON property name."""
    normalized = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip()).strip("_").lower()
    if not normalized:
        raise ValueError("Tool input requirement must contain an identifier.")
    if normalized[0].isdigit():
        normalized = f"field_{normalized}"
    return normalized[:64]


def _build_requirement_input_schema(requirement: ToolRequirement) -> dict[str, Any]:
    typed_fields = {item.name: item for item in requirement.input_fields}
    properties: dict[str, Any] = {}
    required: list[str] = []

    for raw_name in requirement.input_requirements:
        field = typed_fields.get(raw_name)
        name = field.name if field is not None else _normalize_input_name(raw_name)
        if name in properties:
            raise ValueError(
                f"Tool input requirements normalize to duplicate field '{name}'."
            )

        property_schema: dict[str, Any] = {
            "type": field.type if field is not None else "string",
            "description": (
                field.description
                if field is not None and field.description
                else f"Input field for {requirement.purpose}: {raw_name}"
            ),
        }
        properties[name] = property_schema
        if field is None or field.required:
            required.append(name)

    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def build_tool_specs(
    requirements: list[ToolRequirement] | list[str],
) -> list[ToolSpec]:
    """Build target-Agent tool specs from Planner requirements.

    Catalog entries are reusable, reviewed interface presets. Catalog absence
    does not make a requested tool unsupported: a new target-Agent tool is
    represented as ``planned`` and receives an interface schema from the
    Planner requirement. No tool is marked available at design time.
    """
    result: list[ToolSpec] = []
    seen: set[str] = set()

    for requirement in requirements:
        if isinstance(requirement, str):
            requested_name = requirement
            requested_description = ""
            requested_purpose = ""
            output_requirements: list[str] = []
            side_effects = False
            dynamic_schema = None
        else:
            requested_name = requirement.name
            requested_description = requirement.description
            requested_purpose = requirement.purpose
            output_requirements = list(requirement.output_requirements)
            side_effects = requirement.side_effects
            dynamic_schema = _build_requirement_input_schema(requirement)

        name = normalize_tool_name(requested_name)
        if name in seen:
            continue
        seen.add(name)

        preset = TOOL_CATALOG.get(name)
        if preset is None and dynamic_schema is None:
            raise ValueError(
                f"Unknown tool '{name}' requires a structured ToolRequirement; "
                "a legacy name alone does not describe an interface."
            )

        input_schema = (
            deepcopy(preset["input_schema"])
            if preset is not None
            else dynamic_schema
        )
        description = (
            requested_description[:1000]
            if requested_description
            else (
                preset["description"]
                if preset is not None
                else f"Target-Agent tool requested by Planner: {name}."
            )
        )

        result.append(
            ToolSpec(
                name=name,
                description=description,
                purpose=requested_purpose,
                output_requirements=output_requirements,
                side_effects=side_effects,
                input_schema=input_schema,
                status="planned",
                # Default: side-effecting tools need approval. Project planning
                # may later narrow creates when the user only gated mutate/delete.
                requires_approval=side_effects,
            )
        )

    return result
