from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from backend.app.schemas.agent_spec import AgentSpecDefinition


class GenerationCapability(StrEnum):
    """Capabilities requested by a target Agent."""

    CORE = "core"
    TOOL_EXECUTION = "tool_execution"
    RETRIEVAL = "retrieval"
    RERANKING = "reranking"
    CONVERSATION_MEMORY = "conversation_memory"
    LONG_TERM_MEMORY = "long_term_memory"


@dataclass(frozen=True, slots=True)
class CapabilityProfile:
    """Normalized capability requirements for code generation."""

    capabilities: tuple[GenerationCapability, ...]
    tool_names: tuple[str, ...]

    def requires(
        self,
        capability: GenerationCapability,
    ) -> bool:
        return capability in self.capabilities


def analyze_capabilities(
    spec: dict[str, Any],
) -> CapabilityProfile:
    """Analyze a validated AgentSpec without executing tools."""

    validated_spec = AgentSpecDefinition.model_validate(spec)
    normalized_spec = validated_spec.model_dump(mode="json")

    tools = normalized_spec["tools"]
    retrieval = normalized_spec["retrieval"]
    memory = normalized_spec["memory"]

    capabilities = [GenerationCapability.CORE]

    tool_names = tuple(tool["name"] for tool in tools)

    if tools:
        capabilities.append(GenerationCapability.TOOL_EXECUTION)

    if retrieval["enabled"]:
        capabilities.append(GenerationCapability.RETRIEVAL)

    if retrieval["rerank"]:
        capabilities.append(GenerationCapability.RERANKING)

    if memory["conversation_memory"]:
        capabilities.append(GenerationCapability.CONVERSATION_MEMORY)

    if memory["long_term_memory"]:
        capabilities.append(GenerationCapability.LONG_TERM_MEMORY)

    return CapabilityProfile(
        capabilities=tuple(capabilities),
        tool_names=tool_names,
    )
