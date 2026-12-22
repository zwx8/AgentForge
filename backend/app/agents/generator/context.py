from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from backend.app.agents.generator.capabilities import (
    CapabilityProfile,
    analyze_capabilities,
)
from backend.app.schemas.agent_spec import AgentSpecDefinition


@dataclass(frozen=True, slots=True)
class GenerationContext:
    """Shared input for target Agent code generators."""

    request: str
    spec: dict[str, Any]
    plan: dict[str, Any]
    capability_profile: CapabilityProfile

    @classmethod
    def create(
        cls,
        spec: dict[str, Any],
        plan: dict[str, Any] | None = None,
        *,
        request: str = "",
    ) -> GenerationContext:
        validated_spec = AgentSpecDefinition.model_validate(spec)
        normalized_spec = validated_spec.model_dump(mode="json")

        if not isinstance(request, str):
            raise TypeError("Generation request must be a string.")

        if plan is not None and not isinstance(plan, dict):
            raise TypeError("Generation plan must be a dictionary.")

        return cls(
            request=request.strip(),
            spec=normalized_spec,
            plan=deepcopy(plan) if plan is not None else {},
            capability_profile=analyze_capabilities(normalized_spec),
        )

    @property
    def agent_name(self) -> str:
        return self.spec["name"]

    @property
    def goal(self) -> str:
        return self.spec["goal"]

    @property
    def tools(self) -> list[dict[str, Any]]:
        return deepcopy(self.spec["tools"])

    @property
    def retrieval(self) -> dict[str, Any]:
        return deepcopy(self.spec["retrieval"])

    @property
    def memory(self) -> dict[str, Any]:
        return deepcopy(self.spec["memory"])

    @property
    def model(self) -> dict[str, Any]:
        return deepcopy(self.spec["model"])

    @property
    def runtime(self) -> dict[str, Any]:
        return deepcopy(self.spec["runtime"])
