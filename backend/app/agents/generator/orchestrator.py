from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Protocol

from backend.app.agents.generator.capabilities import (
    GenerationCapability,
)
from backend.app.agents.generator.context import (
    GenerationContext,
)
from backend.app.agents.generator.service import (
    _validate_generated_files,
    generate_project_files,
)
from backend.app.agents.generator.tool_project_assembler import (
    ToolProjectAssembler,
)


class GenerationError(RuntimeError):
    """Raised when target Agent generation fails."""


class CapabilityGenerator(Protocol):
    """Contract implemented by capability-specific generators."""

    def generate(
        self,
        context: GenerationContext,
    ) -> dict[str, str]:
        """Generate files for a requested capability."""
        ...


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """Result of a Generator v2 execution."""

    files: dict[str, str]
    requested_capabilities: tuple[GenerationCapability, ...]
    implemented_capabilities: tuple[GenerationCapability, ...]
    pending_capabilities: tuple[GenerationCapability, ...]

    @property
    def is_complete(self) -> bool:
        return not self.pending_capabilities

    @property
    def file_count(self) -> int:
        return len(self.files)


class GeneratorOrchestrator:
    """Coordinate baseline and capability-specific code generation."""

    BASELINE_CAPABILITIES = frozenset(
        {
            GenerationCapability.CORE,
            GenerationCapability.CONVERSATION_MEMORY,
        }
    )

    def __init__(
        self,
        *,
        tool_assembler: ToolProjectAssembler | None = None,
    ) -> None:
        self._generators: dict[
            GenerationCapability,
            CapabilityGenerator,
        ] = {}

        self._tool_assembler = tool_assembler

    def register(
        self,
        capability: GenerationCapability,
        generator: CapabilityGenerator,
    ) -> None:
        if not isinstance(capability, GenerationCapability):
            raise TypeError("Invalid generation capability.")

        if capability in self.BASELINE_CAPABILITIES:
            raise ValueError(f"Baseline capability cannot be registered: {capability.value}")

        if capability in self._generators:
            raise ValueError(f"Generator already registered: {capability.value}")

        if not callable(getattr(generator, "generate", None)):
            raise TypeError("Capability generator must provide generate().")

        self._generators[capability] = generator

    @property
    def registered_capabilities(
        self,
    ) -> tuple[GenerationCapability, ...]:
        return tuple(self._generators)

    def generate(
        self,
        spec: dict[str, Any],
        plan: dict[str, Any] | None = None,
        *,
        request: str = "",
        strict: bool = True,
    ) -> GenerationResult:
        context = GenerationContext.create(
            spec=spec,
            plan=plan,
            request=request,
        )

        requested = context.capability_profile.capabilities

        missing = tuple(
            capability
            for capability in requested
            if capability not in self.BASELINE_CAPABILITIES and capability not in self._generators
        )

        if strict and missing:
            names = ", ".join(capability.value for capability in missing)
            raise GenerationError(f"Required capabilities are not implemented: {names}")

        try:
            files = generate_project_files(
                deepcopy(context.spec),
                deepcopy(context.plan),
            )
        except Exception as exc:
            raise GenerationError("Baseline project generation failed.") from exc

        implemented: list[GenerationCapability] = []
        pending: list[GenerationCapability] = []

        for capability in requested:
            if capability in self.BASELINE_CAPABILITIES:
                implemented.append(capability)
                continue

            generator = self._generators.get(capability)

            if generator is None:
                pending.append(capability)
                continue

            try:
                generated_files = generator.generate(deepcopy(context))

                if not isinstance(generated_files, dict):
                    raise TypeError("Generator must return a file dictionary.")

                self._merge_files(
                    files,
                    generated_files,
                )
            except Exception as exc:
                raise GenerationError(f"Capability generation failed: {capability.value}") from exc

            implemented.append(capability)

        if self._tool_assembler is not None and GenerationCapability.TOOL_EXECUTION in implemented:
            try:
                files = self._tool_assembler.assemble(
                    context,
                    files,
                )
            except Exception as exc:
                raise GenerationError("Tool project assembly failed.") from exc

        try:
            validated_files = _validate_generated_files(files)

            total_size = sum(len(content.encode("utf-8")) for content in validated_files.values())

            if total_size > 5 * 1024 * 1024:
                raise ValueError("Generated project exceeds total size limit.")
        except ValueError as exc:
            raise GenerationError("Generated project validation failed.") from exc

        return GenerationResult(
            files=validated_files,
            requested_capabilities=requested,
            implemented_capabilities=tuple(implemented),
            pending_capabilities=tuple(pending),
        )

    @staticmethod
    def _merge_files(
        target: dict[str, str],
        incoming: dict[str, str],
    ) -> None:
        if not incoming:
            raise ValueError("Capability generator returned no files.")

        for path in incoming:
            if not isinstance(path, str):
                raise ValueError("Generated file paths must be strings.")

            if any(part in {"", ".", ".."} for part in path.split("/")):
                raise ValueError(f"Non-canonical generated path: {path}")

        validated = _validate_generated_files(incoming)

        existing_paths = {path.casefold() for path in target}

        for path in validated:
            normalized = path.casefold()

            if normalized in existing_paths:
                raise ValueError(f"Generated file conflict: {path}")

            existing_paths.add(normalized)

        target.update(validated)
