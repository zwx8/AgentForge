from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from backend.app.agents.generator.project_dependency_graph import (
    ProjectDependencyGraph,
)
from backend.app.schemas.agent_spec import AgentSpecDefinition
from backend.app.schemas.project_plan import (
    ProjectFilePlan,
    ProjectPlan,
    validate_project_path,
)

MAX_REQUEST_LENGTH = 20_000
MAX_CONTEXT_BYTES = 512 * 1024
MAX_FILE_BYTES = 512 * 1024
MAX_PROJECT_BYTES = 5 * 1024 * 1024
MAX_DEPENDENCY_CONTEXT_BYTES = 256 * 1024


class CodeGenerationContextError(ValueError):
    """Raised when a code generation context is invalid."""


@dataclass(frozen=True, slots=True)
class CodeGenerationContext:
    """Context for generating one planned project file.

    Generated source code is treated as data.
    No generated code is executed or imported here.
    """

    request: str
    development_plan: dict[str, Any]
    agent_spec: dict[str, Any]
    project_plan: ProjectPlan
    target_file: ProjectFilePlan
    dependency_files: dict[str, str]

    @property
    def target_path(self) -> str:
        return self.target_file.path

    @property
    def project_name(self) -> str:
        return self.project_plan.project_name

    @property
    def dependency_count(self) -> int:
        return len(self.dependency_files)

    def to_payload(self) -> dict[str, Any]:
        """Return an independent JSON-compatible snapshot."""

        return {
            "user_request": self.request,
            "development_plan": deepcopy(self.development_plan),
            "agent_specification": deepcopy(self.agent_spec),
            "project_plan": self.project_plan.model_dump(mode="json"),
            "target_file": self.target_file.model_dump(mode="json"),
            "dependency_files": deepcopy(self.dependency_files),
        }


class CodeGenerationContextBuilder:
    """Build file-specific contexts for autonomous coding."""

    def __init__(
        self,
        *,
        request: str,
        development_plan: dict[str, Any],
        agent_spec: dict[str, Any],
        project_plan: ProjectPlan,
    ) -> None:
        self._request = self._validate_request(request)

        if not isinstance(development_plan, dict):
            raise TypeError("Development plan must be a dictionary.")

        if not isinstance(agent_spec, dict):
            raise TypeError("Agent specification must be a dictionary.")

        if not isinstance(project_plan, ProjectPlan):
            raise TypeError("Expected a ProjectPlan instance.")

        self._development_plan = self._json_snapshot(development_plan)

        self._agent_spec = AgentSpecDefinition.model_validate(agent_spec).model_dump(mode="json")

        self._project_plan = ProjectPlan.model_validate(project_plan.model_dump(mode="json"))

        self._graph = ProjectDependencyGraph(self._project_plan)

        self._validate_base_context()

    @property
    def generation_order(self) -> tuple[str, ...]:
        return self._graph.generation_order

    @property
    def project_plan(self) -> ProjectPlan:
        return self._project_plan.model_copy(deep=True)

    def build(
        self,
        target_path: str,
        generated_files: dict[str, str],
    ) -> CodeGenerationContext:
        """Build the context for one target file."""

        try:
            validate_project_path(target_path)
        except (TypeError, ValueError) as exc:
            raise CodeGenerationContextError("Invalid target file path.") from exc

        if target_path not in self._graph.file_paths:
            raise CodeGenerationContextError(f"Unknown target file: {target_path}")

        self._validate_generated_files(generated_files)

        if target_path in generated_files:
            raise CodeGenerationContextError(f"Target file already exists: {target_path}")

        target_file = self._graph.get_file(target_path)

        dependency_paths = self._graph.direct_dependencies(target_path)

        missing = [path for path in dependency_paths if path not in generated_files]

        if missing:
            raise CodeGenerationContextError(
                "Missing generated dependencies: " + ", ".join(missing)
            )

        dependency_files = {path: generated_files[path] for path in dependency_paths}

        dependency_bytes = sum(
            len(content.encode("utf-8")) for content in dependency_files.values()
        )

        if dependency_bytes > MAX_DEPENDENCY_CONTEXT_BYTES:
            raise CodeGenerationContextError(
                "Dependency source context exceeds the configured size limit."
            )

        context = CodeGenerationContext(
            request=self._request,
            development_plan=deepcopy(self._development_plan),
            agent_spec=deepcopy(self._agent_spec),
            project_plan=self._project_plan.model_copy(deep=True),
            target_file=target_file.model_copy(deep=True),
            dependency_files=dependency_files,
        )

        self._validate_context_size(context.to_payload())

        return context

    def _validate_base_context(self) -> None:
        payload = {
            "request": self._request,
            "development_plan": self._development_plan,
            "agent_spec": self._agent_spec,
            "project_plan": self._project_plan.model_dump(mode="json"),
        }

        self._validate_context_size(payload)

    def _validate_generated_files(
        self,
        generated_files: dict[str, str],
    ) -> None:
        if not isinstance(generated_files, dict):
            raise TypeError("Generated files must be a dictionary.")

        known_paths = set(self._graph.file_paths)

        total_bytes = 0

        for path, content in generated_files.items():
            if not isinstance(path, str):
                raise CodeGenerationContextError("Generated file paths must be strings.")

            if path not in known_paths:
                raise CodeGenerationContextError(f"Unplanned generated file: {path}")

            if not isinstance(content, str):
                raise CodeGenerationContextError(f"Invalid file content: {path}")

            if not content.strip():
                raise CodeGenerationContextError(f"Empty generated file: {path}")

            try:
                size = len(content.encode("utf-8"))
            except UnicodeError as exc:
                raise CodeGenerationContextError(f"Invalid UTF-8 content: {path}") from exc

            if size > MAX_FILE_BYTES:
                raise CodeGenerationContextError(f"Generated file exceeds size limit: {path}")

            total_bytes += size

        if total_bytes > MAX_PROJECT_BYTES:
            raise CodeGenerationContextError("Generated project exceeds size limit.")

    @staticmethod
    def _validate_request(request: str) -> str:
        if not isinstance(request, str):
            raise TypeError("User request must be a string.")

        request = request.strip()

        if not request:
            raise CodeGenerationContextError("User request cannot be empty.")

        if len(request) > MAX_REQUEST_LENGTH:
            raise CodeGenerationContextError("User request exceeds length limit.")

        return request

    @staticmethod
    def _json_snapshot(
        value: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            serialized = json.dumps(
                value,
                ensure_ascii=False,
                allow_nan=False,
            )

            return json.loads(serialized)

        except (TypeError, ValueError) as exc:
            raise CodeGenerationContextError("Context must be JSON serializable.") from exc

    @staticmethod
    def _validate_context_size(
        payload: dict[str, Any],
    ) -> None:
        try:
            serialized = json.dumps(
                payload,
                ensure_ascii=False,
                allow_nan=False,
            )

            size = len(serialized.encode("utf-8"))

        except (TypeError, ValueError) as exc:
            raise CodeGenerationContextError("Invalid code generation context.") from exc

        if size > MAX_CONTEXT_BYTES:
            raise CodeGenerationContextError(
                "Code generation context exceeds the configured size limit."
            )
