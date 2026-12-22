from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from backend.app.agents.generator.project_dependency_graph import (
    ProjectDependencyError,
    ProjectDependencyGraph,
)
from backend.app.agents.generator.project_plan_normalizer import (
    ProjectPlanNormalizer,
)
from backend.app.agents.generator.project_plan_quality import (
    ProjectPlanQualityError,
    ProjectPlanQualityValidator,
)
from backend.app.agents.generator.project_plan_repair_prompt import (
    build_project_plan_repair_messages,
)
from backend.app.agents.generator.project_plan_semantic_reviewer import (
    ProjectPlanSemanticReviewError,
)
from backend.app.agents.generator.project_plan_validation import (
    ProjectPlanValidationService,
)
from backend.app.llm.base import LLMClient
from backend.app.schemas.project_plan import ProjectPlan

MAX_REQUEST_LENGTH = 20_000
MAX_REPAIR_CONTEXT_BYTES = 512 * 1024
MAX_RESPONSE_BYTES = 512 * 1024
MAX_PREVIOUS_PLAN_BYTES = 32 * 1024
MAX_FEEDBACK_LENGTH = 4000


class ProjectPlanRepairError(RuntimeError):
    """Raised when autonomous project plan repair fails."""


@dataclass(frozen=True, slots=True)
class ProjectPlanRepairResult:
    project_plan: ProjectPlan
    attempts: int
    elapsed_seconds: float
    added_files: tuple[str, ...]
    removed_files: tuple[str, ...]
    modified_files: tuple[str, ...]
    added_dependencies: tuple[str, ...]
    removed_dependencies: tuple[str, ...]
    modified_dependencies: tuple[str, ...]

    @property
    def retry_count(self) -> int:
        return max(0, self.attempts - 1)


class ProjectPlanRepairService:
    """Repair project plans using structured generation failure evidence."""

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        max_attempts: int = 3,
        max_output_tokens: int = 8192,
        enable_consistency_validation: bool = False,
        enable_semantic_review: bool = False,
        max_review_attempts: int = 2,
        max_review_output_tokens: int = 4096,
    ) -> None:
        if not callable(getattr(llm_client, "chat_json", None)):
            raise TypeError("llm_client must provide chat_json().")

        if type(max_attempts) is not int or not 1 <= max_attempts <= 3:
            raise ValueError("max_attempts must be between 1 and 3.")

        if type(max_output_tokens) is not int or not 512 <= max_output_tokens <= 16384:
            raise ValueError("max_output_tokens must be between 512 and 16384.")

        if type(enable_consistency_validation) is not bool:
            raise TypeError("enable_consistency_validation must be a boolean.")

        if type(enable_semantic_review) is not bool:
            raise TypeError("enable_semantic_review must be a boolean.")

        self._llm_client = llm_client
        self._max_attempts = max_attempts
        self._max_output_tokens = max_output_tokens

        validation_service = ProjectPlanValidationService(
            llm_client,
            enable_semantic_review=enable_semantic_review,
            max_review_attempts=max_review_attempts,
            max_review_output_tokens=max_review_output_tokens,
        )

        self._validation_service = (
            validation_service
            if (enable_consistency_validation or enable_semantic_review)
            else None
        )

    @property
    def unified_validation_enabled(self) -> bool:
        return self._validation_service is not None

    @property
    def semantic_review_enabled(self) -> bool:
        return (
            self._validation_service is not None
            and self._validation_service.semantic_review_enabled
        )

    def repair(
        self,
        *,
        request: str,
        project_plan: ProjectPlan,
        failure_evidence: dict[str, Any],
        development_plan: dict[str, Any] | None = None,
        agent_spec: dict[str, Any] | None = None,
    ) -> ProjectPlanRepairResult:
        started = time.perf_counter()

        if not isinstance(request, str) or not request.strip():
            raise ValueError("Original user request is required.")

        request = request.strip()

        if len(request) > MAX_REQUEST_LENGTH:
            raise ValueError("Original user request exceeds size limit.")

        if not isinstance(project_plan, ProjectPlan):
            raise TypeError("project_plan must be a ProjectPlan.")

        if not isinstance(failure_evidence, dict) or not failure_evidence:
            raise ValueError("Structured failure evidence is required.")

        original_plan = ProjectPlan.model_validate(project_plan.model_dump(mode="json"))

        ProjectDependencyGraph(original_plan)

        if self.semantic_review_enabled:
            if not isinstance(development_plan, dict):
                raise ValueError("Semantic review requires development_plan.")
            if not isinstance(agent_spec, dict):
                raise ValueError("Semantic review requires agent_spec.")

        for name, value in (("development_plan", development_plan), ("agent_spec", agent_spec)):
            if value is not None and not isinstance(value, dict):
                raise ValueError(f"{name} must be a dictionary.")

        development_snapshot = (
            self._snapshot_json(development_plan) if development_plan is not None else None
        )

        spec_snapshot = self._snapshot_json(agent_spec) if agent_spec is not None else None

        evidence_snapshot = self._snapshot_json(failure_evidence)

        if self.unified_validation_enabled:
            evidence_snapshot["original_development_context"] = {
                "development_plan": (
                    development_snapshot if development_snapshot is not None else {}
                ),
                "agent_specification": (spec_snapshot if spec_snapshot is not None else {}),
            }

        if len(self._encode_json(evidence_snapshot)) > MAX_REPAIR_CONTEXT_BYTES:
            raise ProjectPlanRepairError("Generation failure evidence exceeds context size limit.")

        feedback: str | None = None
        previous_plan: dict[str, Any] | None = None
        last_error: Exception | None = None

        for attempt in range(1, self._max_attempts + 1):
            messages = build_project_plan_repair_messages(
                request=request,
                project_plan=original_plan,
                failure_evidence=evidence_snapshot,
                validation_feedback=feedback,
                previous_project_plan=previous_plan,
            )

            if len(self._encode_json(messages)) > MAX_REPAIR_CONTEXT_BYTES:
                raise ProjectPlanRepairError("Project plan repair context exceeds size limit.")

            try:
                response = self._llm_client.chat_json(
                    messages,
                    temperature=0.1,
                    max_tokens=self._max_output_tokens,
                )

            except Exception as exc:
                raise ProjectPlanRepairError(
                    "Model request failed during project plan repair."
                ) from exc

            try:
                normalized = self._normalize_response(response)

                if len(self._encode_json(normalized)) <= MAX_PREVIOUS_PLAN_BYTES:
                    previous_plan = normalized
                else:
                    previous_plan = None

                repaired_plan = ProjectPlan.model_validate(normalized)

                ProjectDependencyGraph(repaired_plan)

                ProjectPlanQualityValidator().validate(repaired_plan)

                self._validate_repair(
                    original_plan=original_plan,
                    repaired_plan=repaired_plan,
                )

                if self._validation_service is not None:
                    try:
                        self._validation_service.validate(
                            request=request,
                            development_plan=development_snapshot
                            if development_snapshot is not None
                            else {},
                            agent_spec=spec_snapshot if spec_snapshot is not None else {},
                            project_plan=repaired_plan,
                        )
                    except ProjectPlanSemanticReviewError as exc:
                        raise ProjectPlanRepairError(
                            "Semantic review failed during project plan repair."
                        ) from exc

                return self._build_result(
                    original_plan=original_plan,
                    repaired_plan=repaired_plan,
                    attempts=attempt,
                    elapsed_seconds=time.perf_counter() - started,
                )

            except ValidationError as exc:
                last_error = exc
                feedback = self._format_validation_error(exc)

            except (
                ProjectDependencyError,
                ProjectPlanQualityError,
                ValueError,
                TypeError,
            ) as exc:
                last_error = exc
                feedback = str(exc)[:MAX_FEEDBACK_LENGTH]

        raise ProjectPlanRepairError(
            f"Failed to repair project plan after {self._max_attempts} attempt(s)."
        ) from last_error

    @staticmethod
    def _encode_json(value: Any) -> bytes:
        return json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")

    @classmethod
    def _snapshot_json(
        cls,
        value: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            return json.loads(cls._encode_json(value))

        except (TypeError, ValueError, UnicodeError) as exc:
            raise ValueError("Failure evidence must contain valid JSON data.") from exc

    @classmethod
    def _normalize_response(
        cls,
        response: Any,
    ) -> dict[str, Any]:
        if not isinstance(response, dict):
            raise ValueError("Model response must be a JSON object.")

        encoded = cls._encode_json(response)

        if len(encoded) > MAX_RESPONSE_BYTES:
            raise ValueError("Model response exceeds size limit.")

        return ProjectPlanNormalizer.normalize(response)

    @staticmethod
    def _validate_repair(
        *,
        original_plan: ProjectPlan,
        repaired_plan: ProjectPlan,
    ) -> None:
        if repaired_plan.project_name != original_plan.project_name:
            raise ValueError("Repair must preserve the original project name.")

        if repaired_plan.model_dump(mode="json") == original_plan.model_dump(mode="json"):
            raise ValueError(
                "The repaired project plan is unchanged. "
                "Address the supplied generation failure evidence."
            )

    @staticmethod
    def _format_validation_error(
        error: ValidationError,
    ) -> str:
        messages: list[str] = []

        for issue in error.errors(include_input=False):
            location = ".".join(str(part) for part in issue["loc"])

            messages.append(f"{location}: {issue['msg']}")

        return "\n".join(messages)[:MAX_FEEDBACK_LENGTH]

    @staticmethod
    def _dependency_key(name: str) -> str:
        return name.lower().replace("_", "-").replace(".", "-")

    @classmethod
    def _build_result(
        cls,
        *,
        original_plan: ProjectPlan,
        repaired_plan: ProjectPlan,
        attempts: int,
        elapsed_seconds: float,
    ) -> ProjectPlanRepairResult:
        old_files = {file.path: file.model_dump(mode="json") for file in original_plan.files}

        new_files = {file.path: file.model_dump(mode="json") for file in repaired_plan.files}

        old_dependencies = {
            cls._dependency_key(dependency.name): dependency.model_dump(mode="json")
            for dependency in original_plan.dependencies
        }

        new_dependencies = {
            cls._dependency_key(dependency.name): dependency.model_dump(mode="json")
            for dependency in repaired_plan.dependencies
        }

        return ProjectPlanRepairResult(
            project_plan=repaired_plan.model_copy(deep=True),
            attempts=attempts,
            elapsed_seconds=elapsed_seconds,
            added_files=tuple(sorted(new_files.keys() - old_files.keys())),
            removed_files=tuple(sorted(old_files.keys() - new_files.keys())),
            modified_files=tuple(
                sorted(
                    path
                    for path in old_files.keys() & new_files.keys()
                    if old_files[path] != new_files[path]
                )
            ),
            added_dependencies=tuple(sorted(new_dependencies.keys() - old_dependencies.keys())),
            removed_dependencies=tuple(sorted(old_dependencies.keys() - new_dependencies.keys())),
            modified_dependencies=tuple(
                sorted(
                    name
                    for name in old_dependencies.keys() & new_dependencies.keys()
                    if old_dependencies[name] != new_dependencies[name]
                )
            ),
        )
