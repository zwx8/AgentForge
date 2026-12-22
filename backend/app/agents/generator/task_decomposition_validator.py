from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from backend.app.agents.generator.project_plan_validation import (
    ProjectPlanValidationResult,
    ProjectPlanValidationService,
)
from backend.app.llm.base import LLMClient
from backend.app.schemas.project_plan import ProjectPlan
from backend.app.schemas.task_decomposition import TaskDecomposition


class TaskDecompositionValidationError(ValueError):
    """A proposed decomposition violates the local change contract."""

    def __init__(self, issues: tuple[str, ...]) -> None:
        self.issues = issues
        super().__init__("\n".join(issues))


@dataclass(frozen=True, slots=True)
class TaskDecompositionValidationResult:
    target_path: str
    added_files: tuple[str, ...]
    plan_validation: ProjectPlanValidationResult

    @property
    def passed(self) -> bool:
        return self.plan_validation.passed

    def to_payload(self) -> dict[str, Any]:
        return {
            "target_path": self.target_path,
            "added_files": list(self.added_files),
            "passed": self.passed,
            "plan_validation": self.plan_validation.to_payload(),
        }


class TaskDecompositionValidator:
    """Validate a local plan change before it can be adopted."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        *,
        enable_semantic_review: bool = False,
        max_review_attempts: int = 2,
        max_review_output_tokens: int = 4096,
    ) -> None:
        self._validation = ProjectPlanValidationService(
            llm_client,
            enable_semantic_review=enable_semantic_review,
            max_review_attempts=max_review_attempts,
            max_review_output_tokens=max_review_output_tokens,
        )

    @property
    def semantic_review_enabled(self) -> bool:
        return self._validation.semantic_review_enabled

    def validate(
        self,
        *,
        request: str,
        development_plan: dict[str, Any],
        agent_spec: dict[str, Any],
        project_plan: ProjectPlan,
        decomposition: TaskDecomposition,
    ) -> TaskDecompositionValidationResult:
        if not isinstance(project_plan, ProjectPlan):
            raise TypeError("project_plan must be a ProjectPlan.")
        if not isinstance(decomposition, TaskDecomposition):
            raise TypeError("decomposition must be a TaskDecomposition.")
        original = ProjectPlan.model_validate(project_plan.model_dump(mode="python"))
        candidate = TaskDecomposition.model_validate(decomposition.model_dump(mode="python"))
        revised = candidate.revised_plan
        old = {file.path: file for file in original.files}
        new = {file.path: file for file in revised.files}
        target = candidate.target_path
        added = set(new) - set(old)
        issues: list[str] = []
        for field in ("project_name", "entrypoint", "description", "schema_version"):
            if getattr(original, field) != getattr(revised, field):
                issues.append(f"[PROJECT_IDENTITY_CHANGED] {field}")
        if original.acceptance_criteria != revised.acceptance_criteria:
            issues.append("[ACCEPTANCE_CRITERIA_CHANGED] Preserve original criteria.")
        if original.dependencies != revised.dependencies:
            issues.append("[EXTERNAL_DEPENDENCIES_CHANGED] Preserve dependencies.")
        for path in sorted(set(old) - set(new)):
            issues.append(f"[ORIGINAL_FILE_REMOVED] {path}")
        if added != set(candidate.subtask_paths):
            issues.append("[SUBTASK_SET_MISMATCH] Added files must equal declared subtasks.")
        for path in sorted(set(old) & set(new) - {target}):
            if old[path] != new[path]:
                issues.append(f"[UNRELATED_FILE_CHANGED] {path}")
        if target not in old:
            issues.append(f"[UNKNOWN_TARGET] {target}")
        else:
            before, after = old[target], new[target]
            if before.kind != after.kind:
                issues.append(f"[TARGET_KIND_CHANGED] {target}")
            if before.interfaces != after.interfaces:
                issues.append(f"[PUBLIC_INTERFACES_CHANGED] {target}")
            if before == after:
                issues.append(f"[TARGET_UNCHANGED] {target}")
        if issues:
            raise TaskDecompositionValidationError(tuple(issues))
        result = self._validation.validate(
            request=request,
            development_plan=deepcopy(development_plan),
            agent_spec=deepcopy(agent_spec),
            project_plan=revised,
        )
        return TaskDecompositionValidationResult(target, tuple(sorted(added)), result)
