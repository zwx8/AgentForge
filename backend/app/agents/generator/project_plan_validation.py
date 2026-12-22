from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from backend.app.agents.generator.project_dependency_graph import (
    ProjectDependencyGraph,
)
from backend.app.agents.generator.project_plan_consistency import (
    ProjectPlanConsistencyValidator,
)
from backend.app.agents.generator.project_plan_quality import (
    ProjectPlanQualityValidator,
)
from backend.app.agents.generator.project_plan_semantic_reviewer import (
    ProjectPlanSemanticReviewer,
    ProjectPlanSemanticReviewResult,
)
from backend.app.llm.base import LLMClient
from backend.app.schemas.project_plan import ProjectPlan


@dataclass(frozen=True, slots=True)
class ProjectPlanValidationResult:
    """Result of the unified project validation pipeline."""

    project_name: str
    semantic_review: ProjectPlanSemanticReviewResult | None = None

    @property
    def passed(self) -> bool:
        return self.semantic_review is None or self.semantic_review.passed

    @property
    def semantic_review_performed(self) -> bool:
        return self.semantic_review is not None

    @property
    def blocking_count(self) -> int:
        if self.semantic_review is None:
            return 0

        return self.semantic_review.blocking_count

    @property
    def warning_count(self) -> int:
        if self.semantic_review is None:
            return 0

        return self.semantic_review.warning_count

    def to_payload(self) -> dict[str, Any]:
        return {
            "project_name": self.project_name,
            "passed": self.passed,
            "semantic_review_performed": (self.semantic_review_performed),
            "blocking_count": self.blocking_count,
            "warning_count": self.warning_count,
            "semantic_review": (
                self.semantic_review.to_payload() if self.semantic_review is not None else None
            ),
        }


class ProjectPlanValidationError(ValueError):
    """Raised when semantic review rejects a project plan."""

    def __init__(
        self,
        result: ProjectPlanValidationResult,
    ) -> None:
        self.result = result

        feedback = ""

        if result.semantic_review is not None:
            feedback = result.semantic_review.to_feedback()

        super().__init__("Project plan semantic validation failed:\n" + feedback)


class ProjectPlanValidationService:
    """Apply deterministic and optional semantic validation.

    Deterministic checks always run before semantic review.

    This service does not repair plans, generate source
    code, install dependencies or execute generated code.
    """

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        *,
        enable_semantic_review: bool = False,
        max_review_attempts: int = 2,
        max_review_output_tokens: int = 4096,
    ) -> None:
        if type(enable_semantic_review) is not bool:
            raise TypeError("enable_semantic_review must be a boolean.")

        if type(max_review_attempts) is not int or not 1 <= max_review_attempts <= 3:
            raise ValueError("max_review_attempts must be between 1 and 3.")

        if (
            type(max_review_output_tokens) is not int
            or not 512 <= max_review_output_tokens <= 16384
        ):
            raise ValueError("Invalid max_review_output_tokens.")

        self._semantic_reviewer: ProjectPlanSemanticReviewer | None = None

        if enable_semantic_review:
            if not callable(getattr(llm_client, "chat_json", None)):
                raise TypeError("Semantic review requires an LLM client.")

            self._semantic_reviewer = ProjectPlanSemanticReviewer(
                llm_client,
                max_attempts=max_review_attempts,
                max_output_tokens=max_review_output_tokens,
            )

    @property
    def semantic_review_enabled(self) -> bool:
        return self._semantic_reviewer is not None

    def analyze(
        self,
        *,
        request: str,
        development_plan: dict[str, Any],
        agent_spec: dict[str, Any],
        project_plan: ProjectPlan,
    ) -> ProjectPlanValidationResult:
        if not isinstance(request, str) or not request.strip() or len(request) > 20000:
            raise ValueError("Invalid user request.")

        if not isinstance(development_plan, dict):
            raise TypeError("development_plan must be a dictionary.")

        if not isinstance(agent_spec, dict):
            raise TypeError("agent_spec must be a dictionary.")

        if not isinstance(project_plan, ProjectPlan):
            raise TypeError("project_plan must be a ProjectPlan.")

        snapshot = ProjectPlan.model_validate(project_plan.model_dump(mode="python"))

        from copy import deepcopy

        from backend.app.agents.generator.approval_scope import (
            align_agent_spec_with_request,
        )

        aligned_agent_spec = align_agent_spec_with_request(
            request, deepcopy(agent_spec)
        )

        # Stage 1: Dependency graph validation.
        ProjectDependencyGraph(snapshot)

        # Stage 2: Generic project quality.
        ProjectPlanQualityValidator.validate(snapshot)

        # Stage 3: Deterministic consistency.
        ProjectPlanConsistencyValidator.validate(snapshot)

        # Stage 4: Optional semantic review.
        semantic_review = None

        if self._semantic_reviewer is not None:
            semantic_review = self._semantic_reviewer.review(
                request=request,
                development_plan=development_plan,
                agent_spec=aligned_agent_spec,
                project_plan=snapshot,
            )

        return ProjectPlanValidationResult(
            project_name=snapshot.project_name,
            semantic_review=semantic_review,
        )

    def validate(
        self,
        *,
        request: str,
        development_plan: dict[str, Any],
        agent_spec: dict[str, Any],
        project_plan: ProjectPlan,
    ) -> ProjectPlanValidationResult:
        result = self.analyze(
            request=request,
            development_plan=development_plan,
            agent_spec=agent_spec,
            project_plan=project_plan,
        )

        if not result.passed:
            raise ProjectPlanValidationError(result)

        return result
