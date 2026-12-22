from __future__ import annotations

import json
import time
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from backend.app.agents.generator.adaptive_repair_policy import (
    RepairAction,
    RepairBudget,
)
from backend.app.agents.generator.adaptive_repair_session import (
    AdaptiveRepairSession,
    RepairDecisionRecord,
)
from backend.app.agents.generator.generation_failure import (
    GenerationFailureKind,
    ProjectGenerationFailureContext,
)
from backend.app.agents.generator.project_code_generator import (
    GeneratedProject,
    ProjectCodeGenerator,
    ProjectGenerationError,
)
from backend.app.agents.generator.project_plan_repair_service import (
    ProjectPlanRepairError,
    ProjectPlanRepairResult,
    ProjectPlanRepairService,
)
from backend.app.agents.generator.task_decomposition_service import (
    TaskDecompositionError,
    TaskDecompositionService,
)
from backend.app.agents.generator.task_decomposition_validator import (
    TaskDecompositionValidationError,
    TaskDecompositionValidator,
)
from backend.app.llm.base import LLMClient
from backend.app.schemas.project_plan import ProjectPlan

REPAIRABLE_FAILURE_KINDS = frozenset(
    {
        GenerationFailureKind.CONTENT_VALIDATION,
    }
)


class AutonomousProjectGenerationError(RuntimeError):
    """Raised when autonomous project generation cannot complete."""

    def __init__(
        self,
        message: str,
        *,
        generation_rounds: int = 0,
        repair_results: tuple[ProjectPlanRepairResult, ...] = (),
        failure_history: tuple[ProjectGenerationFailureContext, ...] = (),
        final_plan: ProjectPlan | None = None,
        decision_history: tuple[RepairDecisionRecord, ...] = (),
        repair_budget: RepairBudget | None = None,
        task_decomposition_count: int = 0,
    ) -> None:
        super().__init__(message)

        self.generation_rounds = generation_rounds
        self.repair_results = repair_results
        self.failure_history = failure_history
        self.decision_history = decision_history
        self.repair_budget = repair_budget
        self.task_decomposition_count = task_decomposition_count

        self.final_plan = final_plan.model_copy(deep=True) if final_plan is not None else None

    @property
    def repair_count(self) -> int:
        return len(self.repair_results)

    @property
    def local_repair_count(self) -> int:
        if self.repair_budget is None:
            return 0

        return self.repair_budget.file_repairs_used

    @property
    def total_repair_count(self) -> int:
        if self.repair_budget is None:
            return self.repair_count

        return self.repair_budget.total_repairs_used

    @property
    def last_failure(
        self,
    ) -> ProjectGenerationFailureContext | None:
        if not self.failure_history:
            return None

        return self.failure_history[-1]

    @property
    def last_decision(self) -> RepairDecisionRecord | None:
        if not self.decision_history:
            return None

        return self.decision_history[-1]


@dataclass(frozen=True, slots=True)
class AutonomousProjectResult:
    """A generated project and its autonomous repair history."""

    project: GeneratedProject

    original_plan: ProjectPlan

    final_plan: ProjectPlan

    generation_rounds: int

    repair_results: tuple[ProjectPlanRepairResult, ...]

    failure_history: tuple[ProjectGenerationFailureContext, ...]

    elapsed_seconds: float

    decision_history: tuple[RepairDecisionRecord, ...] = ()

    repair_budget: RepairBudget | None = None

    task_decomposition_count: int = 0

    @property
    def repair_count(self) -> int:
        """Number of accepted project plan repairs."""

        return len(self.repair_results)

    @property
    def local_repair_count(self) -> int:
        """Number of authorized local recovery operations."""

        if self.repair_budget is None:
            return self.project.total_recoveries

        return self.repair_budget.file_repairs_used

    @property
    def total_repair_count(self) -> int:
        if self.repair_budget is None:
            return self.repair_count + self.local_repair_count

        return self.repair_budget.total_repairs_used

    @property
    def adaptive_repair_enabled(self) -> bool:
        return self.repair_budget is not None

    @property
    def was_repaired(self) -> bool:
        return self.total_repair_count > 0

    @property
    def file_count(self) -> int:
        return self.project.file_count

    @property
    def total_bytes(self) -> int:
        return self.project.total_bytes

    @property
    def recovered_files(self) -> tuple[str, ...]:
        return self.project.recovered_files

    @property
    def is_complete(self) -> bool:
        expected_paths = {file.path for file in self.final_plan.files}

        base_complete = (
            self.project.is_complete
            and self.project.project_name == self.final_plan.project_name
            and self.project.entrypoint == self.final_plan.entrypoint
            and set(self.project.files) == expected_paths
            and self.generation_rounds == self.repair_count + self.task_decomposition_count + 1
        )

        if not base_complete:
            return False

        if self.repair_budget is None:
            return len(self.failure_history) == self.repair_count

        authorized_file_repairs = sum(
            record.authorized and record.action == RepairAction.REPAIR_FILE
            for record in self.decision_history
        )

        authorized_plan_repairs = sum(
            record.authorized and record.action == RepairAction.REPAIR_PLAN
            for record in self.decision_history
        )

        authorized_task_decompositions = sum(
            record.authorized and record.action == RepairAction.DECOMPOSE_TASK
            for record in self.decision_history
        )

        final_round_file_repairs = sum(
            record.authorized
            and record.action == RepairAction.REPAIR_FILE
            and record.generation_round == self.generation_rounds
            for record in self.decision_history
        )

        return (
            self.repair_budget.plan_repairs_used == self.repair_count
            and self.repair_budget.file_repairs_used == authorized_file_repairs
            and authorized_plan_repairs == self.repair_count
            and authorized_task_decompositions == self.task_decomposition_count
            and self.repair_budget.task_decompositions_used == self.task_decomposition_count
            and len(self.failure_history) == len(self.decision_history)
            and all(record.authorized for record in self.decision_history)
            and self.project.total_recoveries == final_round_file_repairs
        )


class AutonomousProjectGenerator:
    """Coordinate project generation and bounded plan repair.

    Each generation round starts from an independent project plan.

    Previously generated source files are not reused after plan repair.

    Generated source code is never imported or executed.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        max_plan_repairs: int = 2,
        max_attempts_per_file: int = 4,
        max_file_output_tokens: int = 4096,
        max_parallel_files: int = 1,
        max_plan_repair_attempts: int = 3,
        max_plan_output_tokens: int = 8192,
        enable_adaptive_repair: bool = False,
        max_file_repairs: int = 1,
        max_total_repairs: int | None = None,
        enable_task_decomposition: bool = False,
        max_task_decompositions: int = 1,
        enable_consistency_validation: bool = False,
        enable_semantic_review: bool = False,
        max_review_attempts: int = 2,
        max_review_output_tokens: int = 4096,
    ) -> None:
        if type(max_plan_repairs) is not int or not 0 <= max_plan_repairs <= 3:
            raise ValueError("max_plan_repairs must be between 0 and 3.")

        if type(enable_adaptive_repair) is not bool:
            raise TypeError("enable_adaptive_repair must be a boolean.")

        if type(enable_task_decomposition) is not bool:
            raise TypeError("enable_task_decomposition must be a boolean.")

        if type(max_file_repairs) is not int or not 0 <= max_file_repairs <= 3:
            raise ValueError("max_file_repairs must be between 0 and 3.")

        if type(max_task_decompositions) is not int or not 0 <= max_task_decompositions <= 3:
            raise ValueError("max_task_decompositions must be between 0 and 3.")

        effective_task_decompositions = max_task_decompositions if enable_task_decomposition else 0

        if max_total_repairs is None:
            max_total_repairs = max_file_repairs + max_plan_repairs + effective_task_decompositions

        self._initial_repair_budget = RepairBudget(
            max_file_repairs=max_file_repairs,
            max_plan_repairs=max_plan_repairs,
            max_task_decompositions=effective_task_decompositions,
            max_total_repairs=max_total_repairs,
        )
        self._enable_task_decomposition = enable_task_decomposition

        self._enable_adaptive_repair = enable_adaptive_repair

        self._max_plan_repairs = max_plan_repairs

        self._project_generator = ProjectCodeGenerator(
            llm_client,
            max_attempts_per_file=max_attempts_per_file,
            max_output_tokens=max_file_output_tokens,
            max_parallel_files=max_parallel_files,
        )

        self._plan_repair_service = ProjectPlanRepairService(
            llm_client,
            max_attempts=max_plan_repair_attempts,
            max_output_tokens=max_plan_output_tokens,
            enable_consistency_validation=enable_consistency_validation,
            enable_semantic_review=enable_semantic_review,
            max_review_attempts=max_review_attempts,
            max_review_output_tokens=max_review_output_tokens,
        )

        self._task_decomposition_service = TaskDecompositionService(
            llm_client,
            max_attempts=max_plan_repair_attempts,
            max_output_tokens=max_plan_output_tokens,
        )

        self._task_decomposition_validator = TaskDecompositionValidator(
            llm_client,
            enable_semantic_review=enable_semantic_review,
            max_review_attempts=max_review_attempts,
            max_review_output_tokens=max_review_output_tokens,
        )

        self._enable_plan_validation = enable_consistency_validation or enable_semantic_review

        self._enable_semantic_review = enable_semantic_review

    @property
    def max_plan_repairs(self) -> int:
        return self._max_plan_repairs

    @property
    def max_generation_rounds(self) -> int:
        return self._max_plan_repairs + self._initial_repair_budget.max_task_decompositions + 1

    @property
    def task_decomposition_enabled(self) -> bool:
        return self._enable_task_decomposition

    @property
    def adaptive_repair_enabled(self) -> bool:
        return self._enable_adaptive_repair

    @property
    def max_file_repairs(self) -> int:
        return self._initial_repair_budget.max_file_repairs

    @property
    def max_total_repairs(self) -> int:
        return self._initial_repair_budget.max_total_repairs

    @property
    def unified_plan_validation_enabled(self) -> bool:
        return self._enable_plan_validation

    @property
    def semantic_review_enabled(self) -> bool:
        return self._enable_semantic_review

    @property
    def plan_semantic_review_enabled(self) -> bool:
        return self._enable_semantic_review

    def _repair_project_plan(
        self,
        *,
        request: str,
        project_plan: ProjectPlan,
        failure_evidence: dict[str, Any],
        development_plan: dict[str, Any],
        agent_spec: dict[str, Any],
    ) -> ProjectPlanRepairResult:
        """Repair a plan while preserving original context."""

        if self._enable_plan_validation:
            return self._plan_repair_service.repair(
                request=request,
                project_plan=project_plan.model_copy(deep=True),
                failure_evidence=failure_evidence,
                development_plan=deepcopy(development_plan),
                agent_spec=deepcopy(agent_spec),
            )

        # Keep the legacy call contract unchanged.
        return self._plan_repair_service.repair(
            request=request,
            project_plan=project_plan.model_copy(deep=True),
            failure_evidence=failure_evidence,
        )

    def generate(
        self,
        *,
        request: str,
        development_plan: dict[str, Any],
        agent_spec: dict[str, Any],
        project_plan: ProjectPlan,
    ) -> AutonomousProjectResult:
        if self._enable_adaptive_repair:
            return self._generate_adaptive(
                request=request,
                development_plan=development_plan,
                agent_spec=agent_spec,
                project_plan=project_plan,
            )

        started = time.perf_counter()

        if not isinstance(request, str):
            raise TypeError("Request must be a string.")

        request = request.strip()

        if not request or len(request) > 20_000:
            raise ValueError("Invalid original request.")

        if not isinstance(development_plan, dict):
            raise TypeError("development_plan must be a dictionary.")

        if not isinstance(agent_spec, dict):
            raise TypeError("agent_spec must be a dictionary.")

        if not isinstance(project_plan, ProjectPlan):
            raise TypeError("project_plan must be a ProjectPlan.")

        original_plan = ProjectPlan.model_validate(project_plan.model_dump(mode="json"))

        current_plan = original_plan.model_copy(deep=True)

        development_snapshot = deepcopy(development_plan)

        agent_spec_snapshot = deepcopy(agent_spec)

        repair_results: list[ProjectPlanRepairResult] = []

        failure_history: list[ProjectGenerationFailureContext] = []

        seen_plans = {self._plan_fingerprint(current_plan)}

        for generation_round in range(
            1,
            self.max_generation_rounds + 1,
        ):
            try:
                project = self._project_generator.generate(
                    request=request,
                    development_plan=deepcopy(development_snapshot),
                    agent_spec=deepcopy(agent_spec_snapshot),
                    project_plan=current_plan.model_copy(deep=True),
                )

            except ProjectGenerationError as exc:
                failure_context = exc.failure_context

                if isinstance(
                    failure_context,
                    ProjectGenerationFailureContext,
                ):
                    failure_history.append(failure_context)

                if not self._is_repairable(
                    failure_context,
                    request=request,
                    current_plan=current_plan,
                ):
                    raise AutonomousProjectGenerationError(
                        "Project generation failed with a non-repairable failure.",
                        generation_rounds=generation_round,
                        repair_results=tuple(repair_results),
                        failure_history=tuple(failure_history),
                        final_plan=current_plan,
                    ) from exc

                if len(repair_results) >= self._max_plan_repairs:
                    raise AutonomousProjectGenerationError(
                        "Project plan repair budget exhausted.",
                        generation_rounds=generation_round,
                        repair_results=tuple(repair_results),
                        failure_history=tuple(failure_history),
                        final_plan=current_plan,
                    ) from exc

                assert failure_context is not None

                try:
                    repair_result = self._repair_project_plan(
                        request=request,
                        project_plan=current_plan,
                        failure_evidence=self._build_repair_evidence(
                            failure_context,
                            generation_round=generation_round,
                            failure_history=failure_history,
                        ),
                        development_plan=development_snapshot,
                        agent_spec=agent_spec_snapshot,
                    )

                except ProjectPlanRepairError as repair_error:
                    raise AutonomousProjectGenerationError(
                        "Autonomous project plan repair failed.",
                        generation_rounds=generation_round,
                        repair_results=tuple(repair_results),
                        failure_history=tuple(failure_history),
                        final_plan=current_plan,
                    ) from repair_error

                revised_plan = repair_result.project_plan.model_copy(deep=True)

                fingerprint = self._plan_fingerprint(revised_plan)

                if fingerprint in seen_plans:
                    raise AutonomousProjectGenerationError(
                        "Project plan repair produced a previously attempted plan.",
                        generation_rounds=generation_round,
                        repair_results=tuple(repair_results),
                        failure_history=tuple(failure_history),
                        final_plan=current_plan,
                    ) from exc

                seen_plans.add(fingerprint)

                repair_results.append(repair_result)

                current_plan = revised_plan

                continue

            result = AutonomousProjectResult(
                project=project,
                original_plan=original_plan.model_copy(deep=True),
                final_plan=current_plan.model_copy(deep=True),
                generation_rounds=generation_round,
                repair_results=tuple(repair_results),
                failure_history=tuple(failure_history),
                elapsed_seconds=(time.perf_counter() - started),
            )

            if not result.is_complete:
                raise AutonomousProjectGenerationError(
                    "Autonomous generation returned an incomplete project.",
                    generation_rounds=generation_round,
                    repair_results=tuple(repair_results),
                    failure_history=tuple(failure_history),
                    final_plan=current_plan,
                )

            return result

        raise AutonomousProjectGenerationError(
            "Autonomous generation rounds exhausted.",
            generation_rounds=self.max_generation_rounds,
            repair_results=tuple(repair_results),
            failure_history=tuple(failure_history),
            final_plan=current_plan,
        )

    def _generate_adaptive(
        self,
        *,
        request: str,
        development_plan: dict[str, Any],
        agent_spec: dict[str, Any],
        project_plan: ProjectPlan,
    ) -> AutonomousProjectResult:
        """Generate a project using adaptive repair decisions."""

        started = time.perf_counter()

        if not isinstance(request, str):
            raise TypeError("Request must be a string.")

        request = request.strip()

        if not request or len(request) > 20_000:
            raise ValueError("Invalid original request.")

        if not isinstance(development_plan, dict):
            raise TypeError("development_plan must be a dictionary.")

        if not isinstance(agent_spec, dict):
            raise TypeError("agent_spec must be a dictionary.")

        if not isinstance(project_plan, ProjectPlan):
            raise TypeError("project_plan must be a ProjectPlan.")

        original_plan = ProjectPlan.model_validate(project_plan.model_dump(mode="json"))

        current_plan = original_plan.model_copy(deep=True)

        development_snapshot = deepcopy(development_plan)

        agent_spec_snapshot = deepcopy(agent_spec)

        session = AdaptiveRepairSession(
            budget=self._initial_repair_budget,
            enable_task_decomposition=self._enable_task_decomposition,
        )

        repair_results: list[ProjectPlanRepairResult] = []
        task_decomposition_count = 0

        seen_plans = {self._plan_fingerprint(current_plan)}

        generation_round = 0

        def make_error(
            message: str,
            *,
            extra_failure: (ProjectGenerationFailureContext | None) = None,
        ) -> AutonomousProjectGenerationError:
            history = session.failure_history

            if extra_failure is not None and (not history or history[-1] != extra_failure):
                history = (*history, extra_failure)

            return AutonomousProjectGenerationError(
                message,
                generation_rounds=generation_round,
                repair_results=tuple(repair_results),
                failure_history=history,
                final_plan=current_plan,
                decision_history=session.decision_history,
                repair_budget=session.budget,
                task_decomposition_count=task_decomposition_count,
            )

        for generation_round in range(
            1,
            self.max_generation_rounds + 1,
        ):
            session.begin_round(generation_round)

            def authorize_local_recovery(
                failure: ProjectGenerationFailureContext,
                *,
                round_plan: ProjectPlan = current_plan,
            ) -> bool:
                if not self._matches_failure_context(
                    failure,
                    request=request,
                    current_plan=round_plan,
                ):
                    raise ValueError(
                        "Local recovery failure context does not match the current generation."
                    )

                return session.authorize_local_recovery(failure)

            try:
                project = self._project_generator.generate(
                    request=request,
                    development_plan=deepcopy(development_snapshot),
                    agent_spec=deepcopy(agent_spec_snapshot),
                    project_plan=current_plan.model_copy(deep=True),
                    recovery_decider=authorize_local_recovery,
                )

            except ProjectGenerationError as exc:
                failure = exc.failure_context

                if not self._matches_failure_context(
                    failure,
                    request=request,
                    current_plan=current_plan,
                ):
                    raise make_error(
                        (
                            "Project generation failed with an invalid or missing "
                            f"failure context: {exc}"
                        ),
                        extra_failure=(
                            failure
                            if isinstance(
                                failure,
                                ProjectGenerationFailureContext,
                            )
                            else None
                        ),
                    ) from exc

                assert failure is not None

                try:
                    decision = session.resolve_terminal_failure(failure)

                except (RuntimeError, TypeError, ValueError) as state_error:
                    raise make_error(
                        "Adaptive repair session could not resolve the terminal failure.",
                        extra_failure=failure,
                    ) from state_error

                if decision.action == RepairAction.DECOMPOSE_TASK:
                    try:
                        decomposition_result = self._task_decomposition_service.decompose(
                            request=request,
                            development_plan=deepcopy(development_snapshot),
                            agent_spec=deepcopy(agent_spec_snapshot),
                            project_plan=current_plan.model_copy(deep=True),
                            failure_context=failure,
                        )
                        decomposition = decomposition_result.decomposition
                        validation_result = self._task_decomposition_validator.validate(
                            request=request,
                            development_plan=deepcopy(development_snapshot),
                            agent_spec=deepcopy(agent_spec_snapshot),
                            project_plan=current_plan.model_copy(deep=True),
                            decomposition=decomposition,
                        )
                        if not validation_result.passed:
                            raise TaskDecompositionValidationError(
                                ("Proposed task decomposition failed project-plan validation.",)
                            )
                        revised_plan = decomposition.revised_plan.model_copy(deep=True)
                        fingerprint = self._plan_fingerprint(revised_plan)
                        if fingerprint in seen_plans:
                            raise TaskDecompositionValidationError(
                                ("Task decomposition produced a previously attempted plan.",)
                            )
                    except (
                        TaskDecompositionError,
                        TaskDecompositionValidationError,
                        TypeError,
                        ValueError,
                    ) as decomposition_error:
                        raise make_error(
                            "Autonomous task decomposition failed."
                        ) from decomposition_error

                    seen_plans.add(fingerprint)
                    current_plan = revised_plan
                    task_decomposition_count += 1
                    continue

                if decision.action != RepairAction.REPAIR_PLAN:
                    raise make_error(
                        f"Adaptive project generation stopped: {decision.reason.value}."
                    ) from exc

                # The session has already consumed the
                # plan repair budget. Do not consume it again.

                try:
                    repair_result = self._repair_project_plan(
                        request=request,
                        project_plan=current_plan,
                        failure_evidence=self._build_adaptive_repair_evidence(
                            failure,
                            session=session,
                        ),
                        development_plan=development_snapshot,
                        agent_spec=agent_spec_snapshot,
                    )

                except ProjectPlanRepairError as repair_error:
                    raise make_error("Autonomous project plan repair failed.") from repair_error

                revised_plan = repair_result.project_plan.model_copy(deep=True)

                fingerprint = self._plan_fingerprint(revised_plan)

                if fingerprint in seen_plans:
                    raise make_error(
                        "Project plan repair produced a previously attempted plan."
                    ) from exc

                seen_plans.add(fingerprint)

                repair_results.append(repair_result)

                current_plan = revised_plan

                continue

            try:
                session.finish_round()

            except RuntimeError as state_error:
                raise make_error(
                    "Adaptive repair session could not complete the generation round."
                ) from state_error

            result = AutonomousProjectResult(
                project=project,
                original_plan=original_plan.model_copy(deep=True),
                final_plan=current_plan.model_copy(deep=True),
                generation_rounds=generation_round,
                repair_results=tuple(repair_results),
                failure_history=session.failure_history,
                elapsed_seconds=(time.perf_counter() - started),
                decision_history=session.decision_history,
                repair_budget=session.budget,
                task_decomposition_count=task_decomposition_count,
            )

            if not result.is_complete:
                raise make_error("Autonomous generation returned an incomplete project.")

            return result

        raise make_error("Autonomous generation rounds exhausted.")

    @staticmethod
    def _matches_failure_context(
        failure: ProjectGenerationFailureContext | None,
        *,
        request: str,
        current_plan: ProjectPlan,
    ) -> bool:
        """Validate failure ownership before repair decisions."""

        if not isinstance(
            failure,
            ProjectGenerationFailureContext,
        ):
            return False

        if failure.request != request:
            return False

        if failure.project_plan.model_dump(mode="json") != current_plan.model_dump(mode="json"):
            return False

        if failure.failed_path is not None:
            planned_paths = {file.path for file in current_plan.files}

            if failure.failed_path not in planned_paths:
                return False

        if failure.file_failure is not None:
            if failure.file_failure.path != failure.failed_path:
                return False

            if failure.file_failure.last_failure.kind != failure.kind:
                return False

        if failure.kind == GenerationFailureKind.CONTENT_VALIDATION:
            if failure.file_failure is None:
                return False

            if failure.failed_path is None:
                return False

        return True

    @staticmethod
    def _build_adaptive_repair_evidence(
        failure: ProjectGenerationFailureContext,
        *,
        session: AdaptiveRepairSession,
    ) -> dict[str, Any]:
        """Build bounded evidence for model-driven plan repair."""

        evidence = failure.to_payload()

        evidence.pop("user_request", None)
        evidence.pop("project_plan", None)

        evidence["generation_round"] = session.generation_round

        evidence["repair_budget"] = session.budget.to_payload()

        records = session.decision_history

        if records:
            latest = records[-1]

            evidence["failure_classification"] = latest.classification.to_payload()

            evidence["repair_decision"] = latest.decision.to_payload()

        previous_failures = []

        for record, previous in zip(
            records[:-1],
            session.failure_history[:-1],
            strict=True,
        ):
            previous_failures.append(
                {
                    "generation_round": (record.generation_round),
                    "failed_path": previous.failed_path,
                    "failure_kind": previous.kind.value,
                    "feedback": previous.feedback[:1000],
                    "action": record.action.value,
                    "authorized": record.authorized,
                    "categories": [
                        category.value for category in (record.classification.current_categories)
                    ],
                }
            )

        evidence["previous_failures"] = previous_failures

        return evidence

    @staticmethod
    def _is_repairable(
        failure_context: (ProjectGenerationFailureContext | None),
        *,
        request: str,
        current_plan: ProjectPlan,
    ) -> bool:
        if not isinstance(
            failure_context,
            ProjectGenerationFailureContext,
        ):
            return False

        if failure_context.kind not in REPAIRABLE_FAILURE_KINDS:
            return False

        if failure_context.request != request:
            return False

        if failure_context.project_plan.model_dump(mode="json") != current_plan.model_dump(
            mode="json"
        ):
            return False

        if failure_context.file_failure is None:
            return False

        return failure_context.file_failure.last_failure.kind == failure_context.kind

    @staticmethod
    def _plan_fingerprint(
        project_plan: ProjectPlan,
    ) -> str:
        return json.dumps(
            project_plan.model_dump(mode="json"),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    @staticmethod
    def _build_repair_evidence(
        failure_context: ProjectGenerationFailureContext,
        *,
        generation_round: int,
        failure_history: list[ProjectGenerationFailureContext],
    ) -> dict[str, Any]:
        evidence = failure_context.to_payload()

        # The repair service already receives the original
        # request and the current project plan separately.
        # Avoid sending these large fields twice.
        evidence.pop("user_request", None)
        evidence.pop("project_plan", None)

        evidence["generation_round"] = generation_round

        evidence["previous_failures"] = [
            {
                "generation_round": index,
                "failed_path": failure.failed_path,
                "failure_kind": failure.kind.value,
                "feedback": failure.feedback,
            }
            for index, failure in enumerate(
                failure_history[:-1],
                start=1,
            )
        ]

        return evidence
