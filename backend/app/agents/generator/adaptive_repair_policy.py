from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum

from backend.app.agents.generator.generation_failure import (
    GenerationFailureKind,
)
from backend.app.agents.generator.generation_failure_classifier import (
    FailureCategory,
    FailureClassification,
)


class RepairAction(StrEnum):
    REPAIR_FILE = "repair_file"
    REPAIR_PLAN = "repair_plan"
    DECOMPOSE_TASK = "decompose_task"
    ABORT = "abort"


class RepairReason(StrEnum):
    FILE_IMPLEMENTATION_FAILURE = "file_implementation_failure"
    DEPENDENCY_REVIEW_REQUIRED = "dependency_review_required"
    MODULE_RELATIONSHIP_REVIEW_REQUIRED = "module_relationship_review_required"
    PERSISTENT_IMPLEMENTATION_FAILURE = "persistent_implementation_failure"
    OUTPUT_CONTRACT_FAILURE = "output_contract_failure"
    INFRASTRUCTURE_FAILURE = "infrastructure_failure"
    STATIC_ANALYSIS_FAILURE = "static_analysis_failure"
    CONTEXT_FAILURE = "context_failure"
    PROJECT_INTEGRITY_FAILURE = "project_integrity_failure"
    UNKNOWN_FAILURE = "unknown_failure"
    ACTION_BUDGET_EXHAUSTED = "action_budget_exhausted"
    TOTAL_BUDGET_EXHAUSTED = "total_budget_exhausted"
    ACTION_UNAVAILABLE = "action_unavailable"


@dataclass(frozen=True, slots=True)
class RepairBudget:
    max_file_repairs: int = 1
    max_plan_repairs: int = 2
    max_task_decompositions: int = 1
    max_total_repairs: int = 4

    file_repairs_used: int = 0
    plan_repairs_used: int = 0
    task_decompositions_used: int = 0

    def __post_init__(self) -> None:
        limits = {
            "max_file_repairs": self.max_file_repairs,
            "max_plan_repairs": self.max_plan_repairs,
            "max_task_decompositions": (self.max_task_decompositions),
            "max_total_repairs": self.max_total_repairs,
        }

        for name, value in limits.items():
            if type(value) is not int:
                raise TypeError(f"{name} must be an integer.")

            if not 0 <= value <= 10:
                raise ValueError(f"{name} must be between 0 and 10.")

        usage = (
            (
                "file_repairs_used",
                self.file_repairs_used,
                self.max_file_repairs,
            ),
            (
                "plan_repairs_used",
                self.plan_repairs_used,
                self.max_plan_repairs,
            ),
            (
                "task_decompositions_used",
                self.task_decompositions_used,
                self.max_task_decompositions,
            ),
        )

        for name, used, limit in usage:
            if type(used) is not int:
                raise TypeError(f"{name} must be an integer.")

            if not 0 <= used <= limit:
                raise ValueError(f"{name} exceeds its valid range.")

        if self.total_repairs_used > self.max_total_repairs:
            raise ValueError("Total repair usage exceeds its limit.")

    @property
    def total_repairs_used(self) -> int:
        return self.file_repairs_used + self.plan_repairs_used + self.task_decompositions_used

    @property
    def remaining_total_repairs(self) -> int:
        return self.max_total_repairs - self.total_repairs_used

    @property
    def remaining_file_repairs(self) -> int:
        return min(
            self.max_file_repairs - self.file_repairs_used,
            self.remaining_total_repairs,
        )

    @property
    def remaining_plan_repairs(self) -> int:
        return min(
            self.max_plan_repairs - self.plan_repairs_used,
            self.remaining_total_repairs,
        )

    @property
    def remaining_task_decompositions(self) -> int:
        return min(
            self.max_task_decompositions - self.task_decompositions_used,
            self.remaining_total_repairs,
        )

    @property
    def exhausted(self) -> bool:
        return self.remaining_total_repairs == 0

    def can_consume(
        self,
        action: RepairAction,
    ) -> bool:
        if not isinstance(action, RepairAction):
            raise TypeError("action must be a RepairAction.")

        if action == RepairAction.ABORT:
            return False

        if action == RepairAction.REPAIR_FILE:
            return self.remaining_file_repairs > 0

        if action == RepairAction.REPAIR_PLAN:
            return self.remaining_plan_repairs > 0

        if action == RepairAction.DECOMPOSE_TASK:
            return self.remaining_task_decompositions > 0

        return False

    def consume(
        self,
        action: RepairAction,
    ) -> RepairBudget:
        if not self.can_consume(action):
            raise ValueError(f"Repair action '{action.value}' cannot consume the current budget.")

        if action == RepairAction.REPAIR_FILE:
            return replace(
                self,
                file_repairs_used=(self.file_repairs_used + 1),
            )

        if action == RepairAction.REPAIR_PLAN:
            return replace(
                self,
                plan_repairs_used=(self.plan_repairs_used + 1),
            )

        return replace(
            self,
            task_decompositions_used=(self.task_decompositions_used + 1),
        )

    def to_payload(self) -> dict:
        return {
            "max_file_repairs": self.max_file_repairs,
            "max_plan_repairs": self.max_plan_repairs,
            "max_task_decompositions": (self.max_task_decompositions),
            "max_total_repairs": self.max_total_repairs,
            "file_repairs_used": self.file_repairs_used,
            "plan_repairs_used": self.plan_repairs_used,
            "task_decompositions_used": (self.task_decompositions_used),
            "total_repairs_used": (self.total_repairs_used),
            "remaining_file_repairs": (self.remaining_file_repairs),
            "remaining_plan_repairs": (self.remaining_plan_repairs),
            "remaining_task_decompositions": (self.remaining_task_decompositions),
            "remaining_total_repairs": (self.remaining_total_repairs),
        }


@dataclass(frozen=True, slots=True)
class RepairCapabilities:
    file_repair: bool = True
    plan_repair: bool = True
    task_decomposition: bool = False

    def __post_init__(self) -> None:
        for name in (
            "file_repair",
            "plan_repair",
            "task_decomposition",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a boolean.")

    def supports(
        self,
        action: RepairAction,
    ) -> bool:
        if not isinstance(action, RepairAction):
            raise TypeError("action must be a RepairAction.")

        if action == RepairAction.REPAIR_FILE:
            return self.file_repair

        if action == RepairAction.REPAIR_PLAN:
            return self.plan_repair

        if action == RepairAction.DECOMPOSE_TASK:
            return self.task_decomposition

        return action == RepairAction.ABORT


@dataclass(frozen=True, slots=True)
class RepairDecision:
    action: RepairAction
    reason: RepairReason
    explanation: str
    failed_path: str | None
    categories: tuple[FailureCategory, ...]
    budget: RepairBudget

    @property
    def should_abort(self) -> bool:
        return self.action == RepairAction.ABORT

    @property
    def requires_plan_change(self) -> bool:
        return self.action in (
            RepairAction.REPAIR_PLAN,
            RepairAction.DECOMPOSE_TASK,
        )

    def consume_budget(self) -> RepairBudget:
        if self.should_abort:
            return self.budget

        return self.budget.consume(self.action)

    def to_payload(self) -> dict:
        return {
            "action": self.action.value,
            "reason": self.reason.value,
            "explanation": self.explanation,
            "failed_path": self.failed_path,
            "categories": [category.value for category in self.categories],
            "should_abort": self.should_abort,
            "requires_plan_change": (self.requires_plan_change),
            "budget": self.budget.to_payload(),
        }


class AdaptiveRepairPolicy:
    """Select a bounded repair action from observed evidence."""

    def decide(
        self,
        classification: FailureClassification,
        budget: RepairBudget,
        *,
        capabilities: RepairCapabilities | None = None,
    ) -> RepairDecision:
        if not isinstance(
            classification,
            FailureClassification,
        ):
            raise TypeError("classification must be a FailureClassification.")

        if not isinstance(budget, RepairBudget):
            raise TypeError("budget must be a RepairBudget.")

        if capabilities is None:
            capabilities = RepairCapabilities()

        if not isinstance(
            capabilities,
            RepairCapabilities,
        ):
            raise TypeError("capabilities must be RepairCapabilities.")

        categories = set(classification.current_categories)

        # Infrastructure and integrity failures must
        # never trigger speculative architecture changes.
        terminal_reason = self._terminal_reason(
            classification,
            categories,
        )

        if terminal_reason is not None:
            reason, explanation = terminal_reason

            return self._decision(
                classification,
                budget,
                RepairAction.ABORT,
                reason,
                explanation,
            )

        if budget.exhausted:
            return self._decision(
                classification,
                budget,
                RepairAction.ABORT,
                RepairReason.TOTAL_BUDGET_EXHAUSTED,
                "The total repair budget is exhausted.",
            )

        if classification.failed_path is None:
            return self._decision(
                classification,
                budget,
                RepairAction.ABORT,
                RepairReason.UNKNOWN_FAILURE,
                "No failed file is available for repair.",
            )

        # Syntax errors take priority because an invalid
        # source file cannot provide reliable architecture
        # or implementation evidence.
        if FailureCategory.SYNTAX in categories:
            return self._select(
                classification,
                budget,
                capabilities,
                RepairAction.REPAIR_FILE,
                RepairReason.FILE_IMPLEMENTATION_FAILURE,
                ("Repair the invalid source without changing the project architecture."),
            )

        # Current dependency evidence may justify a
        # planning review. Historical evidence alone
        # must not trigger this branch.
        if FailureCategory.DEPENDENCY in categories:
            return self._select(
                classification,
                budget,
                capabilities,
                RepairAction.REPAIR_PLAN,
                RepairReason.DEPENDENCY_REVIEW_REQUIRED,
                (
                    "Review whether the required "
                    "implementation needs an undeclared "
                    "dependency. Preserve user requirements "
                    "and avoid adding unnecessary packages."
                ),
            )

        if FailureCategory.MODULE_RELATIONSHIP in categories:
            return self._select(
                classification,
                budget,
                capabilities,
                RepairAction.REPAIR_PLAN,
                (RepairReason.MODULE_RELATIONSHIP_REVIEW_REQUIRED),
                ("Review the relationship between planned files and their imports."),
            )

        if FailureCategory.NAME_RESOLUTION in categories:
            return self._select(
                classification,
                budget,
                capabilities,
                RepairAction.REPAIR_FILE,
                RepairReason.FILE_IMPLEMENTATION_FAILURE,
                ("Repair undefined names and imports without weakening functionality."),
            )

        implementation_categories = {
            FailureCategory.INTERFACE,
            FailureCategory.IMPLEMENTATION,
        }

        if categories & implementation_categories:
            return self._implementation_decision(
                classification,
                budget,
                capabilities,
            )

        if FailureCategory.OUTPUT_CONTRACT in categories:
            return self._select(
                classification,
                budget,
                capabilities,
                RepairAction.REPAIR_FILE,
                RepairReason.OUTPUT_CONTRACT_FAILURE,
                ("Regenerate the requested file using the required output contract."),
            )

        return self._decision(
            classification,
            budget,
            RepairAction.ABORT,
            RepairReason.UNKNOWN_FAILURE,
            "No supported repair strategy was identified.",
        )

    def _implementation_decision(
        self,
        classification: FailureClassification,
        budget: RepairBudget,
        capabilities: RepairCapabilities,
    ) -> RepairDecision:
        if capabilities.supports(RepairAction.REPAIR_FILE) and budget.can_consume(
            RepairAction.REPAIR_FILE
        ):
            return self._decision(
                classification,
                budget,
                RepairAction.REPAIR_FILE,
                RepairReason.FILE_IMPLEMENTATION_FAILURE,
                ("Correct the implementation while preserving its planned public interfaces."),
            )

        persistent = set(classification.persistent_categories)

        if persistent & {
            FailureCategory.INTERFACE,
            FailureCategory.IMPLEMENTATION,
        }:
            return self._select(
                classification,
                budget,
                capabilities,
                RepairAction.DECOMPOSE_TASK,
                (RepairReason.PERSISTENT_IMPLEMENTATION_FAILURE),
                (
                    "Evaluate whether the failing task "
                    "should be decomposed into smaller "
                    "implementation units. Preserve all "
                    "required behavior and interfaces."
                ),
            )

        return self._select(
            classification,
            budget,
            capabilities,
            RepairAction.REPAIR_FILE,
            RepairReason.FILE_IMPLEMENTATION_FAILURE,
            "Repair the implementation.",
        )

    @staticmethod
    def _terminal_reason(
        classification: FailureClassification,
        categories: set[FailureCategory],
    ) -> tuple[RepairReason, str] | None:
        kind = classification.failure_kind

        if (
            kind == GenerationFailureKind.MODEL_REQUEST
            or FailureCategory.INFRASTRUCTURE in categories
        ):
            return (
                RepairReason.INFRASTRUCTURE_FAILURE,
                "The model request failed.",
            )

        if FailureCategory.ANALYSIS_FAILURE in categories:
            return (
                RepairReason.STATIC_ANALYSIS_FAILURE,
                "The static analyzer failed internally.",
            )

        if kind == GenerationFailureKind.CONTEXT_BUILD or FailureCategory.CONTEXT in categories:
            return (
                RepairReason.CONTEXT_FAILURE,
                "The generation context could not be built.",
            )

        if (
            kind == GenerationFailureKind.PROJECT_INTEGRITY
            or FailureCategory.PROJECT_INTEGRITY in categories
        ):
            return (
                RepairReason.PROJECT_INTEGRITY_FAILURE,
                "Project integrity validation failed.",
            )

        if (
            kind == GenerationFailureKind.UNKNOWN
            or not categories
            or FailureCategory.UNKNOWN in categories
        ):
            return (
                RepairReason.UNKNOWN_FAILURE,
                "The failure cannot be classified safely.",
            )

        return None

    def _select(
        self,
        classification: FailureClassification,
        budget: RepairBudget,
        capabilities: RepairCapabilities,
        action: RepairAction,
        reason: RepairReason,
        explanation: str,
    ) -> RepairDecision:
        if not capabilities.supports(action):
            return self._decision(
                classification,
                budget,
                RepairAction.ABORT,
                RepairReason.ACTION_UNAVAILABLE,
                (f"Repair action '{action.value}' is not currently available."),
            )

        if not budget.can_consume(action):
            return self._decision(
                classification,
                budget,
                RepairAction.ABORT,
                RepairReason.ACTION_BUDGET_EXHAUSTED,
                (f"The budget for '{action.value}' is exhausted."),
            )

        return self._decision(
            classification,
            budget,
            action,
            reason,
            explanation,
        )

    @staticmethod
    def _decision(
        classification: FailureClassification,
        budget: RepairBudget,
        action: RepairAction,
        reason: RepairReason,
        explanation: str,
    ) -> RepairDecision:
        return RepairDecision(
            action=action,
            reason=reason,
            explanation=explanation,
            failed_path=classification.failed_path,
            categories=classification.current_categories,
            budget=budget,
        )
