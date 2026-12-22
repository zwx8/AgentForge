from __future__ import annotations

from dataclasses import dataclass

from backend.app.agents.generator.adaptive_repair_policy import (
    AdaptiveRepairPolicy,
    RepairAction,
    RepairBudget,
    RepairCapabilities,
    RepairDecision,
)
from backend.app.agents.generator.generation_failure import (
    ProjectGenerationFailureContext,
)
from backend.app.agents.generator.generation_failure_classifier import (
    FailureClassification,
    GenerationFailureClassifier,
)


@dataclass(frozen=True, slots=True)
class RepairDecisionRecord:
    """One observed failure and its associated repair decision."""

    generation_round: int
    classification: FailureClassification
    decision: RepairDecision
    budget_before: RepairBudget
    budget_after: RepairBudget
    authorized: bool

    @property
    def action(self) -> RepairAction:
        return self.decision.action

    def to_payload(self) -> dict:
        return {
            "generation_round": self.generation_round,
            "classification": self.classification.to_payload(),
            "decision": self.decision.to_payload(),
            "budget_before": self.budget_before.to_payload(),
            "budget_after": self.budget_after.to_payload(),
            "authorized": self.authorized,
        }


class AdaptiveRepairSession:
    """Manage repair decisions for one autonomous generation run.

    A session must not be shared across independent generation runs.
    """

    def __init__(
        self,
        *,
        budget: RepairBudget,
        enable_task_decomposition: bool = False,
    ) -> None:
        if not isinstance(budget, RepairBudget):
            raise TypeError("budget must be a RepairBudget.")

        if budget.total_repairs_used != 0:
            raise ValueError("A new repair session requires an unused budget.")

        if type(enable_task_decomposition) is not bool:
            raise TypeError("enable_task_decomposition must be a boolean.")

        self._enable_task_decomposition = enable_task_decomposition
        self._budget = budget

        self._classifier = GenerationFailureClassifier()
        self._policy = AdaptiveRepairPolicy()

        self._failure_history: list[ProjectGenerationFailureContext] = []

        self._decision_history: list[RepairDecisionRecord] = []

        self._generation_round = 0

        self._pending_failure: ProjectGenerationFailureContext | None = None

        self._pending_classification: FailureClassification | None = None

        self._pending_decision: RepairDecision | None = None

        self._local_repair_paths: set[str] = set()

        self._round_closed = True

    @property
    def budget(self) -> RepairBudget:
        return self._budget

    @property
    def generation_round(self) -> int:
        return self._generation_round

    @property
    def failure_history(
        self,
    ) -> tuple[ProjectGenerationFailureContext, ...]:
        return tuple(self._failure_history)

    @property
    def decision_history(
        self,
    ) -> tuple[RepairDecisionRecord, ...]:
        return tuple(self._decision_history)

    @property
    def local_repair_count(self) -> int:
        return self._budget.file_repairs_used

    @property
    def plan_repair_count(self) -> int:
        return self._budget.plan_repairs_used

    @property
    def task_decomposition_enabled(self) -> bool:
        return self._enable_task_decomposition

    @property
    def task_decomposition_count(self) -> int:
        return self._budget.task_decompositions_used

    @property
    def total_repair_count(self) -> int:
        return self._budget.total_repairs_used

    def begin_round(self, generation_round: int) -> None:
        """Start a new generation round."""

        if type(generation_round) is not int:
            raise TypeError("generation_round must be an integer.")

        if generation_round != self._generation_round + 1:
            raise ValueError("Generation rounds must be sequential.")

        if not self._round_closed:
            raise RuntimeError("The previous generation round is still open.")

        self._generation_round = generation_round

        self._pending_failure = None
        self._pending_classification = None
        self._pending_decision = None

        self._local_repair_paths.clear()

        self._round_closed = False

    def finish_round(self) -> None:
        """Close a successful generation round."""

        self._require_open_round()

        if self._pending_decision is not None:
            raise RuntimeError("Cannot finish a round with a pending repair decision.")

        self._round_closed = True

    def authorize_local_recovery(
        self,
        failure: ProjectGenerationFailureContext,
    ) -> bool:
        """Callback supplied to ProjectCodeGenerator.

        Only local repair decisions are executed here.

        Plan repair, task decomposition and abort decisions are deferred until
        ProjectCodeGenerator returns its terminal exception.
        """

        self._require_open_round()
        self._validate_failure(failure)

        if self._pending_decision is not None:
            raise RuntimeError("A repair decision is already pending.")

        path = failure.failed_path

        if path is None:
            raise ValueError("Local recovery requires a failed file path.")

        if path in self._local_repair_paths:
            raise RuntimeError(
                "Local recovery was already authorized for this file in the current round."
            )

        classification = self._classifier.classify(failure)

        decision = self._policy.decide(
            classification,
            self._budget,
            capabilities=RepairCapabilities(
                file_repair=True,
                plan_repair=True,
                task_decomposition=self._enable_task_decomposition,
            ),
        )

        self._failure_history.append(failure)

        if decision.action == RepairAction.REPAIR_FILE:
            self._record_decision(
                classification=classification,
                decision=decision,
                authorized=True,
            )

            self._local_repair_paths.add(path)

            return True

        # The project generator will propagate the failure.
        # Do not consume a plan-changing action budget yet.
        self._pending_failure = failure
        self._pending_classification = classification
        self._pending_decision = decision

        return False

    def resolve_terminal_failure(
        self,
        failure: ProjectGenerationFailureContext,
    ) -> RepairDecision:
        """Resolve a failure after project generation has stopped."""

        self._require_open_round()
        self._validate_failure(failure)

        if self._pending_decision is not None:
            if failure != self._pending_failure:
                raise RuntimeError("Terminal failure does not match the pending repair decision.")

            classification = self._pending_classification
            decision = self._pending_decision

            assert classification is not None

            self._pending_failure = None
            self._pending_classification = None
            self._pending_decision = None

        else:
            self._failure_history.append(failure)

            classification = self._classifier.classify(failure)

            # ProjectCodeGenerator has already terminated.
            # Its in-memory workspace is no longer available.
            # Therefore another local repair cannot be started here.
            decision = self._policy.decide(
                classification,
                self._budget,
                capabilities=RepairCapabilities(
                    file_repair=False,
                    plan_repair=True,
                    task_decomposition=self._enable_task_decomposition,
                ),
            )

        authorized = decision.action in (
            RepairAction.REPAIR_PLAN,
            RepairAction.DECOMPOSE_TASK,
        )

        self._record_decision(
            classification=classification,
            decision=decision,
            authorized=authorized,
        )

        self._round_closed = True

        return decision

    def _record_decision(
        self,
        *,
        classification: FailureClassification,
        decision: RepairDecision,
        authorized: bool,
    ) -> None:
        before = self._budget

        if decision.budget != before:
            raise RuntimeError("Repair decision uses an outdated budget.")

        if authorized:
            if decision.should_abort:
                raise RuntimeError("Abort decisions cannot consume repair budget.")

            self._budget = decision.consume_budget()

        self._decision_history.append(
            RepairDecisionRecord(
                generation_round=self._generation_round,
                classification=classification,
                decision=decision,
                budget_before=before,
                budget_after=self._budget,
                authorized=authorized,
            )
        )

    def _require_open_round(self) -> None:
        if self._round_closed:
            raise RuntimeError("No active generation round.")

    @staticmethod
    def _validate_failure(
        failure: ProjectGenerationFailureContext,
    ) -> None:
        if not isinstance(
            failure,
            ProjectGenerationFailureContext,
        ):
            raise TypeError("failure must be a ProjectGenerationFailureContext.")
