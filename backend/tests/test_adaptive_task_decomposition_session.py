from __future__ import annotations

import pytest

from backend.app.agents.generator.adaptive_repair_policy import (
    RepairAction,
    RepairBudget,
    RepairReason,
)
from backend.app.agents.generator.adaptive_repair_session import AdaptiveRepairSession
from backend.app.agents.generator.generation_failure import (
    FileGenerationFailure,
    GenerationAttemptFailure,
    GenerationFailureKind,
    ProjectGenerationFailureContext,
)
from backend.tests.test_adaptive_repair_session import (
    model_project_plan as model_project_plan,
)
from backend.tests.test_adaptive_repair_session import (
    project_plan as project_plan,
)


def failure(plan, code="MISSING_INTERFACE", count=2):
    feedback = f"[{code}] Test diagnostic."
    kind = GenerationFailureKind.CONTENT_VALIDATION
    attempts = [
        GenerationAttemptFailure.create(
            attempt=i,
            kind=kind,
            feedback=feedback,
            candidate_source="def wrong():\n    return 1\n",
        )
        for i in range(1, count + 1)
    ]
    return ProjectGenerationFailureContext.create(
        request="Build a custom Agent.",
        project_plan=plan,
        failed_path="custom_logic.py",
        completed_files={},
        kind=kind,
        feedback=feedback,
        file_failure=FileGenerationFailure.create(
            path="custom_logic.py",
            failures=attempts,
        ),
    )


def session(*, enabled=True, local=0, decomposition=1, total=3):
    return AdaptiveRepairSession(
        budget=RepairBudget(
            max_file_repairs=local,
            max_plan_repairs=2,
            max_task_decompositions=decomposition,
            max_total_repairs=total,
        ),
        enable_task_decomposition=enabled,
    )


def test_deferred_decomposition(project_plan):
    s = session()
    s.begin_round(1)
    f = failure(project_plan)
    assert not s.authorize_local_recovery(f)
    assert s.total_repair_count == 0
    assert s.decision_history == ()
    assert s.resolve_terminal_failure(f).action == RepairAction.DECOMPOSE_TASK
    assert s.task_decomposition_count == 1
    assert s.plan_repair_count == 0
    assert s.failure_history == (f,)
    record = s.decision_history[0]
    assert record.authorized
    assert record.budget_before.task_decompositions_used == 0
    assert record.budget_after.task_decompositions_used == 1
    with pytest.raises(RuntimeError):
        s.resolve_terminal_failure(f)
    s.begin_round(2)
    s.finish_round()


def test_terminal_without_callback(project_plan):
    s = session()
    s.begin_round(1)
    assert s.resolve_terminal_failure(failure(project_plan)).action == RepairAction.DECOMPOSE_TASK
    assert s.total_repair_count == 1


def test_local_first_then_decompose(project_plan):
    s = session(local=1)
    s.begin_round(1)
    f = failure(project_plan)
    assert s.authorize_local_recovery(f)
    assert s.resolve_terminal_failure(f).action == RepairAction.DECOMPOSE_TASK
    assert s.local_repair_count == 1
    assert s.task_decomposition_count == 1
    assert s.total_repair_count == 2


@pytest.mark.parametrize(
    "options,reason",
    [
        ({"enabled": False}, RepairReason.ACTION_UNAVAILABLE),
        ({"decomposition": 0}, RepairReason.ACTION_BUDGET_EXHAUSTED),
        ({"total": 0}, RepairReason.TOTAL_BUDGET_EXHAUSTED),
    ],
)
def test_limits(project_plan, options, reason):
    s = session(**options)
    s.begin_round(1)
    d = s.resolve_terminal_failure(failure(project_plan))
    assert d.action == RepairAction.ABORT
    assert d.reason == reason
    assert s.total_repair_count == 0
    assert not s.decision_history[0].authorized


@pytest.mark.parametrize("code", ["PYTHON_SYNTAX_ERROR", "UNDEFINED_NAME", "STATIC_ANALYSIS_ERROR"])
def test_no_speculative_decomposition(project_plan, code):
    s = session()
    s.begin_round(1)
    assert s.resolve_terminal_failure(failure(project_plan, code)).action == RepairAction.ABORT
    assert s.task_decomposition_count == 0


def test_dependency_still_repairs_plan(project_plan):
    s = session()
    s.begin_round(1)
    f = failure(project_plan, "UNDECLARED_EXTERNAL_IMPORT")
    assert s.resolve_terminal_failure(f).action == RepairAction.REPAIR_PLAN
    assert s.plan_repair_count == 1
    assert s.task_decomposition_count == 0


def test_nonpersistent_interface(project_plan):
    s = session()
    s.begin_round(1)
    assert s.resolve_terminal_failure(failure(project_plan, count=1)).should_abort
    assert s.total_repair_count == 0


def test_shared_budget(project_plan):
    s = session(total=1)
    s.begin_round(1)
    s.resolve_terminal_failure(failure(project_plan))
    s.begin_round(2)
    d = s.resolve_terminal_failure(failure(project_plan, "UNDECLARED_EXTERNAL_IMPORT"))
    assert d.reason == RepairReason.TOTAL_BUDGET_EXHAUSTED
    assert s.total_repair_count == 1


def test_decomposition_budget_across_rounds(project_plan):
    s = session()
    s.begin_round(1)
    s.resolve_terminal_failure(failure(project_plan))
    s.begin_round(2)
    d = s.resolve_terminal_failure(failure(project_plan))
    assert d.reason == RepairReason.ACTION_BUDGET_EXHAUSTED
    assert s.task_decomposition_count == 1


def test_default_disabled():
    s = AdaptiveRepairSession(budget=RepairBudget())
    assert not s.task_decomposition_enabled
    assert s.task_decomposition_count == 0


@pytest.mark.parametrize("value", [None, 1, "true"])
def test_invalid_flag(value):
    with pytest.raises(TypeError):
        session(enabled=value)
