from __future__ import annotations

import pytest

from backend.app.agents.generator.adaptive_repair_policy import (
    RepairAction,
    RepairBudget,
)
from backend.app.agents.generator.adaptive_repair_session import (
    AdaptiveRepairSession,
)
from backend.app.agents.generator.generation_failure import (
    FileGenerationFailure,
    GenerationAttemptFailure,
    GenerationFailureKind,
    ProjectGenerationFailureContext,
)
from backend.app.schemas.project_plan import ProjectPlan
from backend.tests.test_project_planning_service import (
    model_project_plan as model_project_plan,
)


@pytest.fixture
def project_plan(model_project_plan):
    return ProjectPlan.model_validate(model_project_plan)


@pytest.fixture
def session():
    return AdaptiveRepairSession(
        budget=RepairBudget(
            max_file_repairs=1,
            max_plan_repairs=2,
            max_task_decompositions=0,
            max_total_repairs=3,
        )
    )


def make_failure(
    project_plan,
    *,
    feedback="[UNDEFINED_NAME] undefined name 'value'",
    kind=GenerationFailureKind.CONTENT_VALIDATION,
    path="custom_logic.py",
):
    attempt = GenerationAttemptFailure.create(
        attempt=1,
        kind=kind,
        feedback=feedback,
        candidate_source=("def run(user_input: str) -> str:\n    return value\n"),
    )

    file_failure = FileGenerationFailure.create(
        path=path,
        failures=[attempt],
    )

    return ProjectGenerationFailureContext.create(
        request="Build a custom Agent.",
        project_plan=project_plan,
        failed_path=path,
        completed_files={},
        kind=kind,
        feedback=feedback,
        file_failure=file_failure,
    )


def test_initial_session(session):
    assert session.generation_round == 0
    assert session.failure_history == ()
    assert session.decision_history == ()
    assert session.total_repair_count == 0


def test_invalid_budget():
    with pytest.raises(TypeError):
        AdaptiveRepairSession(budget=None)


def test_used_budget_rejected():
    budget = RepairBudget().consume(RepairAction.REPAIR_FILE)

    with pytest.raises(ValueError):
        AdaptiveRepairSession(budget=budget)


def test_begin_round(session):
    session.begin_round(1)

    assert session.generation_round == 1


@pytest.mark.parametrize("value", [0, -1, 2])
def test_nonsequential_round_rejected(session, value):
    with pytest.raises(ValueError):
        session.begin_round(value)


@pytest.mark.parametrize("value", [True, "1", None])
def test_invalid_round_type(session, value):
    with pytest.raises(TypeError):
        session.begin_round(value)


def test_cannot_begin_before_previous_round_closed(session):
    session.begin_round(1)

    with pytest.raises(RuntimeError):
        session.begin_round(2)


def test_finish_successful_round(session):
    session.begin_round(1)
    session.finish_round()

    session.begin_round(2)

    assert session.generation_round == 2


def test_local_repair_requires_active_round(
    session,
    project_plan,
):
    with pytest.raises(RuntimeError):
        session.authorize_local_recovery(make_failure(project_plan))


def test_local_repair_authorization(
    session,
    project_plan,
):
    session.begin_round(1)

    failure = make_failure(project_plan)

    assert session.authorize_local_recovery(failure)

    assert session.local_repair_count == 1
    assert session.plan_repair_count == 0
    assert session.total_repair_count == 1

    assert session.failure_history == (failure,)

    record = session.decision_history[0]

    assert record.action == RepairAction.REPAIR_FILE
    assert record.authorized
    assert record.budget_before.file_repairs_used == 0
    assert record.budget_after.file_repairs_used == 1


def test_duplicate_local_authorization_rejected(
    session,
    project_plan,
):
    session.begin_round(1)

    failure = make_failure(project_plan)

    assert session.authorize_local_recovery(failure)

    with pytest.raises(RuntimeError):
        session.authorize_local_recovery(failure)

    assert session.local_repair_count == 1


def test_plan_repair_is_deferred(
    session,
    project_plan,
):
    session.begin_round(1)

    failure = make_failure(
        project_plan,
        feedback=("[UNDECLARED_EXTERNAL_IMPORT] External dependency is not declared."),
    )

    assert not session.authorize_local_recovery(failure)

    assert session.total_repair_count == 0
    assert session.decision_history == ()
    assert session.failure_history == (failure,)


def test_pending_plan_repair_consumed_once(
    session,
    project_plan,
):
    session.begin_round(1)

    failure = make_failure(
        project_plan,
        feedback="[UNDECLARED_EXTERNAL_IMPORT] Missing package.",
    )

    assert not session.authorize_local_recovery(failure)

    decision = session.resolve_terminal_failure(failure)

    assert decision.action == RepairAction.REPAIR_PLAN

    assert session.plan_repair_count == 1
    assert session.total_repair_count == 1

    assert len(session.failure_history) == 1
    assert len(session.decision_history) == 1

    with pytest.raises(RuntimeError):
        session.resolve_terminal_failure(failure)

    assert session.plan_repair_count == 1


def test_pending_decision_rejects_different_failure(
    session,
    project_plan,
):
    session.begin_round(1)

    first = make_failure(
        project_plan,
        feedback="[UNDECLARED_EXTERNAL_IMPORT] Missing package.",
    )

    second = make_failure(project_plan)

    assert not session.authorize_local_recovery(first)

    with pytest.raises(RuntimeError):
        session.resolve_terminal_failure(second)

    assert session.total_repair_count == 0


def test_pending_decision_prevents_round_completion(
    session,
    project_plan,
):
    session.begin_round(1)

    failure = make_failure(
        project_plan,
        feedback="[UNDECLARED_EXTERNAL_IMPORT] Missing package.",
    )

    assert not session.authorize_local_recovery(failure)

    with pytest.raises(RuntimeError):
        session.finish_round()


def test_pending_decision_prevents_new_authorization(
    session,
    project_plan,
):
    session.begin_round(1)

    failure = make_failure(
        project_plan,
        feedback="[UNDECLARED_EXTERNAL_IMPORT] Missing package.",
    )

    assert not session.authorize_local_recovery(failure)

    with pytest.raises(RuntimeError):
        session.authorize_local_recovery(failure)


def test_successful_local_repair_closes_round(
    session,
    project_plan,
):
    session.begin_round(1)

    assert session.authorize_local_recovery(make_failure(project_plan))

    session.finish_round()

    assert session.local_repair_count == 1

    session.begin_round(2)


def test_failed_local_repair_preserves_both_failures(
    session,
    project_plan,
):
    session.begin_round(1)

    first = make_failure(project_plan)

    assert session.authorize_local_recovery(first)

    second = make_failure(
        project_plan,
        feedback="[PYTHON_SYNTAX_ERROR] Invalid syntax.",
    )

    decision = session.resolve_terminal_failure(second)

    assert decision.action == RepairAction.ABORT

    assert session.failure_history == (
        first,
        second,
    )

    assert len(session.decision_history) == 2

    assert session.local_repair_count == 1
    assert session.plan_repair_count == 0


def test_failed_local_repair_can_escalate_to_plan(
    session,
    project_plan,
):
    session.begin_round(1)

    first = make_failure(project_plan)

    assert session.authorize_local_recovery(first)

    second = make_failure(
        project_plan,
        feedback="[UNDECLARED_EXTERNAL_IMPORT] Missing package.",
    )

    decision = session.resolve_terminal_failure(second)

    assert decision.action == RepairAction.REPAIR_PLAN

    assert session.local_repair_count == 1
    assert session.plan_repair_count == 1
    assert session.total_repair_count == 2


def test_terminal_dependency_failure_without_callback(
    session,
    project_plan,
):
    session.begin_round(1)

    failure = make_failure(
        project_plan,
        feedback="[UNDECLARED_EXTERNAL_IMPORT] Missing package.",
    )

    decision = session.resolve_terminal_failure(failure)

    assert decision.action == RepairAction.REPAIR_PLAN
    assert session.plan_repair_count == 1


def test_terminal_syntax_failure_cannot_resume_workspace(
    session,
    project_plan,
):
    session.begin_round(1)

    failure = make_failure(
        project_plan,
        feedback="[PYTHON_SYNTAX_ERROR] Invalid syntax.",
    )

    decision = session.resolve_terminal_failure(failure)

    assert decision.action == RepairAction.ABORT
    assert session.total_repair_count == 0


def test_infrastructure_failure_does_not_consume_budget(
    session,
    project_plan,
):
    session.begin_round(1)

    failure = make_failure(
        project_plan,
        kind=GenerationFailureKind.MODEL_REQUEST,
        feedback="Model unavailable.",
    )

    decision = session.resolve_terminal_failure(failure)

    assert decision.action == RepairAction.ABORT
    assert session.total_repair_count == 0


def test_budget_shared_across_rounds(
    session,
    project_plan,
):
    session.begin_round(1)

    dependency_failure = make_failure(
        project_plan,
        feedback="[UNDECLARED_EXTERNAL_IMPORT] Missing package.",
    )

    assert not session.authorize_local_recovery(dependency_failure)

    session.resolve_terminal_failure(dependency_failure)

    session.begin_round(2)

    syntax_failure = make_failure(
        project_plan,
        feedback="[PYTHON_SYNTAX_ERROR] Invalid syntax.",
    )

    assert session.authorize_local_recovery(syntax_failure)

    assert session.plan_repair_count == 1
    assert session.local_repair_count == 1
    assert session.budget.remaining_total_repairs == 1

    session.finish_round()


def test_total_budget_exhausted(project_plan):
    session = AdaptiveRepairSession(
        budget=RepairBudget(
            max_file_repairs=1,
            max_plan_repairs=2,
            max_task_decompositions=0,
            max_total_repairs=1,
        )
    )

    session.begin_round(1)

    assert session.authorize_local_recovery(make_failure(project_plan))

    failure = make_failure(
        project_plan,
        feedback="[UNDECLARED_EXTERNAL_IMPORT] Missing package.",
    )

    decision = session.resolve_terminal_failure(failure)

    assert decision.action == RepairAction.ABORT
    assert session.total_repair_count == 1
    assert session.budget.exhausted


def test_abort_decision_not_double_recorded(
    session,
    project_plan,
):
    session.begin_round(1)

    failure = make_failure(
        project_plan,
        feedback="[STATIC_ANALYSIS_ERROR] Analyzer failed.",
    )

    assert not session.authorize_local_recovery(failure)

    decision = session.resolve_terminal_failure(failure)

    assert decision.action == RepairAction.ABORT
    assert len(session.failure_history) == 1
    assert len(session.decision_history) == 1
    assert session.total_repair_count == 0


def test_independent_sessions(project_plan):
    budget = RepairBudget()

    first = AdaptiveRepairSession(budget=budget)
    second = AdaptiveRepairSession(budget=budget)

    first.begin_round(1)

    assert first.authorize_local_recovery(make_failure(project_plan))

    assert first.total_repair_count == 1
    assert second.total_repair_count == 0
    assert budget.total_repairs_used == 0


def test_decision_record_payload(
    session,
    project_plan,
):
    session.begin_round(1)

    session.authorize_local_recovery(make_failure(project_plan))

    payload = session.decision_history[0].to_payload()

    assert payload["generation_round"] == 1
    assert payload["authorized"]
    assert payload["decision"]["action"] == "repair_file"

    assert payload["budget_before"]["file_repairs_used"] == 0

    assert payload["budget_after"]["file_repairs_used"] == 1


def test_invalid_failure_type(session):
    session.begin_round(1)

    with pytest.raises(TypeError):
        session.authorize_local_recovery(None)


def test_decision_history_snapshot(
    session,
    project_plan,
):
    session.begin_round(1)

    previous = session.decision_history

    session.authorize_local_recovery(make_failure(project_plan))

    assert previous == ()
    assert len(session.decision_history) == 1
