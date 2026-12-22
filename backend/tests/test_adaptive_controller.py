from __future__ import annotations

from unittest.mock import Mock

import pytest

from backend.app.agents.generator.adaptive_repair_policy import (
    RepairAction,
    RepairReason,
)
from backend.app.agents.generator.autonomous_project_generator import (
    AutonomousProjectGenerationError,
    AutonomousProjectGenerator,
)
from backend.app.agents.generator.generation_failure import (
    FileGenerationFailure,
    GenerationAttemptFailure,
    GenerationFailureKind,
    ProjectGenerationFailureContext,
)
from backend.app.agents.generator.project_code_generator import (
    ProjectGenerationError,
)
from backend.app.agents.generator.project_plan_repair_service import (
    ProjectPlanRepairError,
)
from backend.tests.test_autonomous_project_generator import (
    REQUEST,
    generate,
    make_project,
    make_repair_result,
    make_revised_plan,
)
from backend.tests.test_autonomous_project_generator import (
    original_plan as original_plan,
)
from backend.tests.test_project_planning_service import (
    FakeLLMClient,
)
from backend.tests.test_project_planning_service import (
    model_project_plan as model_project_plan,
)

DEPENDENCY_FEEDBACK = "[UNDECLARED_EXTERNAL_IMPORT] External dependency is not declared."

SYNTAX_FEEDBACK = "[PYTHON_SYNTAX_ERROR] Invalid Python syntax."

NAME_FEEDBACK = "[UNDEFINED_NAME] undefined name 'value'"


def make_generator(**options):
    options.setdefault(
        "enable_adaptive_repair",
        True,
    )

    generator = AutonomousProjectGenerator(
        FakeLLMClient([]),
        **options,
    )

    generator._project_generator = Mock()

    generator._plan_repair_service = Mock()

    return generator


def make_failure(
    plan,
    *,
    feedback=DEPENDENCY_FEEDBACK,
    kind=GenerationFailureKind.CONTENT_VALIDATION,
    request=REQUEST,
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

    context = ProjectGenerationFailureContext.create(
        request=request,
        project_plan=plan,
        failed_path=path,
        completed_files={},
        kind=kind,
        feedback=feedback,
        file_failure=file_failure,
    )

    return ProjectGenerationError(
        "Project generation failed.",
        failed_path=path,
        failure_context=context,
    )


def make_recovered_project(plan):
    from dataclasses import replace

    project = make_project(plan)

    records = tuple(
        replace(
            record,
            attempts=2,
            recovery_count=1,
        )
        if record.path == "custom_logic.py"
        else record
        for record in project.records
    )

    return replace(
        project,
        records=records,
    )


@pytest.fixture
def generator():
    return make_generator()


@pytest.fixture
def revised_plan(original_plan):
    return make_revised_plan(
        original_plan,
        "Revised project architecture.",
    )


def test_legacy_mode_is_default():
    generator = AutonomousProjectGenerator(FakeLLMClient([]))

    assert not generator.adaptive_repair_enabled


def test_adaptive_mode_enabled(generator):
    assert generator.adaptive_repair_enabled
    assert generator.max_file_repairs == 1
    assert generator.max_plan_repairs == 2
    assert generator.max_total_repairs == 3


@pytest.mark.parametrize(
    "value",
    [None, 1, "true"],
)
def test_invalid_adaptive_flag(value):
    with pytest.raises(TypeError):
        AutonomousProjectGenerator(
            FakeLLMClient([]),
            enable_adaptive_repair=value,
        )


@pytest.mark.parametrize(
    "value",
    [-1, 4, True, 1.5],
)
def test_invalid_file_budget(value):
    with pytest.raises(ValueError):
        make_generator(max_file_repairs=value)


def test_first_round_success(
    generator,
    original_plan,
):
    generator._project_generator.generate.return_value = make_project(original_plan)

    result = generate(
        generator,
        original_plan,
    )

    assert result.is_complete
    assert result.adaptive_repair_enabled
    assert result.generation_rounds == 1
    assert result.total_repair_count == 0
    assert result.decision_history == ()
    assert result.failure_history == ()
    assert not result.was_repaired

    generator._plan_repair_service.repair.assert_not_called()


def test_recovery_callback_is_supplied(
    generator,
    original_plan,
):
    generator._project_generator.generate.return_value = make_project(original_plan)

    generate(generator, original_plan)

    arguments = generator._project_generator.generate.call_args.kwargs

    assert callable(arguments["recovery_decider"])


def test_successful_local_recovery(
    generator,
    original_plan,
):
    failure = make_failure(
        original_plan,
        feedback=NAME_FEEDBACK,
    )

    def generate_project(**kwargs):
        assert kwargs["recovery_decider"](failure.failure_context)

        return make_recovered_project(original_plan)

    generator._project_generator.generate.side_effect = generate_project

    result = generate(
        generator,
        original_plan,
    )

    assert result.is_complete
    assert result.was_repaired
    assert result.local_repair_count == 1
    assert result.repair_count == 0
    assert result.total_repair_count == 1
    assert result.generation_rounds == 1

    assert result.recovered_files == ("custom_logic.py",)

    assert len(result.failure_history) == 1

    assert result.decision_history[0].action == RepairAction.REPAIR_FILE

    generator._plan_repair_service.repair.assert_not_called()


def test_dependency_failure_repairs_plan(
    generator,
    original_plan,
    revised_plan,
):
    failure = make_failure(original_plan)

    def generate_project(**kwargs):
        if kwargs["project_plan"] == original_plan:
            assert not kwargs["recovery_decider"](failure.failure_context)

            raise failure

        return make_project(revised_plan)

    generator._project_generator.generate.side_effect = generate_project

    generator._plan_repair_service.repair.return_value = make_repair_result(revised_plan)

    result = generate(
        generator,
        original_plan,
    )

    assert result.is_complete
    assert result.generation_rounds == 2
    assert result.repair_count == 1
    assert result.local_repair_count == 0
    assert result.total_repair_count == 1
    assert result.final_plan == revised_plan

    assert len(result.failure_history) == 1
    assert len(result.decision_history) == 1

    assert result.decision_history[0].action == RepairAction.REPAIR_PLAN


def test_plan_repair_without_local_callback(
    generator,
    original_plan,
    revised_plan,
):
    generator._project_generator.generate.side_effect = [
        make_failure(original_plan),
        make_project(revised_plan),
    ]

    generator._plan_repair_service.repair.return_value = make_repair_result(revised_plan)

    result = generate(
        generator,
        original_plan,
    )

    assert result.is_complete
    assert result.repair_count == 1
    assert result.total_repair_count == 1


def test_plan_then_local_recovery(
    generator,
    original_plan,
    revised_plan,
):
    first = make_failure(original_plan)

    second = make_failure(
        revised_plan,
        feedback=SYNTAX_FEEDBACK,
    )

    def generate_project(**kwargs):
        decide = kwargs["recovery_decider"]

        if kwargs["project_plan"] == original_plan:
            assert not decide(first.failure_context)

            raise first

        assert decide(second.failure_context)

        return make_recovered_project(revised_plan)

    generator._project_generator.generate.side_effect = generate_project

    generator._plan_repair_service.repair.return_value = make_repair_result(revised_plan)

    result = generate(
        generator,
        original_plan,
    )

    assert result.is_complete
    assert result.generation_rounds == 2
    assert result.repair_count == 1
    assert result.local_repair_count == 1
    assert result.total_repair_count == 2

    assert result.repair_budget.remaining_total_repairs == 1

    assert [record.action for record in result.decision_history] == [
        RepairAction.REPAIR_PLAN,
        RepairAction.REPAIR_FILE,
    ]


def test_failed_local_repair_stops(
    generator,
    original_plan,
):
    first = make_failure(
        original_plan,
        feedback=NAME_FEEDBACK,
    )

    second = make_failure(
        original_plan,
        feedback=SYNTAX_FEEDBACK,
    )

    def generate_project(**kwargs):
        assert kwargs["recovery_decider"](first.failure_context)

        raise second

    generator._project_generator.generate.side_effect = generate_project

    with pytest.raises(AutonomousProjectGenerationError) as caught:
        generate(generator, original_plan)

    error = caught.value

    assert error.local_repair_count == 1
    assert error.repair_count == 0
    assert error.total_repair_count == 1
    assert len(error.failure_history) == 2

    assert error.last_decision.action == RepairAction.ABORT

    generator._plan_repair_service.repair.assert_not_called()


def test_failed_local_repair_escalates_to_plan(
    generator,
    original_plan,
    revised_plan,
):
    first = make_failure(
        original_plan,
        feedback=NAME_FEEDBACK,
    )

    second = make_failure(
        original_plan,
        feedback=DEPENDENCY_FEEDBACK,
    )

    def generate_project(**kwargs):
        if kwargs["project_plan"] == original_plan:
            assert kwargs["recovery_decider"](first.failure_context)

            raise second

        return make_project(revised_plan)

    generator._project_generator.generate.side_effect = generate_project

    generator._plan_repair_service.repair.return_value = make_repair_result(revised_plan)

    result = generate(
        generator,
        original_plan,
    )

    assert result.is_complete
    assert result.local_repair_count == 1
    assert result.repair_count == 1
    assert result.total_repair_count == 2
    assert result.recovered_files == ()

    assert len(result.failure_history) == 2


def test_plan_repair_evidence_contains_decision(
    generator,
    original_plan,
    revised_plan,
):
    generator._project_generator.generate.side_effect = [
        make_failure(original_plan),
        make_project(revised_plan),
    ]

    generator._plan_repair_service.repair.return_value = make_repair_result(revised_plan)

    generate(generator, original_plan)

    evidence = generator._plan_repair_service.repair.call_args.kwargs["failure_evidence"]

    assert evidence["generation_round"] == 1

    assert evidence["repair_decision"]["action"] == "repair_plan"

    assert evidence["repair_budget"]["plan_repairs_used"] == 1

    assert "dependency" in (evidence["failure_classification"]["current_categories"])

    assert "user_request" not in evidence
    assert "project_plan" not in evidence


def test_zero_total_budget(original_plan):
    generator = make_generator(
        max_total_repairs=0,
    )

    generator._project_generator.generate.side_effect = make_failure(original_plan)

    with pytest.raises(AutonomousProjectGenerationError) as caught:
        generate(generator, original_plan)

    assert caught.value.total_repair_count == 0

    assert caught.value.last_decision.decision.reason == RepairReason.TOTAL_BUDGET_EXHAUSTED

    generator._plan_repair_service.repair.assert_not_called()


def test_zero_file_budget(original_plan):
    generator = make_generator(
        max_file_repairs=0,
    )

    failure = make_failure(
        original_plan,
        feedback=SYNTAX_FEEDBACK,
    )

    def generate_project(**kwargs):
        assert not kwargs["recovery_decider"](failure.failure_context)

        raise failure

    generator._project_generator.generate.side_effect = generate_project

    with pytest.raises(AutonomousProjectGenerationError) as caught:
        generate(generator, original_plan)

    assert caught.value.local_repair_count == 0

    assert caught.value.last_decision.decision.reason == RepairReason.ACTION_BUDGET_EXHAUSTED


def test_zero_plan_budget(original_plan):
    generator = make_generator(
        max_plan_repairs=0,
    )

    generator._project_generator.generate.side_effect = make_failure(original_plan)

    with pytest.raises(AutonomousProjectGenerationError) as caught:
        generate(generator, original_plan)

    assert caught.value.total_repair_count == 0

    generator._plan_repair_service.repair.assert_not_called()


@pytest.mark.parametrize(
    "kind",
    [
        GenerationFailureKind.MODEL_REQUEST,
        GenerationFailureKind.CONTEXT_BUILD,
        GenerationFailureKind.PROJECT_INTEGRITY,
        GenerationFailureKind.UNKNOWN,
    ],
)
def test_terminal_failure_does_not_repair(
    generator,
    original_plan,
    kind,
):
    generator._project_generator.generate.side_effect = make_failure(
        original_plan,
        kind=kind,
    )

    with pytest.raises(AutonomousProjectGenerationError) as caught:
        generate(generator, original_plan)

    assert caught.value.total_repair_count == 0

    assert caught.value.last_decision.action == RepairAction.ABORT

    generator._plan_repair_service.repair.assert_not_called()


def test_analyzer_failure_does_not_repair(
    generator,
    original_plan,
):
    generator._project_generator.generate.side_effect = make_failure(
        original_plan,
        feedback="[STATIC_ANALYSIS_ERROR] Analyzer failed.",
    )

    with pytest.raises(AutonomousProjectGenerationError) as caught:
        generate(generator, original_plan)

    assert caught.value.last_decision.decision.reason == RepairReason.STATIC_ANALYSIS_FAILURE

    assert caught.value.total_repair_count == 0


def test_missing_failure_context(
    generator,
    original_plan,
):
    generator._project_generator.generate.side_effect = ProjectGenerationError(
        "Missing failure context."
    )

    with pytest.raises(AutonomousProjectGenerationError) as caught:
        generate(generator, original_plan)

    assert caught.value.total_repair_count == 0
    assert caught.value.decision_history == ()


def test_mismatched_request_rejected(
    generator,
    original_plan,
):
    generator._project_generator.generate.side_effect = make_failure(
        original_plan,
        request="Different request.",
    )

    with pytest.raises(AutonomousProjectGenerationError) as caught:
        generate(generator, original_plan)

    assert caught.value.total_repair_count == 0

    generator._plan_repair_service.repair.assert_not_called()


def test_mismatched_plan_rejected(
    generator,
    original_plan,
    revised_plan,
):
    generator._project_generator.generate.side_effect = make_failure(revised_plan)

    with pytest.raises(AutonomousProjectGenerationError) as caught:
        generate(generator, original_plan)

    assert caught.value.total_repair_count == 0


def test_plan_repair_failure_consumes_budget(
    generator,
    original_plan,
):
    generator._project_generator.generate.side_effect = make_failure(original_plan)

    generator._plan_repair_service.repair.side_effect = ProjectPlanRepairError("Repair failed.")

    with pytest.raises(AutonomousProjectGenerationError) as caught:
        generate(generator, original_plan)

    assert caught.value.repair_count == 0
    assert caught.value.total_repair_count == 1

    assert caught.value.repair_budget.plan_repairs_used == 1


def test_repeated_plan_rejected(
    generator,
    original_plan,
):
    generator._project_generator.generate.side_effect = make_failure(original_plan)

    generator._plan_repair_service.repair.return_value = make_repair_result(original_plan)

    with pytest.raises(
        AutonomousProjectGenerationError,
        match="previously attempted plan",
    ):
        generate(generator, original_plan)


def test_independent_runs_reset_budget(
    generator,
    original_plan,
):
    failure = make_failure(
        original_plan,
        feedback=NAME_FEEDBACK,
    )

    def generate_project(**kwargs):
        assert kwargs["recovery_decider"](failure.failure_context)

        return make_recovered_project(original_plan)

    generator._project_generator.generate.side_effect = generate_project

    first = generate(
        generator,
        original_plan,
    )

    second = generate(
        generator,
        original_plan,
    )

    assert first.is_complete
    assert second.is_complete

    assert first.local_repair_count == 1
    assert second.local_repair_count == 1

    assert first.total_repair_count == 1
    assert second.total_repair_count == 1


def test_incomplete_project_rejected(
    generator,
    original_plan,
):
    project = make_project(original_plan)

    project.files.pop(original_plan.entrypoint)

    generator._project_generator.generate.return_value = project

    with pytest.raises(
        AutonomousProjectGenerationError,
        match="incomplete project",
    ):
        generate(generator, original_plan)


def test_inconsistent_recovery_statistics_rejected(
    generator,
    original_plan,
):
    failure = make_failure(
        original_plan,
        feedback=NAME_FEEDBACK,
    )

    def generate_project(**kwargs):
        assert kwargs["recovery_decider"](failure.failure_context)

        # A recovery was authorized, but the project
        # incorrectly reports no successful recovery.
        return make_project(original_plan)

    generator._project_generator.generate.side_effect = generate_project

    with pytest.raises(
        AutonomousProjectGenerationError,
        match="incomplete project",
    ):
        generate(generator, original_plan)


def test_unexpected_exception_propagates(
    generator,
    original_plan,
):
    generator._project_generator.generate.side_effect = RuntimeError("Unexpected internal error.")

    with pytest.raises(
        RuntimeError,
        match="Unexpected internal error",
    ):
        generate(generator, original_plan)

    generator._plan_repair_service.repair.assert_not_called()
