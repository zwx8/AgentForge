from __future__ import annotations

from copy import deepcopy
from unittest.mock import Mock

import pytest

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
    FileGenerationRecord,
    GeneratedProject,
    ProjectGenerationError,
)
from backend.app.agents.generator.project_plan_repair_service import (
    ProjectPlanRepairError,
    ProjectPlanRepairResult,
)
from backend.app.schemas.project_plan import ProjectPlan
from backend.tests.test_project_planning_service import (
    FakeLLMClient,
)
from backend.tests.test_project_planning_service import (
    model_project_plan as model_project_plan,
)

REQUEST = "Build a standalone custom Agent."

DEVELOPMENT_PLAN = {"goal": "Develop a custom Agent."}

AGENT_SPEC = {"name": "custom_agent"}


@pytest.fixture
def original_plan(model_project_plan):
    return ProjectPlan.model_validate(model_project_plan)


@pytest.fixture
def revised_plan(original_plan):
    return make_revised_plan(
        original_plan,
        "First architecture repair.",
    )


@pytest.fixture
def generator():
    return make_generator()


def make_generator(**options):
    generator = AutonomousProjectGenerator(
        FakeLLMClient([]),
        **options,
    )

    generator._project_generator = Mock()

    generator._plan_repair_service = Mock()

    return generator


def make_revised_plan(plan, description):
    payload = plan.model_dump(mode="json")

    payload["architecture_summary"] = description

    return ProjectPlan.model_validate(payload)


def make_project(plan):
    paths = tuple(file.path for file in plan.files)

    files = {path: "# Generated content\n" for path in paths}

    records = tuple(
        FileGenerationRecord(
            path=path,
            size_bytes=len(files[path].encode("utf-8")),
            attempts=1,
            elapsed_seconds=0.01,
        )
        for path in paths
    )

    return GeneratedProject(
        project_name=plan.project_name,
        entrypoint=plan.entrypoint,
        files=files,
        generation_order=paths,
        records=records,
        elapsed_seconds=0.1,
    )


def make_failure(
    plan,
    *,
    kind=GenerationFailureKind.CONTENT_VALIDATION,
    request=REQUEST,
    include_file_failure=True,
):
    failed_path = "custom_logic.py"

    attempt = GenerationAttemptFailure.create(
        attempt=1,
        kind=kind,
        feedback="Required public interface is missing.",
        candidate_source=("class CustomAgent:\n    def run(self, value):\n        return value\n"),
    )

    file_failure = (
        FileGenerationFailure.create(
            path=failed_path,
            failures=[attempt],
        )
        if include_file_failure
        else None
    )

    context = ProjectGenerationFailureContext.create(
        request=request,
        project_plan=plan,
        failed_path=failed_path,
        completed_files={"README.md": "# Custom Agent\n"},
        kind=kind,
        feedback=attempt.feedback,
        file_failure=file_failure,
    )

    return ProjectGenerationError(
        "Project generation failed.",
        failed_path=failed_path,
        completed_files=("README.md",),
        failure_context=context,
    )


def make_repair_result(plan):
    return ProjectPlanRepairResult(
        project_plan=plan.model_copy(deep=True),
        attempts=1,
        elapsed_seconds=0.1,
        added_files=(),
        removed_files=(),
        modified_files=(),
        added_dependencies=(),
        removed_dependencies=(),
        modified_dependencies=(),
    )


def generate(generator, plan):
    return generator.generate(
        request=REQUEST,
        development_plan=DEVELOPMENT_PLAN,
        agent_spec=AGENT_SPEC,
        project_plan=plan,
    )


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
    assert result.generation_rounds == 1
    assert result.repair_count == 0
    assert not result.was_repaired
    assert result.failure_history == ()

    generator._plan_repair_service.repair.assert_not_called()


def test_success_after_one_repair(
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
    assert result.was_repaired
    assert result.repair_count == 1
    assert result.generation_rounds == 2
    assert len(result.failure_history) == 1

    assert result.final_plan == revised_plan

    assert generator._project_generator.generate.call_count == 2


def test_success_after_two_repairs(
    generator,
    original_plan,
    revised_plan,
):
    final_plan = make_revised_plan(
        revised_plan,
        "Second architecture repair.",
    )

    generator._project_generator.generate.side_effect = [
        make_failure(original_plan),
        make_failure(revised_plan),
        make_project(final_plan),
    ]

    generator._plan_repair_service.repair.side_effect = [
        make_repair_result(revised_plan),
        make_repair_result(final_plan),
    ]

    result = generate(
        generator,
        original_plan,
    )

    assert result.is_complete
    assert result.generation_rounds == 3
    assert result.repair_count == 2
    assert result.final_plan == final_plan
    assert len(result.failure_history) == 2


def test_revised_plan_used_for_regeneration(
    generator,
    original_plan,
    revised_plan,
):
    generator._project_generator.generate.side_effect = [
        make_failure(original_plan),
        make_project(revised_plan),
    ]

    generator._plan_repair_service.repair.return_value = make_repair_result(revised_plan)

    generate(
        generator,
        original_plan,
    )

    calls = generator._project_generator.generate.call_args_list

    assert calls[0].kwargs["project_plan"] == original_plan
    assert calls[1].kwargs["project_plan"] == revised_plan


def test_repair_receives_failure_evidence(
    generator,
    original_plan,
    revised_plan,
):
    generator._project_generator.generate.side_effect = [
        make_failure(original_plan),
        make_project(revised_plan),
    ]

    generator._plan_repair_service.repair.return_value = make_repair_result(revised_plan)

    generate(
        generator,
        original_plan,
    )

    arguments = generator._plan_repair_service.repair.call_args.kwargs

    evidence = arguments["failure_evidence"]

    assert arguments["request"] == REQUEST

    assert evidence["failed_path"] == "custom_logic.py"

    assert evidence["failure_kind"] == "content_validation"

    assert evidence["generation_round"] == 1

    assert evidence["file_failure"]["failures"][0]["candidate_source"]

    assert evidence["completed_sources"]

    assert "project_plan" not in evidence
    assert "user_request" not in evidence


def test_previous_failure_history(
    generator,
    original_plan,
    revised_plan,
):
    final_plan = make_revised_plan(
        revised_plan,
        "Second repair.",
    )

    generator._project_generator.generate.side_effect = [
        make_failure(original_plan),
        make_failure(revised_plan),
        make_project(final_plan),
    ]

    generator._plan_repair_service.repair.side_effect = [
        make_repair_result(revised_plan),
        make_repair_result(final_plan),
    ]

    generate(
        generator,
        original_plan,
    )

    calls = generator._plan_repair_service.repair.call_args_list

    evidence = calls[1].kwargs["failure_evidence"]

    assert evidence["generation_round"] == 2

    assert len(evidence["previous_failures"]) == 1

    assert evidence["previous_failures"][0]["generation_round"] == 1


def test_original_inputs_preserved(
    generator,
    original_plan,
    revised_plan,
):
    original_snapshot = original_plan.model_dump(mode="json")

    development_snapshot = deepcopy(DEVELOPMENT_PLAN)

    agent_snapshot = deepcopy(AGENT_SPEC)

    generator._project_generator.generate.side_effect = [
        make_failure(original_plan),
        make_project(revised_plan),
    ]

    generator._plan_repair_service.repair.return_value = make_repair_result(revised_plan)

    result = generate(
        generator,
        original_plan,
    )

    assert original_plan.model_dump(mode="json") == original_snapshot

    assert DEVELOPMENT_PLAN == development_snapshot

    assert AGENT_SPEC == agent_snapshot

    assert result.original_plan == original_plan

    assert result.original_plan is not original_plan


def test_zero_repair_budget(original_plan):
    generator = make_generator(max_plan_repairs=0)

    generator._project_generator.generate.side_effect = make_failure(original_plan)

    with pytest.raises(
        AutonomousProjectGenerationError,
        match="budget exhausted",
    ) as error:
        generate(
            generator,
            original_plan,
        )

    assert error.value.generation_rounds == 1
    assert error.value.repair_count == 0

    generator._plan_repair_service.repair.assert_not_called()


def test_repair_budget_exhausted(
    original_plan,
    revised_plan,
):
    generator = make_generator(max_plan_repairs=1)

    generator._project_generator.generate.side_effect = [
        make_failure(original_plan),
        make_failure(revised_plan),
    ]

    generator._plan_repair_service.repair.return_value = make_repair_result(revised_plan)

    with pytest.raises(
        AutonomousProjectGenerationError,
        match="budget exhausted",
    ) as error:
        generate(
            generator,
            original_plan,
        )

    assert error.value.generation_rounds == 2
    assert error.value.repair_count == 1
    assert len(error.value.failure_history) == 2
    assert error.value.final_plan == revised_plan
    assert error.value.last_failure is not None


@pytest.mark.parametrize(
    "kind",
    [
        GenerationFailureKind.MODEL_REQUEST,
        GenerationFailureKind.INVALID_RESPONSE,
        GenerationFailureKind.CONTEXT_BUILD,
        GenerationFailureKind.PROJECT_INTEGRITY,
        GenerationFailureKind.UNKNOWN,
    ],
)
def test_nonrepairable_failure(
    generator,
    original_plan,
    kind,
):
    generator._project_generator.generate.side_effect = make_failure(
        original_plan,
        kind=kind,
    )

    with pytest.raises(
        AutonomousProjectGenerationError,
        match="non-repairable",
    ):
        generate(
            generator,
            original_plan,
        )

    generator._plan_repair_service.repair.assert_not_called()


def test_missing_failure_context(
    generator,
    original_plan,
):
    generator._project_generator.generate.side_effect = ProjectGenerationError(
        "Failure without context."
    )

    with pytest.raises(
        AutonomousProjectGenerationError,
        match="non-repairable",
    ) as error:
        generate(
            generator,
            original_plan,
        )

    assert error.value.failure_history == ()
    assert error.value.last_failure is None

    generator._plan_repair_service.repair.assert_not_called()


def test_missing_file_failure(
    generator,
    original_plan,
):
    generator._project_generator.generate.side_effect = make_failure(
        original_plan,
        include_file_failure=False,
    )

    with pytest.raises(
        AutonomousProjectGenerationError,
        match="non-repairable",
    ):
        generate(
            generator,
            original_plan,
        )

    generator._plan_repair_service.repair.assert_not_called()


def test_mismatched_request(
    generator,
    original_plan,
):
    generator._project_generator.generate.side_effect = make_failure(
        original_plan,
        request="Different user request.",
    )

    with pytest.raises(
        AutonomousProjectGenerationError,
        match="non-repairable",
    ):
        generate(
            generator,
            original_plan,
        )

    generator._plan_repair_service.repair.assert_not_called()


def test_mismatched_failure_plan(
    generator,
    original_plan,
    revised_plan,
):
    generator._project_generator.generate.side_effect = make_failure(revised_plan)

    with pytest.raises(
        AutonomousProjectGenerationError,
        match="non-repairable",
    ):
        generate(
            generator,
            original_plan,
        )

    generator._plan_repair_service.repair.assert_not_called()


def test_plan_repair_failure(
    generator,
    original_plan,
):
    generator._project_generator.generate.side_effect = make_failure(original_plan)

    generator._plan_repair_service.repair.side_effect = ProjectPlanRepairError("Repair failed.")

    with pytest.raises(
        AutonomousProjectGenerationError,
        match="plan repair failed",
    ) as error:
        generate(
            generator,
            original_plan,
        )

    assert error.value.generation_rounds == 1
    assert error.value.repair_count == 0
    assert len(error.value.failure_history) == 1

    assert isinstance(
        error.value.__cause__,
        ProjectPlanRepairError,
    )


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
        generate(
            generator,
            original_plan,
        )

    assert generator._project_generator.generate.call_count == 1


def test_plan_cycle_rejected(
    generator,
    original_plan,
    revised_plan,
):
    generator._project_generator.generate.side_effect = [
        make_failure(original_plan),
        make_failure(revised_plan),
    ]

    generator._plan_repair_service.repair.side_effect = [
        make_repair_result(revised_plan),
        make_repair_result(original_plan),
    ]

    with pytest.raises(
        AutonomousProjectGenerationError,
        match="previously attempted plan",
    ) as error:
        generate(
            generator,
            original_plan,
        )

    assert error.value.generation_rounds == 2
    assert error.value.repair_count == 1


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
        generate(
            generator,
            original_plan,
        )


def test_unexpected_exception_not_repaired(
    generator,
    original_plan,
):
    generator._project_generator.generate.side_effect = RuntimeError("Unexpected internal error.")

    with pytest.raises(
        RuntimeError,
        match="Unexpected internal error",
    ):
        generate(
            generator,
            original_plan,
        )

    generator._plan_repair_service.repair.assert_not_called()


def test_result_statistics(
    generator,
    original_plan,
):
    project = make_project(original_plan)

    generator._project_generator.generate.return_value = project

    result = generate(
        generator,
        original_plan,
    )

    assert result.file_count == project.file_count
    assert result.total_bytes == project.total_bytes
    assert result.elapsed_seconds >= 0


def test_independent_generation_runs(
    generator,
    original_plan,
    revised_plan,
):
    generator._project_generator.generate.side_effect = [
        make_failure(original_plan),
        make_project(revised_plan),
        make_project(original_plan),
    ]

    generator._plan_repair_service.repair.return_value = make_repair_result(revised_plan)

    first = generate(
        generator,
        original_plan,
    )

    second = generate(
        generator,
        original_plan,
    )

    assert first.repair_count == 1
    assert second.repair_count == 0
    assert second.failure_history == ()
    assert second.generation_rounds == 1


@pytest.mark.parametrize(
    "value",
    [-1, 4, True, 1.5, None],
)
def test_invalid_repair_budget(value):
    with pytest.raises(ValueError):
        AutonomousProjectGenerator(
            FakeLLMClient([]),
            max_plan_repairs=value,
        )


@pytest.mark.parametrize(
    "value",
    [0, 1, 2, 3],
)
def test_generation_round_limit(value):
    generator = AutonomousProjectGenerator(
        FakeLLMClient([]),
        max_plan_repairs=value,
    )

    assert generator.max_plan_repairs == value

    assert generator.max_generation_rounds == value + 1


@pytest.mark.parametrize(
    "invalid_request",
    ["", "   ", "x" * 20_001],
)
def test_invalid_request(
    generator,
    original_plan,
    invalid_request,
):
    with pytest.raises(ValueError):
        generator.generate(
            request=invalid_request,
            development_plan=DEVELOPMENT_PLAN,
            agent_spec=AGENT_SPEC,
            project_plan=original_plan,
        )

    generator._project_generator.generate.assert_not_called()


def test_invalid_project_plan(generator):
    with pytest.raises(TypeError):
        generate(
            generator,
            {},
        )


def test_result_plan_independence(
    generator,
    original_plan,
):
    generator._project_generator.generate.return_value = make_project(original_plan)

    result = generate(
        generator,
        original_plan,
    )

    result.final_plan.description = "Modified result description."

    assert original_plan.description != result.final_plan.description

    assert result.original_plan.description != result.final_plan.description
