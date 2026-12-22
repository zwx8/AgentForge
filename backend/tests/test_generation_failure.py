from __future__ import annotations

import json
from copy import deepcopy

import pytest

from backend.app.agents.generator.code_generation_context import (
    CodeGenerationContextBuilder,
)
from backend.app.agents.generator.file_code_generator import (
    FileCodeGenerationError,
    FileCodeGenerator,
)
from backend.app.agents.generator.generated_file_validator import (
    GeneratedFileValidator,
)
from backend.app.agents.generator.generation_failure import (
    MAX_CANDIDATE_SOURCE_BYTES,
    MAX_COMPLETED_SOURCE_BYTES,
    MAX_FAILURE_FEEDBACK_LENGTH,
    FileGenerationFailure,
    GenerationAttemptFailure,
    GenerationFailureKind,
    ProjectGenerationFailureContext,
)
from backend.app.agents.generator.project_code_generator import (
    ProjectCodeGenerator,
    ProjectGenerationError,
)
from backend.app.schemas.project_plan import ProjectPlan
from backend.tests.test_project_planning_service import (
    FakeLLMClient,
)
from backend.tests.test_project_planning_service import (
    agent_spec as agent_spec,
)
from backend.tests.test_project_planning_service import (
    development_plan as development_plan,
)
from backend.tests.test_project_planning_service import (
    model_project_plan as model_project_plan,
)

VALID_SOURCE = "def run(user_input: str) -> str:\n    return user_input.upper()\n"

INVALID_SOURCE = (
    "class CustomAgent:\n    def run(self, user_input):\n        return user_input.upper()\n"
)


@pytest.fixture
def project_plan(model_project_plan):
    return ProjectPlan.model_validate(model_project_plan)


@pytest.fixture
def context(
    agent_spec,
    development_plan,
    project_plan,
):
    builder = CodeGenerationContextBuilder(
        request="Build an uppercase text Agent.",
        development_plan=development_plan,
        agent_spec=agent_spec,
        project_plan=project_plan,
    )

    return builder.build(
        "custom_logic.py",
        {},
    )


def make_attempt(
    attempt=1,
    source=INVALID_SOURCE,
    feedback="[MISSING_INTERFACE] run",
    kind=GenerationFailureKind.CONTENT_VALIDATION,
):
    return GenerationAttemptFailure.create(
        attempt=attempt,
        kind=kind,
        feedback=feedback,
        candidate_source=source,
    )


def make_file_failure(
    path="custom_logic.py",
):
    return FileGenerationFailure.create(
        path=path,
        failures=[make_attempt()],
    )


def make_project_failure(
    project_plan,
    **overrides,
):
    values = {
        "request": "Build a custom Agent.",
        "project_plan": project_plan,
        "failed_path": "main.py",
        "completed_files": {
            "custom_logic.py": VALID_SOURCE,
        },
        "kind": (GenerationFailureKind.CONTENT_VALIDATION),
        "feedback": "Invalid generated source.",
    }

    values.update(overrides)

    return ProjectGenerationFailureContext.create(**values)


def test_attempt_failure():
    record = make_attempt()

    assert record.attempt == 1

    assert record.candidate_source == (INVALID_SOURCE)

    assert record.candidate_truncated is False


def test_attempt_payload():
    payload = make_attempt().to_payload()

    assert payload["kind"] == ("content_validation")

    assert "MISSING_INTERFACE" in (payload["feedback"])


@pytest.mark.parametrize(
    "attempt",
    [0, -1, 4, True, "1"],
)
def test_invalid_attempt(attempt):
    with pytest.raises(ValueError):
        make_attempt(attempt=attempt)


def test_invalid_failure_kind():
    with pytest.raises(TypeError):
        make_attempt(kind="invalid")


def test_feedback_bounded():
    record = make_attempt(feedback="x" * 10_000)

    assert len(record.feedback) == (MAX_FAILURE_FEEDBACK_LENGTH)


def test_candidate_bounded():
    record = make_attempt(source="x" * (MAX_CANDIDATE_SOURCE_BYTES + 100))

    assert record.candidate_truncated

    assert len(record.candidate_source.encode("utf-8")) <= MAX_CANDIDATE_SOURCE_BYTES


def test_unicode_candidate_bounded():
    record = make_attempt(source="中文" * 10_000)

    assert record.candidate_truncated

    assert len(record.candidate_source.encode("utf-8")) <= MAX_CANDIDATE_SOURCE_BYTES


def test_missing_candidate():
    record = make_attempt(source=None)

    assert record.candidate_source is None

    assert record.candidate_truncated is False


def test_file_failure():
    failure = make_file_failure()

    assert failure.path == "custom_logic.py"

    assert failure.attempt_count == 1

    assert failure.latest_candidate == (INVALID_SOURCE)


def test_latest_candidate_preserved():
    failure = FileGenerationFailure.create(
        path="custom_logic.py",
        failures=[
            make_attempt(),
            make_attempt(
                attempt=2,
                source=None,
                kind=(GenerationFailureKind.INVALID_RESPONSE),
            ),
        ],
    )

    assert failure.attempt_count == 2

    assert failure.latest_candidate == (INVALID_SOURCE)

    assert failure.last_failure.kind == (GenerationFailureKind.INVALID_RESPONSE)


def test_empty_file_failure():
    with pytest.raises(ValueError):
        FileGenerationFailure.create(
            path="main.py",
            failures=[],
        )


def test_nonsequential_attempts():
    with pytest.raises(ValueError):
        FileGenerationFailure.create(
            path="main.py",
            failures=[
                make_attempt(attempt=2),
            ],
        )


def test_duplicate_attempts():
    with pytest.raises(ValueError):
        FileGenerationFailure.create(
            path="main.py",
            failures=[
                make_attempt(),
                make_attempt(),
            ],
        )


def test_invalid_failure_path():
    with pytest.raises(ValueError):
        make_file_failure("../main.py")


def test_project_failure(project_plan):
    failure = make_project_failure(project_plan)

    assert failure.failed_path == "main.py"

    assert failure.completed_file_count == 1

    assert failure.completed_files == ("custom_logic.py",)

    assert failure.completed_sources[0].source == VALID_SOURCE


def test_project_plan_snapshot(project_plan):
    failure = make_project_failure(project_plan)

    original = failure.project_plan.description

    project_plan.description = "Changed plan."

    assert failure.project_plan.description == (original)


def test_returned_plan_independent(project_plan):
    failure = make_project_failure(project_plan)

    plan = failure.project_plan

    plan.description = "Changed plan."

    assert failure.project_plan.description != ("Changed plan.")


def test_completed_files_snapshot(project_plan):
    files = {
        "custom_logic.py": VALID_SOURCE,
    }

    failure = make_project_failure(
        project_plan,
        completed_files=files,
    )

    files.clear()

    assert failure.completed_file_count == 1


def test_failed_file_not_completed(project_plan):
    with pytest.raises(ValueError):
        make_project_failure(
            project_plan,
            completed_files={
                "main.py": "print('hello')",
            },
        )


def test_unknown_failed_path(project_plan):
    with pytest.raises(ValueError):
        make_project_failure(
            project_plan,
            failed_path="unknown.py",
        )


def test_unknown_completed_path(project_plan):
    with pytest.raises(ValueError):
        make_project_failure(
            project_plan,
            completed_files={
                "unknown.py": VALID_SOURCE,
            },
        )


def test_invalid_completed_content(project_plan):
    with pytest.raises(TypeError):
        make_project_failure(
            project_plan,
            completed_files={
                "custom_logic.py": None,
            },
        )


def test_mismatched_file_failure(project_plan):
    with pytest.raises(ValueError):
        make_project_failure(
            project_plan,
            file_failure=make_file_failure(),
        )


def test_matching_file_failure(project_plan):
    failure = make_project_failure(
        project_plan,
        file_failure=make_file_failure("main.py"),
    )

    assert failure.file_failure.path == ("main.py")


def test_completed_source_bounded(project_plan):
    failure = make_project_failure(
        project_plan,
        completed_files={
            "custom_logic.py": "x" * (MAX_COMPLETED_SOURCE_BYTES + 100),
        },
    )

    snapshot = failure.completed_sources[0]

    assert snapshot.truncated

    assert len(snapshot.source.encode("utf-8")) <= MAX_COMPLETED_SOURCE_BYTES


def test_direct_dependency_prioritized(
    project_plan,
):
    failure = make_project_failure(
        project_plan,
        completed_files={
            "README.md": "Documentation",
            "custom_logic.py": VALID_SOURCE,
        },
    )

    assert failure.completed_sources[0].path == "custom_logic.py"


def test_omitted_source_paths(project_plan):
    failure = make_project_failure(
        project_plan,
        completed_files={
            "README.md": "Documentation",
            "custom_logic.py": ("x" * MAX_COMPLETED_SOURCE_BYTES),
        },
    )

    assert failure.omitted_source_paths == ("README.md",)

    assert failure.completed_file_count == 2


def test_payload_json_serializable(project_plan):
    failure = make_project_failure(
        project_plan,
        file_failure=make_file_failure("main.py"),
    )

    payload = failure.to_payload()

    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
    )

    assert json.loads(encoded) == payload


def test_payload_independent(project_plan):
    failure = make_project_failure(project_plan)

    payload = failure.to_payload()

    payload["completed_files"].clear()

    assert failure.completed_file_count == 1


def test_generation_error_compatibility():
    error = FileCodeGenerationError("Generation failed.")

    assert str(error) == "Generation failed."

    assert error.failure is None


def test_generator_records_failed_candidates(
    context,
):
    response = {
        "path": context.target_path,
        "content": INVALID_SOURCE,
    }

    client = FakeLLMClient(
        [
            deepcopy(response),
            deepcopy(response),
        ]
    )

    generator = FileCodeGenerator(
        client,
        max_attempts=2,
        validator=GeneratedFileValidator(),
    )

    with pytest.raises(FileCodeGenerationError) as exc_info:
        generator.generate(context)

    failure = exc_info.value.failure

    assert failure is not None

    assert failure.attempt_count == 2

    assert failure.path == context.target_path

    for record in failure.failures:
        assert record.kind == (GenerationFailureKind.CONTENT_VALIDATION)

        assert record.candidate_source == (INVALID_SOURCE)

        assert "MISSING_INTERFACE" in (record.feedback)


def test_generator_records_invalid_response(
    context,
):
    client = FakeLLMClient(
        [
            {"invalid": "response"},
        ]
    )

    generator = FileCodeGenerator(
        client,
        max_attempts=1,
        validator=GeneratedFileValidator(),
    )

    with pytest.raises(FileCodeGenerationError) as exc_info:
        generator.generate(context)

    failure = exc_info.value.failure

    assert failure.last_failure.kind == (GenerationFailureKind.INVALID_RESPONSE)

    assert failure.latest_candidate is None


def test_generator_records_model_failure(
    context,
):
    client = FakeLLMClient(
        [
            RuntimeError("Model unavailable."),
        ]
    )

    generator = FileCodeGenerator(
        client,
        max_attempts=3,
        validator=GeneratedFileValidator(),
    )

    with pytest.raises(FileCodeGenerationError) as exc_info:
        generator.generate(context)

    failure = exc_info.value.failure

    assert failure.attempt_count == 1

    assert failure.last_failure.kind == (GenerationFailureKind.MODEL_REQUEST)

    assert len(client.calls) == 1


def test_generator_preserves_previous_candidate(
    context,
):
    client = FakeLLMClient(
        [
            {
                "path": context.target_path,
                "content": INVALID_SOURCE,
            },
            {
                "invalid": "response",
            },
        ]
    )

    generator = FileCodeGenerator(
        client,
        max_attempts=2,
        validator=GeneratedFileValidator(),
    )

    with pytest.raises(FileCodeGenerationError) as exc_info:
        generator.generate(context)

    failure = exc_info.value.failure

    assert failure.attempt_count == 2

    assert failure.latest_candidate == (INVALID_SOURCE)


def test_successful_generation_unchanged(
    context,
):
    client = FakeLLMClient(
        [
            {
                "path": context.target_path,
                "content": VALID_SOURCE,
            },
        ]
    )

    generator = FileCodeGenerator(
        client,
        validator=GeneratedFileValidator(),
    )

    result = generator.generate(context)

    assert result.content == VALID_SOURCE

    assert result.attempts == 1


def test_project_generator_failure_context(
    agent_spec,
    development_plan,
    project_plan,
):
    client = FakeLLMClient(
        [
            {
                "path": "custom_logic.py",
                "content": INVALID_SOURCE,
            },
        ]
    )

    generator = ProjectCodeGenerator(
        client,
        max_attempts_per_file=1,
    )

    with pytest.raises(ProjectGenerationError) as exc_info:
        generator.generate(
            request="Build a custom Agent.",
            development_plan=development_plan,
            agent_spec=agent_spec,
            project_plan=project_plan,
        )

    failure = exc_info.value.failure_context

    assert failure is not None

    assert failure.failed_path == ("custom_logic.py")

    assert failure.request == ("Build a custom Agent.")

    assert failure.kind == (GenerationFailureKind.CONTENT_VALIDATION)

    assert failure.file_failure is not None

    assert failure.file_failure.latest_candidate == (INVALID_SOURCE)

    assert failure.completed_file_count == 0
