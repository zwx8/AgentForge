from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from backend.app.agents.generator.generation_failure import (
    FileGenerationFailure,
    GenerationAttemptFailure,
    GenerationFailureKind,
    ProjectGenerationFailureContext,
)
from backend.app.agents.generator.project_code_generator import (
    FileGenerationRecord,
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

REQUEST = "Build an Agent that converts text to uppercase."

VALID_LOGIC = "def run(user_input: str) -> str:\n    return user_input.upper()\n"

INVALID_LOGIC = "def run(user_input: str) -> str:\n    return undefined_value\n"

SYNTAX_ERROR = "def run(user_input: str) -> str:\n    return (\n"

VALID_MAIN = (
    "from custom_logic import run\n"
    "\n"
    "def main():\n"
    "    print(run(input()))\n"
    "\n"
    "if __name__ == '__main__':\n"
    "    main()\n"
)

VALID_TEST = "from custom_logic import run\n\ndef test_run():\n    assert run('hello') == 'HELLO'\n"

SOURCES = {
    "custom_logic.py": VALID_LOGIC,
    "main.py": VALID_MAIN,
    "tests/test_custom_logic.py": VALID_TEST,
    "README.md": "# Custom Agent\n\nRun main.py.",
}


def response(path, content):
    return {
        "path": path,
        "content": content,
    }


@pytest.fixture
def project_plan(model_project_plan):
    return ProjectPlan.model_validate(model_project_plan)


def make_responses(
    project_plan,
    *,
    failed_path=None,
    failures=(),
    recover=True,
):
    from backend.app.agents.generator.project_dependency_graph import (
        ProjectDependencyGraph,
    )

    graph = ProjectDependencyGraph(project_plan)

    responses = []

    for path in graph.generation_order:
        if path == failed_path:
            responses.extend(response(path, source) for source in failures)

            if not recover:
                break

        responses.append(response(path, SOURCES[path]))

    return responses


def generate(
    client,
    project_plan,
    development_plan,
    agent_spec,
    *,
    recovery_decider=None,
    max_attempts=1,
):
    generator = ProjectCodeGenerator(
        client,
        max_attempts_per_file=max_attempts,
    )

    return generator.generate(
        request=REQUEST,
        development_plan=development_plan,
        agent_spec=agent_spec,
        project_plan=project_plan,
        recovery_decider=recovery_decider,
    )


def make_failure(
    project_plan,
    *,
    kind=GenerationFailureKind.CONTENT_VALIDATION,
    candidate=INVALID_LOGIC,
    path="custom_logic.py",
):
    attempt = GenerationAttemptFailure.create(
        attempt=1,
        kind=kind,
        feedback="Example validation failure.",
        candidate_source=candidate,
    )

    file_failure = FileGenerationFailure.create(
        path=path,
        failures=[attempt],
    )

    return ProjectGenerationFailureContext.create(
        request=REQUEST,
        project_plan=project_plan,
        failed_path=path,
        completed_files={},
        kind=kind,
        feedback=attempt.feedback,
        file_failure=file_failure,
    )


def test_record_defaults():
    record = FileGenerationRecord(
        path="main.py",
        size_bytes=100,
        attempts=1,
        elapsed_seconds=0.1,
    )

    assert record.recovery_count == 0
    assert not record.was_recovered


def test_record_recovery_statistics():
    record = FileGenerationRecord(
        path="main.py",
        size_bytes=100,
        attempts=5,
        elapsed_seconds=0.1,
        recovery_count=1,
    )

    assert record.was_recovered
    assert record.retry_count == 4


def test_record_is_immutable():
    record = FileGenerationRecord(
        path="main.py",
        size_bytes=100,
        attempts=1,
        elapsed_seconds=0.1,
    )

    with pytest.raises(FrozenInstanceError):
        record.recovery_count = 1


def test_complete_candidate_is_recoverable(
    project_plan,
):
    failure = make_failure(project_plan)

    assert ProjectCodeGenerator._can_recover_locally(failure)


def test_missing_candidate_is_not_recoverable(
    project_plan,
):
    failure = make_failure(
        project_plan,
        candidate=None,
    )

    assert not ProjectCodeGenerator._can_recover_locally(failure)


def test_empty_candidate_is_not_recoverable(
    project_plan,
):
    failure = make_failure(
        project_plan,
        candidate="",
    )

    assert not ProjectCodeGenerator._can_recover_locally(failure)


def test_truncated_candidate_is_not_recoverable(
    project_plan,
):
    failure = make_failure(
        project_plan,
        candidate="x" * (32 * 1024),
    )

    assert failure.file_failure is not None

    assert failure.file_failure.last_failure.candidate_truncated

    assert not ProjectCodeGenerator._can_recover_locally(failure)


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
def test_non_content_failure_is_not_recoverable(
    project_plan,
    kind,
):
    failure = make_failure(
        project_plan,
        kind=kind,
        candidate=None,
    )

    assert not ProjectCodeGenerator._can_recover_locally(failure)


def test_invalid_failure_context():
    assert not ProjectCodeGenerator._can_recover_locally(None)


def test_default_generation_unchanged(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(make_responses(project_plan))

    result = generate(
        client,
        project_plan,
        development_plan,
        agent_spec,
    )

    assert result.is_complete
    assert result.total_recoveries == 0
    assert result.recovered_files == ()
    assert not result.was_recovered

    assert len(client.calls) == project_plan.file_count


def test_recovery_decider_not_called_on_success(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(make_responses(project_plan))

    def decide(failure):
        pytest.fail("Unexpected recovery decision.")

    result = generate(
        client,
        project_plan,
        development_plan,
        agent_spec,
        recovery_decider=decide,
    )

    assert result.is_complete


def test_invalid_recovery_decider(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient([])

    with pytest.raises(TypeError):
        generate(
            client,
            project_plan,
            development_plan,
            agent_spec,
            recovery_decider="invalid",
        )

    assert not client.calls


def test_failure_without_recovery_decider(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        make_responses(
            project_plan,
            failed_path="custom_logic.py",
            failures=[INVALID_LOGIC],
            recover=False,
        )
    )

    with pytest.raises(ProjectGenerationError) as caught:
        generate(
            client,
            project_plan,
            development_plan,
            agent_spec,
        )

    assert caught.value.failed_path == "custom_logic.py"
    assert caught.value.failure_context is not None


def test_recovery_denied(
    project_plan,
    development_plan,
    agent_spec,
):
    decisions = []

    client = FakeLLMClient(
        make_responses(
            project_plan,
            failed_path="custom_logic.py",
            failures=[INVALID_LOGIC],
            recover=False,
        )
    )

    def decide(failure):
        decisions.append(failure)
        return False

    with pytest.raises(ProjectGenerationError):
        generate(
            client,
            project_plan,
            development_plan,
            agent_spec,
            recovery_decider=decide,
        )

    assert len(decisions) == 1

    assert decisions[0].failed_path == "custom_logic.py"


def test_invalid_decision_result(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        make_responses(
            project_plan,
            failed_path="custom_logic.py",
            failures=[INVALID_LOGIC],
            recover=False,
        )
    )

    with pytest.raises(ProjectGenerationError) as caught:
        generate(
            client,
            project_plan,
            development_plan,
            agent_spec,
            recovery_decider=lambda failure: 1,
        )

    assert isinstance(
        caught.value.__cause__,
        TypeError,
    )


def test_successful_local_recovery(
    project_plan,
    development_plan,
    agent_spec,
):
    decisions = []

    client = FakeLLMClient(
        make_responses(
            project_plan,
            failed_path="custom_logic.py",
            failures=[INVALID_LOGIC],
        )
    )

    def decide(failure):
        decisions.append(failure)
        return True

    result = generate(
        client,
        project_plan,
        development_plan,
        agent_spec,
        recovery_decider=decide,
    )

    assert result.is_complete
    assert result.was_recovered
    assert result.total_recoveries == 1

    assert result.recovered_files == ("custom_logic.py",)

    assert result.files["custom_logic.py"] == VALID_LOGIC

    assert len(decisions) == 1

    assert len(client.calls) == project_plan.file_count + 1


def test_syntax_error_recovery(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        make_responses(
            project_plan,
            failed_path="custom_logic.py",
            failures=[SYNTAX_ERROR],
        )
    )

    result = generate(
        client,
        project_plan,
        development_plan,
        agent_spec,
        recovery_decider=lambda failure: True,
    )

    assert result.is_complete
    assert result.total_recoveries == 1


def test_recovery_preserves_accepted_files(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        make_responses(
            project_plan,
            failed_path="main.py",
            failures=["def main(:\n"],
        )
    )

    observed_failures = []

    def decide(failure):
        observed_failures.append(failure)
        return True

    result = generate(
        client,
        project_plan,
        development_plan,
        agent_spec,
        recovery_decider=decide,
    )

    assert result.is_complete

    assert result.files["custom_logic.py"] == VALID_LOGIC

    assert "custom_logic.py" in observed_failures[0].completed_files

    assert len(client.calls) == project_plan.file_count + 1

    assert result.recovered_files == ("main.py",)


def test_recovery_attempts_are_accumulated(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        make_responses(
            project_plan,
            failed_path="custom_logic.py",
            failures=[
                INVALID_LOGIC,
                INVALID_LOGIC,
                INVALID_LOGIC,
            ],
        )
    )

    result = generate(
        client,
        project_plan,
        development_plan,
        agent_spec,
        max_attempts=3,
        recovery_decider=lambda failure: True,
    )

    record = next(item for item in result.records if item.path == "custom_logic.py")

    assert record.attempts == 4
    assert record.retry_count == 3
    assert record.recovery_count == 1

    assert result.total_attempts == project_plan.file_count + 3


def test_recovery_failure_preserves_latest_evidence(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        make_responses(
            project_plan,
            failed_path="custom_logic.py",
            failures=[
                INVALID_LOGIC,
                SYNTAX_ERROR,
            ],
            recover=False,
        )
    )

    with pytest.raises(ProjectGenerationError) as caught:
        generate(
            client,
            project_plan,
            development_plan,
            agent_spec,
            recovery_decider=lambda failure: True,
        )

    failure = caught.value.failure_context

    assert failure is not None
    assert failure.file_failure is not None

    assert failure.file_failure.last_failure.candidate_source == SYNTAX_ERROR

    assert "syntax" in failure.feedback.lower()


def test_model_request_failure_does_not_recover(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient([RuntimeError("Model unavailable.")])

    def decide(failure):
        pytest.fail("Model failure must not recover locally.")

    with pytest.raises(ProjectGenerationError) as caught:
        generate(
            client,
            project_plan,
            development_plan,
            agent_spec,
            recovery_decider=decide,
        )

    assert caught.value.failure_context is not None

    assert caught.value.failure_context.kind == GenerationFailureKind.MODEL_REQUEST

    # Independent siblings may still be attempted after the model failure.
    assert len(client.calls) >= 1


def test_invalid_response_does_not_recover(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient([{"unexpected": "response"}])

    def decide(failure):
        pytest.fail("Invalid response must not recover locally.")

    with pytest.raises(ProjectGenerationError) as caught:
        generate(
            client,
            project_plan,
            development_plan,
            agent_spec,
            recovery_decider=decide,
        )

    assert caught.value.failure_context is not None

    assert caught.value.failure_context.kind == GenerationFailureKind.INVALID_RESPONSE


def test_recovery_decider_exception(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        make_responses(
            project_plan,
            failed_path="custom_logic.py",
            failures=[INVALID_LOGIC],
            recover=False,
        )
    )

    def decide(failure):
        raise RuntimeError("Decision engine failed.")

    with pytest.raises(ProjectGenerationError) as caught:
        generate(
            client,
            project_plan,
            development_plan,
            agent_spec,
            recovery_decider=decide,
        )

    assert isinstance(
        caught.value.__cause__,
        RuntimeError,
    )


def test_only_one_extra_recovery_per_file(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        make_responses(
            project_plan,
            failed_path="custom_logic.py",
            failures=[
                INVALID_LOGIC,
                INVALID_LOGIC,
            ],
            recover=False,
        )
    )

    decisions = []

    def decide(failure):
        decisions.append(failure)
        return True

    with pytest.raises(ProjectGenerationError):
        generate(
            client,
            project_plan,
            development_plan,
            agent_spec,
            recovery_decider=decide,
        )

    assert len(decisions) == 1


def test_recovered_project_integrity(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        make_responses(
            project_plan,
            failed_path="custom_logic.py",
            failures=[INVALID_LOGIC],
        )
    )

    result = generate(
        client,
        project_plan,
        development_plan,
        agent_spec,
        recovery_decider=lambda failure: True,
    )

    assert result.is_complete

    assert set(result.files) == {file.path for file in project_plan.files}

    assert tuple(result.files) == result.generation_order

    assert tuple(record.path for record in result.records) == result.generation_order

    assert result.total_bytes == sum(
        len(content.encode("utf-8")) for content in result.files.values()
    )


def test_multiple_files_can_recover(
    project_plan,
    development_plan,
    agent_spec,
):
    from backend.app.agents.generator.project_dependency_graph import (
        ProjectDependencyGraph,
    )

    responses = []

    for path in ProjectDependencyGraph(project_plan).generation_order:
        if path in {"custom_logic.py", "main.py"}:
            responses.append(response(path, "def broken(:\n"))

        responses.append(response(path, SOURCES[path]))

    client = FakeLLMClient(responses)

    result = generate(
        client,
        project_plan,
        development_plan,
        agent_spec,
        recovery_decider=lambda failure: True,
    )

    assert result.is_complete
    assert result.total_recoveries == 2

    assert result.recovered_files == (
        "custom_logic.py",
        "main.py",
    )

    assert len(client.calls) == project_plan.file_count + 2
