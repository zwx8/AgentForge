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
    GenerationFailureKind,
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

UNDEFINED_SOURCE = "def run(user_input: str) -> str:\n    return missing_value.upper()\n"

REMOVED_IMPORT_SOURCE = "def run(user_input: str) -> str:\n    return np.array([user_input])[0]\n"

UNDECLARED_IMPORT_SOURCE = (
    "import numpy as np\n\ndef run(user_input: str) -> str:\n    return np.array([user_input])[0]\n"
)


@pytest.fixture
def context(
    agent_spec,
    development_plan,
    model_project_plan,
):
    project_plan = ProjectPlan.model_validate(deepcopy(model_project_plan))

    builder = CodeGenerationContextBuilder(
        request="Convert user input to uppercase.",
        development_plan=development_plan,
        agent_spec=agent_spec,
        project_plan=project_plan,
    )

    return builder.build(
        "custom_logic.py",
        {},
    )


def model_response(content):
    return {
        "path": "custom_logic.py",
        "content": content,
    }


def test_validator_rejects_undefined_name(context):
    validator = GeneratedFileValidator()

    result = validator.validate(
        context,
        UNDEFINED_SOURCE,
    )

    assert not result.passed

    assert any(issue.code == "UNDEFINED_NAME" for issue in result.issues)

    assert "missing_value" in result.to_feedback()


def test_validator_rejects_removed_import(context):
    validator = GeneratedFileValidator()

    result = validator.validate(
        context,
        REMOVED_IMPORT_SOURCE,
    )

    assert not result.passed

    assert any(issue.code == "UNDEFINED_NAME" for issue in result.issues)

    assert "'np'" in result.to_feedback()


def test_validator_rejects_undeclared_import(context):
    validator = GeneratedFileValidator()

    result = validator.validate(
        context,
        UNDECLARED_IMPORT_SOURCE,
    )

    assert not result.passed

    assert any(issue.code == "UNDECLARED_EXTERNAL_IMPORT" for issue in result.issues)


def test_validator_accepts_valid_source(context):
    validator = GeneratedFileValidator()

    result = validator.validate(
        context,
        VALID_SOURCE,
    )

    assert result.passed
    assert result.issue_count == 0


def test_undefined_name_triggers_model_repair(context):
    client = FakeLLMClient(
        [
            model_response(UNDEFINED_SOURCE),
            model_response(VALID_SOURCE),
        ]
    )

    generator = FileCodeGenerator(
        client,
        max_attempts=2,
        validator=GeneratedFileValidator(),
    )

    result = generator.generate(context)

    assert result.content == VALID_SOURCE
    assert result.attempts == 2
    assert len(client.calls) == 2


def test_removing_import_does_not_bypass_validation(context):
    client = FakeLLMClient(
        [
            model_response(UNDECLARED_IMPORT_SOURCE),
            model_response(REMOVED_IMPORT_SOURCE),
            model_response(VALID_SOURCE),
        ]
    )

    generator = FileCodeGenerator(
        client,
        max_attempts=3,
        validator=GeneratedFileValidator(),
    )

    result = generator.generate(context)

    assert result.content == VALID_SOURCE
    assert result.attempts == 3
    assert len(client.calls) == 3


def test_repeated_undefined_name_exhausts_budget(context):
    client = FakeLLMClient(
        [
            model_response(UNDEFINED_SOURCE),
            model_response(UNDEFINED_SOURCE),
        ]
    )

    generator = FileCodeGenerator(
        client,
        max_attempts=2,
        validator=GeneratedFileValidator(),
    )

    with pytest.raises(FileCodeGenerationError) as caught:
        generator.generate(context)

    assert len(client.calls) == 2

    failure = caught.value.failure

    assert failure is not None
    assert failure.attempt_count == 2

    assert failure.last_failure.kind == GenerationFailureKind.CONTENT_VALIDATION

    assert "UNDEFINED_NAME" in failure.last_failure.feedback

    assert "missing_value" in failure.last_failure.feedback


def test_failure_history_preserves_candidate(context):
    client = FakeLLMClient(
        [
            model_response(UNDEFINED_SOURCE),
        ]
    )

    generator = FileCodeGenerator(
        client,
        max_attempts=1,
        validator=GeneratedFileValidator(),
    )

    with pytest.raises(FileCodeGenerationError) as caught:
        generator.generate(context)

    failure = caught.value.failure

    assert failure is not None

    assert failure.last_failure.candidate_source == UNDEFINED_SOURCE

    assert not failure.last_failure.candidate_truncated


def test_existing_invalid_source_can_be_repaired(context):
    client = FakeLLMClient(
        [
            model_response(VALID_SOURCE),
        ]
    )

    generator = FileCodeGenerator(
        client,
        max_attempts=2,
        validator=GeneratedFileValidator(),
    )

    result = generator.repair(
        context,
        UNDEFINED_SOURCE,
    )

    assert result.content == VALID_SOURCE
    assert result.attempts == 1
    assert len(client.calls) == 1


def test_existing_valid_source_needs_no_model_call(context):
    client = FakeLLMClient([])

    generator = FileCodeGenerator(
        client,
        max_attempts=2,
        validator=GeneratedFileValidator(),
    )

    result = generator.repair(
        context,
        VALID_SOURCE,
    )

    assert result.content == VALID_SOURCE
    assert result.attempts == 0
    assert len(client.calls) == 0
