from __future__ import annotations

import json
from copy import deepcopy

import pytest

from backend.app.agents.generator.code_generation_context import (
    MAX_FILE_BYTES,
    CodeGenerationContextBuilder,
)
from backend.app.agents.generator.file_code_generator import (
    MAX_PREVIOUS_CONTENT_BYTES,
    FileCodeGenerationError,
    FileCodeGenerator,
    GeneratedContentError,
)
from backend.app.agents.generator.generated_file_validator import (
    GeneratedFileValidator,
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

INVALID_IMPORT_SOURCE = "import main\n\n" + VALID_SOURCE

INVALID_SIGNATURE_SOURCE = "def run(value):\n    return value.upper()\n"

PLACEHOLDER_SOURCE = "def run(user_input):\n    pass\n"

MISSING_INTERFACE_SOURCE = "def other():\n    return 'result'\n"


@pytest.fixture
def builder(
    agent_spec,
    development_plan,
    model_project_plan,
):
    return CodeGenerationContextBuilder(
        request=("Build an Agent that converts user input to uppercase."),
        development_plan=development_plan,
        agent_spec=agent_spec,
        project_plan=ProjectPlan.model_validate(model_project_plan),
    )


@pytest.fixture
def context(builder):
    return builder.build(
        "custom_logic.py",
        {},
    )


@pytest.fixture
def validator():
    return GeneratedFileValidator()


def response(content):
    return {
        "path": "custom_logic.py",
        "content": content,
    }


def call_payload(client, index=0):
    return json.loads(client.calls[index]["messages"][1]["content"])


def test_advanced_validation_enabled(validator):
    generator = FileCodeGenerator(
        FakeLLMClient([]),
        validator=validator,
    )

    assert generator.advanced_validation_enabled


def test_advanced_validation_disabled_by_default():
    generator = FileCodeGenerator(FakeLLMClient([]))

    assert not generator.advanced_validation_enabled


def test_invalid_validator_rejected():
    with pytest.raises(TypeError):
        FileCodeGenerator(
            FakeLLMClient([]),
            validator=object(),
        )


def test_valid_generation(
    context,
    validator,
):
    client = FakeLLMClient([response(VALID_SOURCE)])

    generator = FileCodeGenerator(
        client,
        validator=validator,
    )

    result = generator.generate(context)

    assert result.content == VALID_SOURCE
    assert result.attempts == 1
    assert len(client.calls) == 1


@pytest.mark.parametrize(
    ("invalid_source", "expected_issue"),
    [
        (
            INVALID_IMPORT_SOURCE,
            "UNDECLARED_LOCAL_IMPORT",
        ),
        (
            INVALID_SIGNATURE_SOURCE,
            "SIGNATURE_MISMATCH",
        ),
        (
            PLACEHOLDER_SOURCE,
            "PLACEHOLDER_IMPLEMENTATION",
        ),
        (
            MISSING_INTERFACE_SOURCE,
            "MISSING_INTERFACE",
        ),
        (
            "import imaginary_package\n" + VALID_SOURCE,
            "UNDECLARED_EXTERNAL_IMPORT",
        ),
        (
            "import backend.app.schemas\n" + VALID_SOURCE,
            "PLATFORM_IMPORT",
        ),
    ],
)
def test_generation_repairs_advanced_validation_errors(
    context,
    validator,
    invalid_source,
    expected_issue,
):
    client = FakeLLMClient(
        [
            response(invalid_source),
            response(VALID_SOURCE),
        ]
    )

    generator = FileCodeGenerator(
        client,
        validator=validator,
    )

    result = generator.generate(context)

    assert result.attempts == 2
    assert result.content == VALID_SOURCE

    payload = call_payload(client, 1)

    assert expected_issue in (payload["previous_validation_feedback"])

    assert payload["previous_file_content"] == invalid_source


def test_existing_valid_file_needs_no_model(
    context,
    validator,
):
    client = FakeLLMClient([])

    generator = FileCodeGenerator(
        client,
        validator=validator,
    )

    result = generator.repair(
        context,
        VALID_SOURCE,
    )

    assert result.content == VALID_SOURCE
    assert result.attempts == 0
    assert len(client.calls) == 0


def test_repair_existing_file(
    context,
    validator,
):
    client = FakeLLMClient([response(VALID_SOURCE)])

    generator = FileCodeGenerator(
        client,
        validator=validator,
    )

    result = generator.repair(
        context,
        INVALID_IMPORT_SOURCE,
    )

    assert result.content == VALID_SOURCE
    assert result.attempts == 1

    payload = call_payload(client)

    assert payload["previous_file_content"] == INVALID_IMPORT_SOURCE

    assert "UNDECLARED_LOCAL_IMPORT" in (payload["previous_validation_feedback"])


def test_repair_preserves_original_request(
    context,
    validator,
):
    client = FakeLLMClient([response(VALID_SOURCE)])

    generator = FileCodeGenerator(
        client,
        validator=validator,
    )

    generator.repair(
        context,
        INVALID_IMPORT_SOURCE,
    )

    payload = call_payload(client)

    assert payload["user_request"] == context.request

    assert payload["project_plan"]
    assert payload["target_file"]["interfaces"]


def test_repair_without_validator_rejected(context):
    client = FakeLLMClient([])

    generator = FileCodeGenerator(client)

    with pytest.raises(
        FileCodeGenerationError,
        match="requires an enabled",
    ):
        generator.repair(
            context,
            INVALID_IMPORT_SOURCE,
        )

    assert len(client.calls) == 0


def test_repair_syntax_error(
    context,
    validator,
):
    client = FakeLLMClient([response(VALID_SOURCE)])

    generator = FileCodeGenerator(
        client,
        validator=validator,
    )

    result = generator.repair(
        context,
        "def broken(",
    )

    assert result.content == VALID_SOURCE

    payload = call_payload(client)

    assert "Invalid Python syntax" in (payload["previous_validation_feedback"])


def test_repair_revalidates_all_checks(
    context,
    validator,
):
    client = FakeLLMClient(
        [
            response(INVALID_SIGNATURE_SOURCE),
            response(VALID_SOURCE),
        ]
    )

    generator = FileCodeGenerator(
        client,
        validator=validator,
    )

    result = generator.repair(
        context,
        INVALID_IMPORT_SOURCE,
    )

    assert result.attempts == 2

    payload = call_payload(client, 1)

    assert "SIGNATURE_MISMATCH" in (payload["previous_validation_feedback"])

    assert payload["previous_file_content"] == INVALID_SIGNATURE_SOURCE


def test_repair_exhausted(
    context,
    validator,
):
    client = FakeLLMClient(
        [
            response(INVALID_IMPORT_SOURCE),
            response(INVALID_IMPORT_SOURCE),
        ]
    )

    generator = FileCodeGenerator(
        client,
        validator=validator,
        max_attempts=2,
    )

    with pytest.raises(
        FileCodeGenerationError,
        match="after 2 attempt",
    ) as exc:
        generator.repair(
            context,
            INVALID_IMPORT_SOURCE,
        )

    assert len(client.calls) == 2

    assert isinstance(
        exc.value.__cause__,
        GeneratedContentError,
    )


def test_invalid_generated_file_not_delivered(
    context,
    validator,
):
    client = FakeLLMClient([response(PLACEHOLDER_SOURCE)])

    generator = FileCodeGenerator(
        client,
        validator=validator,
        max_attempts=1,
    )

    with pytest.raises(FileCodeGenerationError):
        generator.generate(context)


def test_repair_keeps_source_after_invalid_response(
    context,
    validator,
):
    client = FakeLLMClient(
        [
            {"unexpected": "invalid"},
            response(VALID_SOURCE),
        ]
    )

    generator = FileCodeGenerator(
        client,
        validator=validator,
    )

    result = generator.repair(
        context,
        INVALID_IMPORT_SOURCE,
    )

    assert result.attempts == 2

    payload = call_payload(client, 1)

    assert payload["previous_file_content"] == INVALID_IMPORT_SOURCE

    assert "exactly two fields" in (payload["previous_validation_feedback"])


def test_repair_rejects_wrong_target_path(
    context,
    validator,
):
    client = FakeLLMClient(
        [
            {
                "path": "unexpected.py",
                "content": VALID_SOURCE,
            },
            response(VALID_SOURCE),
        ]
    )

    generator = FileCodeGenerator(
        client,
        validator=validator,
    )

    result = generator.repair(
        context,
        INVALID_IMPORT_SOURCE,
    )

    assert result.path == context.target_path
    assert result.attempts == 2


def test_model_request_error_stops_repair(
    context,
    validator,
):
    error = RuntimeError("Model context exceeded.")

    client = FakeLLMClient([error])

    generator = FileCodeGenerator(
        client,
        validator=validator,
        max_attempts=3,
    )

    with pytest.raises(FileCodeGenerationError) as exc:
        generator.repair(
            context,
            INVALID_IMPORT_SOURCE,
        )

    assert exc.value.__cause__ is error
    assert len(client.calls) == 1


def test_oversized_existing_file_rejected(
    context,
    validator,
):
    client = FakeLLMClient([])

    generator = FileCodeGenerator(
        client,
        validator=validator,
    )

    with pytest.raises(
        FileCodeGenerationError,
        match="Existing file exceeds size limit",
    ):
        generator.repair(
            context,
            "x" * (MAX_FILE_BYTES + 1),
        )

    assert len(client.calls) == 0


def test_oversized_invalid_repair_source_retries_with_truncated_context(
    context,
    validator,
):
    """01f7b7: oversized invalid files truncate previous context instead of aborting."""
    from backend.app.agents.generator.file_code_generator import (
        truncate_content_for_repair_context,
    )

    # First LLM call still oversized/invalid; second returns valid source.
    client = FakeLLMClient(
        [
            response(INVALID_IMPORT_SOURCE + "\n# " + "x" * MAX_PREVIOUS_CONTENT_BYTES),
            response(VALID_SOURCE),
        ]
    )

    generator = FileCodeGenerator(
        client,
        validator=validator,
        max_attempts=3,
    )

    source = INVALID_IMPORT_SOURCE + "\n# " + "x" * MAX_PREVIOUS_CONTENT_BYTES
    result = generator.repair(context, source)
    assert result.content == VALID_SOURCE
    assert len(client.calls) >= 1
    # Truncation helper keeps payload under the repair budget.
    assert (
        len(truncate_content_for_repair_context(source).encode("utf-8"))
        <= MAX_PREVIOUS_CONTENT_BYTES
    )


def test_large_valid_source_needs_no_repair(
    context,
    validator,
):
    client = FakeLLMClient([])

    generator = FileCodeGenerator(
        client,
        validator=validator,
    )

    source = VALID_SOURCE + "\n# " + "x" * MAX_PREVIOUS_CONTENT_BYTES

    result = generator.repair(
        context,
        source,
    )

    assert result.content == source
    assert result.attempts == 0


def test_oversized_generated_candidate_retries_instead_of_abort(
    context,
    validator,
):
    """01f7b7: generate keeps retrying with truncated previous content."""
    oversized = INVALID_IMPORT_SOURCE + "\n# " + "x" * MAX_PREVIOUS_CONTENT_BYTES
    client = FakeLLMClient(
        [
            response(oversized),
            response(VALID_SOURCE),
        ]
    )

    generator = FileCodeGenerator(
        client,
        validator=validator,
        max_attempts=3,
    )

    result = generator.generate(context)
    assert result.content == VALID_SOURCE
    assert len(client.calls) == 2


@pytest.mark.parametrize(
    "content",
    [None, 123, [], {}],
)
def test_invalid_existing_content_type(
    context,
    validator,
    content,
):
    generator = FileCodeGenerator(
        FakeLLMClient([]),
        validator=validator,
    )

    with pytest.raises(TypeError):
        generator.repair(
            context,
            content,
        )


@pytest.mark.parametrize(
    "content",
    ["", " ", "abc\x00def"],
)
def test_invalid_existing_content_repaired(
    context,
    validator,
    content,
):
    client = FakeLLMClient([response(VALID_SOURCE)])

    generator = FileCodeGenerator(
        client,
        validator=validator,
    )

    result = generator.repair(
        context,
        content,
    )

    assert result.content == VALID_SOURCE
    assert result.attempts == 1


def test_repair_context_not_mutated(
    context,
    validator,
):
    original = deepcopy(context.to_payload())

    generator = FileCodeGenerator(
        FakeLLMClient([response(VALID_SOURCE)]),
        validator=validator,
    )

    generator.repair(
        context,
        INVALID_IMPORT_SOURCE,
    )

    assert context.to_payload() == original


def test_repaired_code_not_executed(
    context,
    validator,
):
    source = "raise RuntimeError('Do not execute')\n" + VALID_SOURCE

    client = FakeLLMClient([response(source)])

    generator = FileCodeGenerator(
        client,
        validator=validator,
    )

    result = generator.repair(
        context,
        INVALID_IMPORT_SOURCE,
    )

    assert result.content == source


def test_repair_invalid_context(validator):
    generator = FileCodeGenerator(
        FakeLLMClient([]),
        validator=validator,
    )

    with pytest.raises(TypeError):
        generator.repair(
            {},
            VALID_SOURCE,
        )
