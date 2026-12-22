from dataclasses import FrozenInstanceError

import pytest

from backend.app.agents.generator.generation_failure import (
    FileGenerationFailure,
    GenerationAttemptFailure,
    GenerationFailureKind,
    ProjectGenerationFailureContext,
)
from backend.app.agents.generator.generation_failure_classifier import (
    FailureCategory,
    GenerationFailureClassifier,
)
from backend.app.schemas.project_plan import ProjectPlan
from backend.tests.test_project_planning_service import (
    model_project_plan as model_project_plan,
)

CONTENT = GenerationFailureKind.CONTENT_VALIDATION


@pytest.fixture
def classifier():
    return GenerationFailureClassifier()


@pytest.fixture
def project_plan(model_project_plan):
    return ProjectPlan.model_validate(model_project_plan)


def make_attempt(
    feedback,
    *,
    attempt=1,
    kind=CONTENT,
):
    return GenerationAttemptFailure.create(
        attempt=attempt,
        kind=kind,
        feedback=feedback,
    )


def make_context(
    project_plan,
    feedbacks,
    *,
    kind=CONTENT,
):
    failures = tuple(
        make_attempt(
            feedback,
            attempt=index,
            kind=kind,
        )
        for index, feedback in enumerate(
            feedbacks,
            start=1,
        )
    )

    file_failure = FileGenerationFailure.create(
        path="custom_logic.py",
        failures=failures,
    )

    return ProjectGenerationFailureContext.create(
        request="Implement the requested application.",
        project_plan=project_plan,
        failed_path="custom_logic.py",
        completed_files={},
        kind=kind,
        feedback=feedbacks[-1],
        file_failure=file_failure,
    )


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        (
            "PYTHON_SYNTAX_ERROR",
            FailureCategory.SYNTAX,
        ),
        (
            "DUPLICATE_ARGUMENT",
            FailureCategory.SYNTAX,
        ),
        (
            "INVALID_FUTURE_IMPORT",
            FailureCategory.SYNTAX,
        ),
        (
            "UNDEFINED_NAME",
            FailureCategory.NAME_RESOLUTION,
        ),
        (
            "UNDEFINED_LOCAL",
            FailureCategory.NAME_RESOLUTION,
        ),
        (
            "AMBIGUOUS_STAR_IMPORT",
            FailureCategory.NAME_RESOLUTION,
        ),
        (
            "MISSING_INTERFACE",
            FailureCategory.INTERFACE,
        ),
        (
            "INTERFACE_KIND_MISMATCH",
            FailureCategory.INTERFACE,
        ),
        (
            "SIGNATURE_MISMATCH",
            FailureCategory.INTERFACE,
        ),
        (
            "UNDECLARED_EXTERNAL_IMPORT",
            FailureCategory.DEPENDENCY,
        ),
        (
            "UNDECLARED_LOCAL_IMPORT",
            FailureCategory.MODULE_RELATIONSHIP,
        ),
        (
            "UNKNOWN_LOCAL_MODULE",
            FailureCategory.MODULE_RELATIONSHIP,
        ),
        (
            "INVALID_RELATIVE_IMPORT",
            FailureCategory.MODULE_RELATIONSHIP,
        ),
        (
            "PLACEHOLDER_IMPLEMENTATION",
            FailureCategory.IMPLEMENTATION,
        ),
        (
            "PLATFORM_IMPORT",
            FailureCategory.IMPLEMENTATION,
        ),
        (
            "STATIC_ANALYSIS_ERROR",
            FailureCategory.ANALYSIS_FAILURE,
        ),
        (
            "SOURCE_TOO_LARGE",
            FailureCategory.OUTPUT_CONTRACT,
        ),
        (
            "UNRECOGNIZED_CODE",
            FailureCategory.UNKNOWN,
        ),
    ],
)
def test_diagnostic_code_mapping(
    classifier,
    code,
    expected,
):
    result = classifier.classify_attempt(make_attempt(f"[{code}] Example failure."))

    assert result.categories == (expected,)
    assert result.diagnostic_codes == (code,)


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        (
            GenerationFailureKind.MODEL_REQUEST,
            FailureCategory.INFRASTRUCTURE,
        ),
        (
            GenerationFailureKind.INVALID_RESPONSE,
            FailureCategory.OUTPUT_CONTRACT,
        ),
        (
            GenerationFailureKind.CONTEXT_BUILD,
            FailureCategory.CONTEXT,
        ),
        (
            GenerationFailureKind.PROJECT_INTEGRITY,
            FailureCategory.PROJECT_INTEGRITY,
        ),
        (
            GenerationFailureKind.UNKNOWN,
            FailureCategory.UNKNOWN,
        ),
    ],
)
def test_failure_kind_mapping(
    classifier,
    kind,
    expected,
):
    result = classifier.classify_attempt(
        make_attempt(
            "Example failure.",
            kind=kind,
        )
    )

    assert result.categories == (expected,)
    assert result.diagnostic_codes == ()


def test_python_syntax_feedback(classifier):
    result = classifier.classify_attempt(
        make_attempt("Invalid Python syntax in 'main.py': line 130: unterminated string literal")
    )

    assert result.categories == (FailureCategory.SYNTAX,)


def test_json_syntax_feedback(classifier):
    result = classifier.classify_attempt(make_attempt("Invalid JSON syntax in 'config.json'."))

    assert result.categories == (FailureCategory.SYNTAX,)


def test_unknown_feedback(classifier):
    result = classifier.classify_attempt(make_attempt("An unrecognized validation failure."))

    assert result.categories == (FailureCategory.UNKNOWN,)


def test_mixed_failure(classifier):
    result = classifier.classify_attempt(
        make_attempt(
            "[MISSING_INTERFACE] Missing run.\n[UNDECLARED_EXTERNAL_IMPORT] Missing dependency."
        )
    )

    assert result.is_mixed

    assert result.categories == (
        FailureCategory.INTERFACE,
        FailureCategory.DEPENDENCY,
    )


def test_duplicate_categories_removed(classifier):
    result = classifier.classify_attempt(
        make_attempt(
            "[MISSING_INTERFACE] Missing run.\n"
            "[SIGNATURE_MISMATCH] Invalid signature.\n"
            "[MISSING_INTERFACE] Missing execute."
        )
    )

    assert result.categories == (FailureCategory.INTERFACE,)

    assert result.diagnostic_codes == (
        "MISSING_INTERFACE",
        "SIGNATURE_MISMATCH",
    )


def test_non_content_kind_is_authoritative(
    classifier,
):
    result = classifier.classify_attempt(
        make_attempt(
            "[MISSING_INTERFACE] Unexpected text.",
            kind=GenerationFailureKind.MODEL_REQUEST,
        )
    )

    assert result.categories == (FailureCategory.INFRASTRUCTURE,)

    assert result.diagnostic_codes == ()


def test_embedded_code_is_not_diagnostic(
    classifier,
):
    result = classifier.classify_attempt(
        make_attempt("Unexpected text containing [MISSING_INTERFACE] in a sentence.")
    )

    assert result.categories == (FailureCategory.UNKNOWN,)


def test_single_attempt_classification(
    classifier,
    project_plan,
):
    context = make_context(
        project_plan,
        ["[UNDEFINED_NAME] Missing value."],
    )

    result = classifier.classify(context)

    assert result.failed_path == "custom_logic.py"
    assert result.attempt_count == 1

    assert result.current_categories == (FailureCategory.NAME_RESOLUTION,)

    assert not result.has_persistent_failure


def test_historical_dependency_not_current(
    classifier,
    project_plan,
):
    context = make_context(
        project_plan,
        [
            "[UNDECLARED_EXTERNAL_IMPORT] Missing.",
            "[UNDEFINED_NAME] Missing name.",
        ],
    )

    result = classifier.classify(context)

    assert not result.has_dependency_evidence

    assert result.current_categories == (FailureCategory.NAME_RESOLUTION,)

    assert FailureCategory.DEPENDENCY in result.historical_categories


def test_historical_interface_not_current(
    classifier,
    project_plan,
):
    context = make_context(
        project_plan,
        [
            "[MISSING_INTERFACE] Missing run.",
            "Invalid Python syntax in 'main.py'.",
        ],
    )

    result = classifier.classify(context)

    assert not result.has_interface_evidence

    assert result.current_categories == (FailureCategory.SYNTAX,)


def test_persistent_interface_failure(
    classifier,
    project_plan,
):
    context = make_context(
        project_plan,
        [
            "[MISSING_INTERFACE] Missing run.",
            "[SIGNATURE_MISMATCH] Invalid signature.",
            "[MISSING_INTERFACE] Missing run.",
        ],
    )

    result = classifier.classify(context)

    assert result.has_persistent_failure

    assert result.persistent_categories == (FailureCategory.INTERFACE,)


def test_persistent_dependency_failure(
    classifier,
    project_plan,
):
    context = make_context(
        project_plan,
        [
            "[UNDECLARED_EXTERNAL_IMPORT] Missing.",
            "[UNDECLARED_EXTERNAL_IMPORT] Missing.",
        ],
    )

    result = classifier.classify(context)

    assert result.has_dependency_evidence

    assert result.persistent_categories == (FailureCategory.DEPENDENCY,)


def test_nonconsecutive_failure_not_persistent(
    classifier,
    project_plan,
):
    context = make_context(
        project_plan,
        [
            "[MISSING_INTERFACE] Missing run.",
            "[UNDEFINED_NAME] Missing value.",
            "[MISSING_INTERFACE] Missing run.",
        ],
    )

    result = classifier.classify(context)

    assert not result.has_persistent_failure


def test_unknown_failure_not_persistent(
    classifier,
    project_plan,
):
    context = make_context(
        project_plan,
        [
            "Unknown error.",
            "Unknown error.",
        ],
    )

    result = classifier.classify(context)

    assert not result.has_persistent_failure


def test_mixed_persistent_categories(
    classifier,
    project_plan,
):
    context = make_context(
        project_plan,
        [
            "[MISSING_INTERFACE] Missing run.\n[UNDECLARED_EXTERNAL_IMPORT] Missing.",
            "[MISSING_INTERFACE] Missing run.\n[UNDEFINED_NAME] Missing value.",
        ],
    )

    result = classifier.classify(context)

    assert result.is_mixed

    assert result.persistent_categories == (FailureCategory.INTERFACE,)


def test_live_failure_pattern_round_one(
    classifier,
    project_plan,
):
    context = make_context(
        project_plan,
        [
            "[MISSING_INTERFACE] Missing interface.\n[UNDECLARED_EXTERNAL_IMPORT] Missing.",
            "[MISSING_INTERFACE] Missing interface.",
            "[MISSING_INTERFACE] Missing interface.\n[UNDECLARED_EXTERNAL_IMPORT] Missing.",
        ],
    )

    result = classifier.classify(context)

    assert result.current_categories == (
        FailureCategory.INTERFACE,
        FailureCategory.DEPENDENCY,
    )

    assert result.persistent_categories == (FailureCategory.INTERFACE,)


def test_live_failure_pattern_round_two(
    classifier,
    project_plan,
):
    context = make_context(
        project_plan,
        [
            "[MISSING_INTERFACE] Missing interface.",
            "Invalid Python syntax: invalid syntax",
            "Invalid Python syntax: unterminated string literal",
        ],
    )

    result = classifier.classify(context)

    assert result.current_categories == (FailureCategory.SYNTAX,)

    assert result.persistent_categories == (FailureCategory.SYNTAX,)

    assert FailureCategory.INTERFACE in result.historical_categories

    assert not result.has_dependency_evidence


def test_context_without_file_failure(
    classifier,
    project_plan,
):
    context = ProjectGenerationFailureContext.create(
        request="Implement an application.",
        project_plan=project_plan,
        failed_path="custom_logic.py",
        completed_files={},
        kind=GenerationFailureKind.CONTEXT_BUILD,
        feedback="Context size exceeded.",
    )

    result = classifier.classify(context)

    assert result.attempt_count == 0

    assert result.current_categories == (FailureCategory.CONTEXT,)

    assert result.persistent_categories == ()


def test_classification_payload(
    classifier,
    project_plan,
):
    context = make_context(
        project_plan,
        ["[UNDEFINED_NAME] Missing value."],
    )

    result = classifier.classify(context)
    payload = result.to_payload()

    assert payload["failed_path"] == "custom_logic.py"
    assert payload["failure_kind"] == "content_validation"
    assert payload["attempt_count"] == 1

    assert payload["current_categories"] == ["name_resolution"]

    assert payload["attempts"][0]["diagnostic_codes"] == ["UNDEFINED_NAME"]


def test_attempt_payload(classifier):
    result = classifier.classify_attempt(make_attempt("[MISSING_INTERFACE] Missing run."))

    payload = result.to_payload()

    assert payload["attempt"] == 1
    assert payload["categories"] == ["interface"]


def test_classification_is_immutable(
    classifier,
    project_plan,
):
    result = classifier.classify(
        make_context(
            project_plan,
            ["[UNDEFINED_NAME] Missing value."],
        )
    )

    with pytest.raises(FrozenInstanceError):
        result.failed_path = "other.py"


def test_attempt_is_immutable(classifier):
    result = classifier.classify_attempt(make_attempt("[UNDEFINED_NAME] Missing value."))

    with pytest.raises(FrozenInstanceError):
        result.attempt = 99


def test_invalid_attempt_type(classifier):
    with pytest.raises(TypeError):
        classifier.classify_attempt({})


def test_invalid_context_type(classifier):
    with pytest.raises(TypeError):
        classifier.classify({})


def test_classification_does_not_mutate_context(
    classifier,
    project_plan,
):
    context = make_context(
        project_plan,
        ["[MISSING_INTERFACE] Missing run."],
    )

    before = context.to_payload()

    classifier.classify(context)

    assert context.to_payload() == before


def test_payload_independence(
    classifier,
    project_plan,
):
    result = classifier.classify(
        make_context(
            project_plan,
            ["[MISSING_INTERFACE] Missing run."],
        )
    )

    payload = result.to_payload()

    payload["current_categories"].clear()
    payload["attempts"].clear()

    assert result.attempt_count == 1

    assert result.current_categories == (FailureCategory.INTERFACE,)
