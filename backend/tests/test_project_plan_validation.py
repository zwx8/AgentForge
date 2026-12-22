from __future__ import annotations

import json
from copy import deepcopy

import pytest

from backend.app.agents.generator.project_dependency_graph import (
    CircularDependencyError,
)
from backend.app.agents.generator.project_plan_consistency import (
    ProjectPlanConsistencyError,
)
from backend.app.agents.generator.project_plan_quality import (
    ProjectPlanQualityError,
)
from backend.app.agents.generator.project_plan_semantic_reviewer import (
    ProjectPlanSemanticReviewError,
)
from backend.app.agents.generator.project_plan_validation import (
    ProjectPlanValidationError,
    ProjectPlanValidationService,
)
from backend.app.agents.generator.project_planning_service import (
    ProjectPlanningError,
    ProjectPlanningService,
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

REQUEST = "Build a standalone custom Agent."


@pytest.fixture
def project_plan(model_project_plan):
    return ProjectPlan.model_validate(model_project_plan)


def clean_review():
    return {
        "summary": "No material defects found.",
        "issues": [],
    }


def issue_review(severity="blocking"):
    return {
        "summary": "Engineering concern identified.",
        "issues": [
            {
                "category": "requirement_coverage",
                "severity": severity,
                "affected_paths": [
                    "custom_logic.py",
                ],
                "description": ("The required behavior is incomplete."),
                "evidence": (
                    "The planned implementation does not cover the required transformation."
                ),
                "recommendation": ("Specify the required transformation."),
            }
        ],
    }


def invalid_interface_plan(project_plan):
    payload = project_plan.model_dump(mode="json")

    for file in payload["files"]:
        if file["path"] == "custom_logic.py":
            file["interfaces"] = [
                {
                    "name": "run",
                    "signature": "execute(value: str) -> str",
                    "description": "Process input.",
                }
            ]

    return ProjectPlan.model_validate(payload)


def incomplete_plan(project_plan):
    payload = project_plan.model_dump(mode="json")

    payload["files"] = [file for file in payload["files"] if file["kind"] != "documentation"]

    return ProjectPlan.model_validate(payload)


def cyclic_plan(project_plan):
    payload = project_plan.model_dump(mode="json")

    for file in payload["files"]:
        if file["path"] == "custom_logic.py":
            file["depends_on"] = ["main.py"]

    return ProjectPlan.model_validate(payload)


def revised_plan(project_plan):
    payload = project_plan.model_dump(mode="json")

    for file in payload["files"]:
        if file["path"] == "custom_logic.py":
            file["implementation_requirements"].append(
                "Implement the complete required transformation."
            )

    return ProjectPlan.model_validate(payload)


def validate(
    service,
    project_plan,
    development_plan,
    agent_spec,
):
    return service.validate(
        request=REQUEST,
        development_plan=development_plan,
        agent_spec=agent_spec,
        project_plan=project_plan,
    )


def generate(
    service,
    development_plan,
    agent_spec,
):
    return service.generate(
        request=REQUEST,
        plan=development_plan,
        agent_spec=agent_spec,
    )


def test_deterministic_validation(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient([])

    service = ProjectPlanValidationService(client)

    result = validate(
        service,
        project_plan,
        development_plan,
        agent_spec,
    )

    assert result.passed
    assert not result.semantic_review_performed
    assert result.semantic_review is None
    assert result.blocking_count == 0
    assert result.warning_count == 0
    assert client.calls == []


def test_validation_without_llm(
    project_plan,
    development_plan,
    agent_spec,
):
    service = ProjectPlanValidationService()

    assert validate(
        service,
        project_plan,
        development_plan,
        agent_spec,
    ).passed


def test_semantic_review_passes(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient([clean_review()])

    service = ProjectPlanValidationService(
        client,
        enable_semantic_review=True,
    )

    result = validate(
        service,
        project_plan,
        development_plan,
        agent_spec,
    )

    assert result.passed
    assert result.semantic_review_performed
    assert result.blocking_count == 0
    assert len(client.calls) == 1


def test_semantic_warning_passes(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient([issue_review("warning")])

    service = ProjectPlanValidationService(
        client,
        enable_semantic_review=True,
    )

    result = validate(
        service,
        project_plan,
        development_plan,
        agent_spec,
    )

    assert result.passed
    assert result.warning_count == 1
    assert result.blocking_count == 0


def test_semantic_blocking_result(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient([issue_review()])

    service = ProjectPlanValidationService(
        client,
        enable_semantic_review=True,
    )

    result = service.analyze(
        request=REQUEST,
        development_plan=development_plan,
        agent_spec=agent_spec,
        project_plan=project_plan,
    )

    assert not result.passed
    assert result.blocking_count == 1


def test_semantic_blocking_exception(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient([issue_review()])

    service = ProjectPlanValidationService(
        client,
        enable_semantic_review=True,
    )

    with pytest.raises(ProjectPlanValidationError) as caught:
        validate(
            service,
            project_plan,
            development_plan,
            agent_spec,
        )

    assert not caught.value.result.passed
    assert caught.value.result.blocking_count == 1

    assert "required behavior is incomplete" in str(caught.value)


@pytest.mark.parametrize(
    ("plan_factory", "expected_error"),
    [
        (
            cyclic_plan,
            CircularDependencyError,
        ),
        (
            incomplete_plan,
            ProjectPlanQualityError,
        ),
        (
            invalid_interface_plan,
            ProjectPlanConsistencyError,
        ),
    ],
)
def test_deterministic_failure_skips_model(
    project_plan,
    development_plan,
    agent_spec,
    plan_factory,
    expected_error,
):
    client = FakeLLMClient([])

    service = ProjectPlanValidationService(
        client,
        enable_semantic_review=True,
    )

    with pytest.raises(expected_error):
        validate(
            service,
            plan_factory(project_plan),
            development_plan,
            agent_spec,
        )

    assert client.calls == []


def test_review_service_failure(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient([RuntimeError("Model unavailable.")])

    service = ProjectPlanValidationService(
        client,
        enable_semantic_review=True,
    )

    with pytest.raises(ProjectPlanSemanticReviewError):
        validate(
            service,
            project_plan,
            development_plan,
            agent_spec,
        )

    assert len(client.calls) == 1


def test_validation_result_payload(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient([issue_review("warning")])

    service = ProjectPlanValidationService(
        client,
        enable_semantic_review=True,
    )

    result = validate(
        service,
        project_plan,
        development_plan,
        agent_spec,
    )

    payload = result.to_payload()

    assert payload["passed"] is True
    assert payload["semantic_review_performed"] is True
    assert payload["warning_count"] == 1
    assert payload["blocking_count"] == 0

    json.dumps(payload)


def test_validation_inputs_not_modified(
    project_plan,
    development_plan,
    agent_spec,
):
    original_plan = project_plan.model_dump(mode="json")
    original_development = deepcopy(development_plan)
    original_spec = deepcopy(agent_spec)

    service = ProjectPlanValidationService(
        FakeLLMClient([clean_review()]),
        enable_semantic_review=True,
    )

    validate(
        service,
        project_plan,
        development_plan,
        agent_spec,
    )

    assert project_plan.model_dump(mode="json") == original_plan

    assert development_plan == original_development
    assert agent_spec == original_spec


def test_semantic_review_requires_client():
    with pytest.raises(TypeError):
        ProjectPlanValidationService(
            enable_semantic_review=True,
        )


@pytest.mark.parametrize(
    "value",
    [None, 1, "true", []],
)
def test_invalid_semantic_flag(value):
    with pytest.raises(TypeError):
        ProjectPlanValidationService(
            enable_semantic_review=value,
        )


def test_legacy_planning_unchanged(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient([project_plan.model_dump(mode="json")])

    service = ProjectPlanningService(client)

    result = generate(
        service,
        development_plan,
        agent_spec,
    )

    assert result == project_plan
    assert len(client.calls) == 1


def test_initial_plan_consistency_validation(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient([project_plan.model_dump(mode="json")])

    service = ProjectPlanningService(
        client,
        enable_consistency_validation=True,
    )

    result = generate(
        service,
        development_plan,
        agent_spec,
    )

    assert result == project_plan
    assert len(client.calls) == 1


def test_initial_plan_consistency_repair(
    project_plan,
    development_plan,
    agent_spec,
):
    invalid_plan = invalid_interface_plan(project_plan)

    client = FakeLLMClient(
        [
            invalid_plan.model_dump(mode="json"),
            {"replace_files": [f.model_dump(mode="json") for f in project_plan.files if f.path == "custom_logic.py"]},
        ]
    )

    service = ProjectPlanningService(
        client,
        enable_consistency_validation=True,
    )

    result = generate(
        service,
        development_plan,
        agent_spec,
    )

    assert result == project_plan
    assert len(client.calls) == 2

    retry_messages = json.dumps(
        client.calls[1]["messages"],
        ensure_ascii=False,
    )

    assert "interface_name_mismatch" in retry_messages


def test_initial_plan_semantic_review(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        [
            project_plan.model_dump(mode="json"),
            clean_review(),
        ]
    )

    service = ProjectPlanningService(
        client,
        enable_semantic_review=True,
    )

    result = generate(
        service,
        development_plan,
        agent_spec,
    )

    assert result == project_plan
    assert len(client.calls) == 2


def test_initial_plan_semantic_repair(
    project_plan,
    development_plan,
    agent_spec,
):
    corrected_plan = revised_plan(project_plan)

    client = FakeLLMClient(
        [
            project_plan.model_dump(mode="json"),
            issue_review(),
            {"replace_files": [f.model_dump(mode="json") for f in corrected_plan.files if f.path == "custom_logic.py"]},
            clean_review(),
        ]
    )

    service = ProjectPlanningService(
        client,
        enable_semantic_review=True,
        max_attempts=2,
    )

    result = generate(
        service,
        development_plan,
        agent_spec,
    )

    assert result == corrected_plan
    assert len(client.calls) == 4

    retry_messages = json.dumps(
        client.calls[2]["messages"],
        ensure_ascii=False,
    )

    assert "required behavior is incomplete" in retry_messages

    assert "requirement_coverage" in retry_messages


def test_initial_plan_warning_does_not_retry(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        [
            project_plan.model_dump(mode="json"),
            issue_review("warning"),
        ]
    )

    service = ProjectPlanningService(
        client,
        enable_semantic_review=True,
    )

    result = generate(
        service,
        development_plan,
        agent_spec,
    )

    assert result == project_plan
    assert len(client.calls) == 2


def test_semantic_mode_enables_consistency(
    project_plan,
    development_plan,
    agent_spec,
):
    invalid_plan = invalid_interface_plan(project_plan)

    client = FakeLLMClient(
        [
            invalid_plan.model_dump(mode="json"),
            {"replace_files": [f.model_dump(mode="json") for f in project_plan.files if f.path == "custom_logic.py"]},
            clean_review(),
        ]
    )

    service = ProjectPlanningService(
        client,
        enable_semantic_review=True,
    )

    result = generate(
        service,
        development_plan,
        agent_spec,
    )

    assert result == project_plan

    # Invalid candidate does not reach semantic review.
    assert len(client.calls) == 3


def test_initial_plan_review_failure_aborts(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        [
            project_plan.model_dump(mode="json"),
            RuntimeError("Reviewer unavailable."),
        ]
    )

    service = ProjectPlanningService(
        client,
        enable_semantic_review=True,
    )

    with pytest.raises(
        ProjectPlanningError,
        match="Semantic review failed",
    ) as caught:
        generate(
            service,
            development_plan,
            agent_spec,
        )

    assert isinstance(
        caught.value.__cause__,
        ProjectPlanSemanticReviewError,
    )

    assert len(client.calls) == 2


def test_initial_plan_repair_budget_exhausted(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        [
            project_plan.model_dump(mode="json"),
            issue_review(),
            {"replace_files": [f.model_dump(mode="json") for f in revised_plan(project_plan).files if f.path == "custom_logic.py"]},
            issue_review(),
        ]
    )

    service = ProjectPlanningService(
        client,
        enable_semantic_review=True,
        max_attempts=2,
    )

    with pytest.raises(ProjectPlanningError) as caught:
        generate(
            service,
            development_plan,
            agent_spec,
        )

    assert isinstance(
        caught.value.__cause__,
        ProjectPlanValidationError,
    )

    assert len(client.calls) == 4


def test_review_response_retry_independent(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        [
            project_plan.model_dump(mode="json"),
            {},
            clean_review(),
        ]
    )

    service = ProjectPlanningService(
        client,
        enable_semantic_review=True,
        max_attempts=1,
        max_review_attempts=2,
    )

    result = generate(
        service,
        development_plan,
        agent_spec,
    )

    assert result == project_plan
    assert len(client.calls) == 3


def test_review_receives_original_context(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        [
            project_plan.model_dump(mode="json"),
            clean_review(),
        ]
    )

    service = ProjectPlanningService(
        client,
        enable_semantic_review=True,
    )

    generate(
        service,
        development_plan,
        agent_spec,
    )

    payload = json.loads(client.calls[1]["messages"][1]["content"])

    assert payload["user_request"] == REQUEST

    assert payload["development_plan"] == development_plan

    assert payload["agent_specification"]["name"] == agent_spec["name"]

    assert payload["project_plan"] == project_plan.model_dump(mode="json")


def test_review_output_token_configuration(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        [
            project_plan.model_dump(mode="json"),
            clean_review(),
        ]
    )

    service = ProjectPlanningService(
        client,
        enable_semantic_review=True,
        max_output_tokens=8192,
        max_review_output_tokens=2048,
    )

    generate(
        service,
        development_plan,
        agent_spec,
    )

    assert client.calls[0]["max_tokens"] == 8192
    assert client.calls[1]["max_tokens"] == 2048


@pytest.mark.parametrize(
    "value",
    [None, 1, "true"],
)
def test_invalid_consistency_flag(value):
    with pytest.raises(TypeError):
        ProjectPlanningService(
            FakeLLMClient([]),
            enable_consistency_validation=value,
        )
