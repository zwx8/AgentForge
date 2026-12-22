from __future__ import annotations

from copy import deepcopy

import pytest
from pydantic import ValidationError

from backend.app.agents.generator.project_dependency_graph import CircularDependencyError
from backend.app.agents.generator.project_plan_semantic_reviewer import (
    ProjectPlanSemanticReviewError,
)
from backend.app.agents.generator.project_plan_validation import ProjectPlanValidationError
from backend.app.agents.generator.task_decomposition_validator import (
    TaskDecompositionValidationError,
    TaskDecompositionValidator,
)
from backend.app.schemas.project_plan import ProjectPlan
from backend.app.schemas.task_decomposition import TaskDecomposition
from backend.tests.test_project_plan_validation import clean_review, issue_review
from backend.tests.test_project_planning_service import model_project_plan as model_project_plan
from backend.tests.test_task_decomposition import proposal as proposal
from backend.tests.test_task_decomposition_service import Client


@pytest.fixture
def inputs(model_project_plan, proposal):
    return dict(
        request="Build a custom Agent.",
        development_plan={"goal": "Custom Agent"},
        agent_spec={"name": "custom_agent"},
        project_plan=ProjectPlan.model_validate(model_project_plan),
        decomposition=TaskDecomposition.model_validate(proposal),
    )


def test_success(inputs):
    result = TaskDecompositionValidator().validate(**inputs)
    assert result.passed
    assert result.added_files == ("worker.py",)
    assert not result.plan_validation.semantic_review_performed
    assert result.to_payload()["passed"] is True


@pytest.mark.parametrize(
    "field,value,code",
    [
        ("project_name", "other_agent", "PROJECT_IDENTITY_CHANGED"),
        ("entrypoint", "worker.py", "PROJECT_IDENTITY_CHANGED"),
        ("description", "Different goal", "PROJECT_IDENTITY_CHANGED"),
        ("acceptance_criteria", ["Different criteria"], "ACCEPTANCE_CRITERIA_CHANGED"),
        (
            "dependencies",
            [{"name": "requests", "purpose": "HTTP"}],
            "EXTERNAL_DEPENDENCIES_CHANGED",
        ),
    ],
)
def test_protected_fields(inputs, field, value, code):
    payload = inputs["decomposition"].model_dump(mode="json")
    payload["revised_plan"][field] = value
    inputs["decomposition"] = TaskDecomposition.model_validate(payload)
    client = Client([])
    with pytest.raises(TaskDecompositionValidationError, match=code):
        TaskDecompositionValidator(client, enable_semantic_review=True).validate(**inputs)
    assert not client.calls


@pytest.mark.parametrize("change", ["remove", "modify", "interface", "extra", "existing"])
def test_local_scope(inputs, change):
    payload = inputs["decomposition"].model_dump(mode="json")
    files = payload["revised_plan"]["files"]
    target = next(file for file in files if file["path"] == "custom_logic.py")
    if change == "remove":
        files[:] = [file for file in files if file["path"] != "README.md"]
    elif change == "modify":
        next(file for file in files if file["path"] == "main.py")["purpose"] = "Changed"
    elif change == "interface":
        target["interfaces"] = []
    elif change == "extra":
        files.append(
            dict(
                path="extra.py",
                kind="source",
                purpose="Extra",
                implementation_requirements=["Extra behavior"],
            )
        )
    else:
        original = inputs["project_plan"].model_dump(mode="json")
        original["files"].append(deepcopy(files[-1]))
        inputs["project_plan"] = ProjectPlan.model_validate(original)
    inputs["decomposition"] = TaskDecomposition.model_validate(payload)
    with pytest.raises(TaskDecompositionValidationError):
        TaskDecompositionValidator().validate(**inputs)


def test_cycle(inputs):
    inputs["decomposition"].revised_plan.files[-1].depends_on = ["custom_logic.py"]
    with pytest.raises(CircularDependencyError):
        TaskDecompositionValidator().validate(**inputs)


def test_mutated_candidate(inputs):
    inputs["decomposition"].subtask_paths.clear()
    with pytest.raises(ValidationError):
        TaskDecompositionValidator().validate(**inputs)


def test_architecture_update(inputs):
    inputs["decomposition"].revised_plan.architecture_summary += " Use a worker."
    assert TaskDecompositionValidator().validate(**inputs).passed


@pytest.mark.parametrize("review", [clean_review(), issue_review("warning")])
def test_semantic_success(inputs, review):
    client = Client([review])
    result = TaskDecompositionValidator(client, enable_semantic_review=True).validate(**inputs)
    assert result.passed and result.plan_validation.semantic_review_performed
    assert len(client.calls) == 1
    assert result.plan_validation.warning_count == len(review["issues"])


def test_semantic_blocking(inputs):
    client = Client([issue_review()])
    with pytest.raises(ProjectPlanValidationError):
        TaskDecompositionValidator(client, enable_semantic_review=True).validate(**inputs)


def test_semantic_unavailable(inputs):
    client = Client([RuntimeError("offline")])
    with pytest.raises(ProjectPlanSemanticReviewError):
        TaskDecompositionValidator(client, enable_semantic_review=True).validate(**inputs)


def test_inputs_unchanged(inputs):
    before = deepcopy(inputs)
    TaskDecompositionValidator().validate(**inputs)
    assert inputs == before


@pytest.mark.parametrize("field", ["project_plan", "decomposition"])
def test_invalid_type(inputs, field):
    inputs[field] = None
    with pytest.raises(TypeError):
        TaskDecompositionValidator().validate(**inputs)
