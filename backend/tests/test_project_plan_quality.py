from __future__ import annotations

import json
from copy import deepcopy

import pytest

from backend.app.agents.generator.project_plan_quality import (
    ProjectPlanQualityError,
    ProjectPlanQualityValidator,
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


def test_valid_project_passes(model_project_plan):
    plan = ProjectPlan.model_validate(model_project_plan)

    ProjectPlanQualityValidator.validate(plan)

    assert ProjectPlanQualityValidator.collect_issues(plan) == ()


def test_invalid_input_rejected():
    with pytest.raises(TypeError):
        ProjectPlanQualityValidator.validate({})


def test_misclassified_test_detected(
    model_project_plan,
):
    data = deepcopy(model_project_plan)

    data["files"][2]["kind"] = "source"

    plan = ProjectPlan.model_validate(data)

    issues = ProjectPlanQualityValidator.collect_issues(plan)

    assert any("must use kind 'test'" in issue for issue in issues)


def test_missing_test_files_detected(
    model_project_plan,
):
    data = deepcopy(model_project_plan)

    data["files"] = [file for file in data["files"] if file["kind"] != "test"]

    plan = ProjectPlan.model_validate(data)

    with pytest.raises(
        ProjectPlanQualityError,
        match="automated Python test files",
    ):
        ProjectPlanQualityValidator.validate(plan)


def test_missing_documentation_detected(
    model_project_plan,
):
    data = deepcopy(model_project_plan)

    data["files"] = [file for file in data["files"] if file["kind"] != "documentation"]

    plan = ProjectPlan.model_validate(data)

    with pytest.raises(
        ProjectPlanQualityError,
        match="usage documentation",
    ):
        ProjectPlanQualityValidator.validate(plan)


def test_json_source_classification_detected(
    model_project_plan,
):
    data = deepcopy(model_project_plan)

    data["files"].append(
        {
            "path": "config/settings.json",
            "kind": "source",
            "purpose": "Store application settings.",
            "implementation_requirements": ["Provide default settings."],
        }
    )

    plan = ProjectPlan.model_validate(data)

    with pytest.raises(
        ProjectPlanQualityError,
        match="JSON data",
    ):
        ProjectPlanQualityValidator.validate(plan)


@pytest.mark.parametrize(
    "kind",
    ["config", "resource"],
)
def test_valid_json_classification(
    model_project_plan,
    kind,
):
    data = deepcopy(model_project_plan)

    data["files"].append(
        {
            "path": "settings.json",
            "kind": kind,
            "purpose": "Store application data.",
            "implementation_requirements": ["Provide valid JSON data."],
        }
    )

    plan = ProjectPlan.model_validate(data)

    ProjectPlanQualityValidator.validate(plan)


def test_missing_dependency_file_detected(
    model_project_plan,
):
    data = deepcopy(model_project_plan)

    data["dependencies"] = [
        {
            "name": "ollama",
            "purpose": "Connect to local LLM.",
        }
    ]

    plan = ProjectPlan.model_validate(data)

    with pytest.raises(
        ProjectPlanQualityError,
        match="dependency installation file",
    ):
        ProjectPlanQualityValidator.validate(plan)


def test_dependency_file_present(
    model_project_plan,
):
    data = deepcopy(model_project_plan)

    data["dependencies"] = [
        {
            "name": "ollama",
            "purpose": "Connect to local LLM.",
        }
    ]

    data["files"].append(
        {
            "path": "requirements.txt",
            "kind": "dependency",
            "purpose": "Declare Python dependencies.",
            "implementation_requirements": ["Include required packages."],
        }
    )

    plan = ProjectPlan.model_validate(data)

    ProjectPlanQualityValidator.validate(plan)


def test_missing_test_dependency_detected(
    model_project_plan,
):
    data = deepcopy(model_project_plan)

    data["files"][2]["depends_on"] = []

    plan = ProjectPlan.model_validate(data)

    with pytest.raises(
        ProjectPlanQualityError,
        match="must declare at least one Python source",
    ):
        ProjectPlanQualityValidator.validate(plan)


def test_non_python_test_detected(
    model_project_plan,
):
    data = deepcopy(model_project_plan)

    data["files"][2]["path"] = "tests/test_data.json"

    plan = ProjectPlan.model_validate(data)

    with pytest.raises(
        ProjectPlanQualityError,
        match="must be a Python file",
    ):
        ProjectPlanQualityValidator.validate(plan)


def test_collects_multiple_issues(
    model_project_plan,
):
    data = deepcopy(model_project_plan)

    data["files"][2]["kind"] = "source"

    data["files"] = [file for file in data["files"] if file["kind"] != "documentation"]

    plan = ProjectPlan.model_validate(data)

    issues = ProjectPlanQualityValidator.collect_issues(plan)

    assert len(issues) == 3


def test_quality_validation_does_not_mutate_plan(
    model_project_plan,
):
    plan = ProjectPlan.model_validate(model_project_plan)

    original = plan.model_dump(mode="json")

    ProjectPlanQualityValidator.validate(plan)

    assert plan.model_dump(mode="json") == original


def test_service_repairs_quality_errors(
    agent_spec,
    development_plan,
    model_project_plan,
):
    invalid = deepcopy(model_project_plan)

    invalid["files"][2]["kind"] = "source"

    client = FakeLLMClient(
        [
            invalid,
            {"replace_files": [deepcopy(model_project_plan["files"][2])]},
        ]
    )

    service = ProjectPlanningService(
        client,
        enforce_quality=True,
    )

    result = service.generate(
        request="Build a custom Agent.",
        plan=development_plan,
        agent_spec=agent_spec,
    )

    assert len(client.calls) == 2
    assert result.test_files

    payload = json.loads(client.calls[1]["messages"][-1]["content"])

    assert payload["previous_project_plan"] == invalid

    assert "must use kind 'test'" in (payload["previous_validation_feedback"])


def test_service_rejects_unresolved_quality_errors(
    agent_spec,
    development_plan,
    model_project_plan,
):
    invalid = deepcopy(model_project_plan)

    invalid["files"][2]["kind"] = "source"

    client = FakeLLMClient(
        [
            invalid,
            {"description": "Still missing a correctly classified test."},
        ]
    )

    service = ProjectPlanningService(
        client,
        enforce_quality=True,
        max_attempts=2,
    )

    with pytest.raises(ProjectPlanningError) as exc:
        service.generate(
            request="Build a custom Agent.",
            plan=development_plan,
            agent_spec=agent_spec,
        )

    assert isinstance(
        exc.value.__cause__,
        ProjectPlanQualityError,
    )

    assert len(client.calls) == 2


def test_quality_validation_is_optional(
    agent_spec,
    development_plan,
    model_project_plan,
):
    data = deepcopy(model_project_plan)

    data["files"][2]["kind"] = "source"

    client = FakeLLMClient([data])

    service = ProjectPlanningService(client)

    result = service.generate(
        request="Build a custom Agent.",
        plan=development_plan,
        agent_spec=agent_spec,
    )

    assert not result.test_files
    assert len(client.calls) == 1


@pytest.mark.parametrize(
    "value",
    [None, 1, "true", []],
)
def test_invalid_quality_option_rejected(value):
    client = FakeLLMClient([])

    with pytest.raises(TypeError):
        ProjectPlanningService(
            client,
            enforce_quality=value,
        )
