from __future__ import annotations

import json
from copy import deepcopy

import pytest

from backend.app.agents.generator.project_plan_repair_prompt import (
    build_project_plan_repair_messages,
)
from backend.app.agents.generator.project_plan_repair_service import (
    ProjectPlanRepairError,
    ProjectPlanRepairService,
)
from backend.app.schemas.project_plan import ProjectPlan
from backend.tests.test_project_planning_service import (
    FakeLLMClient,
)
from backend.tests.test_project_planning_service import (
    model_project_plan as model_project_plan,
)

REQUEST = "Build a standalone custom Agent."


@pytest.fixture
def original_plan(model_project_plan):
    return ProjectPlan.model_validate(model_project_plan)


@pytest.fixture
def failure_evidence():
    return {
        "failed_path": "custom_logic.py",
        "failures": [
            {
                "attempt": 1,
                "kind": "content_validation",
                "feedback": ("[MISSING_INTERFACE] Required public interface 'run' is missing."),
                "candidate_source": (
                    "class CustomAgent:\n"
                    "    def run(self, user_input):\n"
                    "        return user_input.upper()\n"
                ),
            }
        ],
    }


@pytest.fixture
def repaired_payload(original_plan):
    payload = original_plan.model_dump(mode="json")

    for file in payload["files"]:
        if file["path"] == "custom_logic.py":
            file["implementation_requirements"].append(
                "Expose run as a module-level function, not exclusively as a class method."
            )

    return payload


def repair(
    client,
    original_plan,
    failure_evidence,
    **options,
):
    service = ProjectPlanRepairService(
        client,
        **options,
    )

    return service.repair(
        request=REQUEST,
        project_plan=original_plan,
        failure_evidence=failure_evidence,
    )


def test_successful_repair(
    original_plan,
    failure_evidence,
    repaired_payload,
):
    client = FakeLLMClient([repaired_payload])

    result = repair(
        client,
        original_plan,
        failure_evidence,
    )

    assert result.attempts == 1
    assert result.retry_count == 0
    assert result.elapsed_seconds >= 0
    assert result.project_plan.project_name == original_plan.project_name
    assert result.modified_files == ("custom_logic.py",)
    assert len(client.calls) == 1


def test_repair_preserves_original_plan(
    original_plan,
    failure_evidence,
    repaired_payload,
):
    before = original_plan.model_dump(mode="json")

    repair(
        FakeLLMClient([repaired_payload]),
        original_plan,
        failure_evidence,
    )

    assert original_plan.model_dump(mode="json") == before


def test_failure_evidence_preserved(
    original_plan,
    failure_evidence,
    repaired_payload,
):
    before = deepcopy(failure_evidence)

    repair(
        FakeLLMClient([repaired_payload]),
        original_plan,
        failure_evidence,
    )

    assert failure_evidence == before


def test_prompt_contains_original_request(
    original_plan,
    failure_evidence,
):
    messages = build_project_plan_repair_messages(
        request=REQUEST,
        project_plan=original_plan,
        failure_evidence=failure_evidence,
    )

    payload = json.loads(messages[-1]["content"])

    assert payload["user_request"] == REQUEST


def test_prompt_contains_failure_evidence(
    original_plan,
    failure_evidence,
):
    messages = build_project_plan_repair_messages(
        request=REQUEST,
        project_plan=original_plan,
        failure_evidence=failure_evidence,
    )

    payload = json.loads(messages[-1]["content"])

    assert payload["generation_failure"] == failure_evidence


def test_prompt_contains_original_plan(
    original_plan,
    failure_evidence,
):
    messages = build_project_plan_repair_messages(
        request=REQUEST,
        project_plan=original_plan,
        failure_evidence=failure_evidence,
    )

    payload = json.loads(messages[-1]["content"])

    assert payload["current_project_plan"] == original_plan.model_dump(mode="json")


def test_prompt_contains_schema(
    original_plan,
    failure_evidence,
):
    messages = build_project_plan_repair_messages(
        request=REQUEST,
        project_plan=original_plan,
        failure_evidence=failure_evidence,
    )

    payload = json.loads(messages[-1]["content"])

    assert "project_plan_schema" in payload


def test_unchanged_plan_rejected(
    original_plan,
    failure_evidence,
):
    client = FakeLLMClient([original_plan.model_dump(mode="json")])

    with pytest.raises(ProjectPlanRepairError):
        repair(
            client,
            original_plan,
            failure_evidence,
            max_attempts=1,
        )


def test_unchanged_plan_retry(
    original_plan,
    failure_evidence,
    repaired_payload,
):
    client = FakeLLMClient(
        [
            original_plan.model_dump(mode="json"),
            repaired_payload,
        ]
    )

    result = repair(
        client,
        original_plan,
        failure_evidence,
    )

    assert result.attempts == 2
    assert result.retry_count == 1

    payload = json.loads(client.calls[1]["messages"][-1]["content"])

    assert "unchanged" in payload["previous_validation_feedback"]


def test_schema_failure_retry(
    original_plan,
    failure_evidence,
    repaired_payload,
):
    invalid = deepcopy(repaired_payload)
    invalid.pop("entrypoint")

    client = FakeLLMClient([invalid, repaired_payload])

    result = repair(
        client,
        original_plan,
        failure_evidence,
    )

    assert result.attempts == 2

    payload = json.loads(client.calls[1]["messages"][-1]["content"])

    assert "entrypoint" in payload["previous_validation_feedback"]
    assert payload["previous_repair_candidate"] == invalid


def test_circular_dependency_rejected(
    original_plan,
    failure_evidence,
    repaired_payload,
):
    invalid = deepcopy(repaired_payload)

    for file in invalid["files"]:
        if file["path"] == "custom_logic.py":
            file["depends_on"] = ["main.py"]

    with pytest.raises(ProjectPlanRepairError):
        repair(
            FakeLLMClient([invalid]),
            original_plan,
            failure_evidence,
            max_attempts=1,
        )


def test_quality_failure_rejected(
    original_plan,
    failure_evidence,
    repaired_payload,
):
    invalid = deepcopy(repaired_payload)

    invalid["files"] = [file for file in invalid["files"] if file["kind"] != "test"]

    with pytest.raises(ProjectPlanRepairError):
        repair(
            FakeLLMClient([invalid]),
            original_plan,
            failure_evidence,
            max_attempts=1,
        )


def test_project_name_preserved(
    original_plan,
    failure_evidence,
    repaired_payload,
):
    invalid = deepcopy(repaired_payload)
    invalid["project_name"] = "different_agent"

    with pytest.raises(ProjectPlanRepairError):
        repair(
            FakeLLMClient([invalid]),
            original_plan,
            failure_evidence,
            max_attempts=1,
        )


def test_added_file_report(
    original_plan,
    failure_evidence,
    repaired_payload,
):
    repaired_payload["files"].append(
        {
            "path": "config/settings.json",
            "kind": "config",
            "purpose": "Application configuration.",
            "implementation_requirements": ["Provide safe default settings."],
            "interfaces": [],
            "depends_on": [],
        }
    )

    result = repair(
        FakeLLMClient([repaired_payload]),
        original_plan,
        failure_evidence,
    )

    assert result.added_files == ("config/settings.json",)


def test_added_dependency_report(
    original_plan,
    failure_evidence,
    repaired_payload,
):
    repaired_payload["dependencies"].append(
        {
            "name": "requests",
            "version_constraint": ">=2.0",
            "purpose": "HTTP client.",
        }
    )

    repaired_payload["files"].append(
        {
            "path": "requirements.txt",
            "kind": "dependency",
            "purpose": "Declare project dependencies.",
            "implementation_requirements": ["Declare requests."],
            "interfaces": [],
            "depends_on": [],
        }
    )

    result = repair(
        FakeLLMClient([repaired_payload]),
        original_plan,
        failure_evidence,
    )

    assert result.added_dependencies == ("requests",)
    assert result.added_files == ("requirements.txt",)


def test_model_failure(
    original_plan,
    failure_evidence,
):
    client = FakeLLMClient([RuntimeError("Model unavailable")])

    with pytest.raises(
        ProjectPlanRepairError,
        match="Model request failed",
    ):
        repair(
            client,
            original_plan,
            failure_evidence,
        )

    assert len(client.calls) == 1


def test_retry_limit(
    original_plan,
    failure_evidence,
):
    client = FakeLLMClient([{}, {}, {}])

    with pytest.raises(
        ProjectPlanRepairError,
        match="3 attempt",
    ):
        repair(
            client,
            original_plan,
            failure_evidence,
        )

    assert len(client.calls) == 3


def test_empty_failure_evidence(original_plan):
    client = FakeLLMClient([])

    with pytest.raises(ValueError):
        repair(client, original_plan, {})

    assert len(client.calls) == 0


def test_nonserializable_evidence(original_plan):
    with pytest.raises(ValueError):
        repair(
            FakeLLMClient([]),
            original_plan,
            {"invalid": object()},
        )


def test_oversized_evidence(original_plan):
    with pytest.raises(ProjectPlanRepairError):
        repair(
            FakeLLMClient([]),
            original_plan,
            {"source": "x" * (129 * 1024)},
        )


@pytest.mark.parametrize(
    "value",
    [0, 4, True, 1.5],
)
def test_invalid_attempts(value):
    with pytest.raises(ValueError):
        ProjectPlanRepairService(
            FakeLLMClient([]),
            max_attempts=value,
        )


@pytest.mark.parametrize(
    "value",
    [0, 511, 16385, True],
)
def test_invalid_output_tokens(value):
    with pytest.raises(ValueError):
        ProjectPlanRepairService(
            FakeLLMClient([]),
            max_output_tokens=value,
        )


def test_invalid_client():
    with pytest.raises(TypeError):
        ProjectPlanRepairService(object())


def test_invalid_response_type(
    original_plan,
    failure_evidence,
):
    with pytest.raises(ProjectPlanRepairError):
        repair(
            FakeLLMClient(["invalid response"]),
            original_plan,
            failure_evidence,
            max_attempts=1,
        )


def test_result_independent(
    original_plan,
    failure_evidence,
    repaired_payload,
):
    result = repair(
        FakeLLMClient([repaired_payload]),
        original_plan,
        failure_evidence,
    )

    result.project_plan.description = "Changed description."

    assert original_plan.description != "Changed description."
    assert repaired_payload["description"] != "Changed description."
