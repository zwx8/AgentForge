from __future__ import annotations

import json
from copy import deepcopy
from unittest.mock import Mock

import pytest

from backend.app.agents.generator.autonomous_project_generator import (
    AutonomousProjectGenerator,
)
from backend.app.agents.generator.project_plan_repair_service import (
    ProjectPlanRepairError,
    ProjectPlanRepairService,
)
from backend.app.agents.generator.project_plan_semantic_reviewer import (
    ProjectPlanSemanticReviewError,
)
from backend.app.agents.generator.project_plan_validation import (
    ProjectPlanValidationError,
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

FAILURE_EVIDENCE = {
    "failed_path": "custom_logic.py",
    "failure_kind": "content_validation",
    "feedback": ("[UNDECLARED_EXTERNAL_IMPORT] A required dependency is not declared."),
}


@pytest.fixture
def original_plan(model_project_plan):
    return ProjectPlan.model_validate(model_project_plan)


@pytest.fixture
def repaired_plan(original_plan):
    payload = original_plan.model_dump(mode="json")

    payload["architecture_summary"] += " Use a standalone implementation."

    return ProjectPlan.model_validate(payload)


def clean_review():
    return {
        "summary": "No material defects found.",
        "issues": [],
    }


def blocking_review():
    return {
        "summary": "Material engineering defect found.",
        "issues": [
            {
                "category": "requirement_coverage",
                "severity": "blocking",
                "affected_paths": ["custom_logic.py"],
                "description": ("Required behavior remains incomplete."),
                "evidence": ("The implementation requirements omit the required transformation."),
                "recommendation": ("Specify the complete transformation."),
            }
        ],
    }


def warning_review():
    response = blocking_review()

    response["issues"][0]["severity"] = "warning"

    return response


def invalid_interface_plan(repaired_plan):
    payload = repaired_plan.model_dump(mode="json")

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


def second_repair(repaired_plan):
    payload = repaired_plan.model_dump(mode="json")

    for file in payload["files"]:
        if file["path"] == "custom_logic.py":
            file["implementation_requirements"].append("Implement the complete transformation.")

    return ProjectPlan.model_validate(payload)


def repair(
    service,
    original_plan,
    development_plan,
    agent_spec,
):
    return service.repair(
        request=REQUEST,
        project_plan=original_plan,
        failure_evidence=deepcopy(FAILURE_EVIDENCE),
        development_plan=development_plan,
        agent_spec=agent_spec,
    )


def test_legacy_repair_without_context(
    original_plan,
    repaired_plan,
):
    client = FakeLLMClient([repaired_plan.model_dump(mode="json")])

    service = ProjectPlanRepairService(client)

    result = service.repair(
        request=REQUEST,
        project_plan=original_plan,
        failure_evidence=FAILURE_EVIDENCE,
    )

    assert result.project_plan == repaired_plan
    assert result.attempts == 1
    assert len(client.calls) == 1
    assert not service.unified_validation_enabled
    assert not service.semantic_review_enabled


def test_consistency_validation_enabled(
    original_plan,
    repaired_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient([repaired_plan.model_dump(mode="json")])

    service = ProjectPlanRepairService(
        client,
        enable_consistency_validation=True,
    )

    result = repair(
        service,
        original_plan,
        development_plan,
        agent_spec,
    )

    assert result.project_plan == repaired_plan
    assert service.unified_validation_enabled
    assert not service.semantic_review_enabled
    assert len(client.calls) == 1


def test_consistency_failure_retried(
    original_plan,
    repaired_plan,
    development_plan,
    agent_spec,
):
    invalid = invalid_interface_plan(repaired_plan)

    client = FakeLLMClient(
        [
            invalid.model_dump(mode="json"),
            repaired_plan.model_dump(mode="json"),
        ]
    )

    service = ProjectPlanRepairService(
        client,
        enable_consistency_validation=True,
    )

    result = repair(
        service,
        original_plan,
        development_plan,
        agent_spec,
    )

    assert result.project_plan == repaired_plan
    assert result.attempts == 2
    assert len(client.calls) == 2

    messages = json.dumps(client.calls[1]["messages"])

    assert "interface_name_mismatch" in messages


def test_semantic_review_passes(
    original_plan,
    repaired_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        [
            repaired_plan.model_dump(mode="json"),
            clean_review(),
        ]
    )

    service = ProjectPlanRepairService(
        client,
        enable_semantic_review=True,
    )

    result = repair(
        service,
        original_plan,
        development_plan,
        agent_spec,
    )

    assert result.project_plan == repaired_plan
    assert result.attempts == 1
    assert service.semantic_review_enabled
    assert service.unified_validation_enabled
    assert len(client.calls) == 2


def test_semantic_blocking_retries_repair(
    original_plan,
    repaired_plan,
    development_plan,
    agent_spec,
):
    corrected = second_repair(repaired_plan)

    client = FakeLLMClient(
        [
            repaired_plan.model_dump(mode="json"),
            blocking_review(),
            corrected.model_dump(mode="json"),
            clean_review(),
        ]
    )

    service = ProjectPlanRepairService(
        client,
        enable_semantic_review=True,
    )

    result = repair(
        service,
        original_plan,
        development_plan,
        agent_spec,
    )

    assert result.project_plan == corrected
    assert result.attempts == 2
    assert result.retry_count == 1
    assert len(client.calls) == 4

    messages = json.dumps(client.calls[2]["messages"])

    assert "Required behavior remains incomplete" in messages


def test_warning_does_not_trigger_retry(
    original_plan,
    repaired_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        [
            repaired_plan.model_dump(mode="json"),
            warning_review(),
        ]
    )

    service = ProjectPlanRepairService(
        client,
        enable_semantic_review=True,
    )

    result = repair(
        service,
        original_plan,
        development_plan,
        agent_spec,
    )

    assert result.project_plan == repaired_plan
    assert result.attempts == 1
    assert len(client.calls) == 2


def test_invalid_interface_skips_semantic_review(
    original_plan,
    repaired_plan,
    development_plan,
    agent_spec,
):
    invalid = invalid_interface_plan(repaired_plan)

    client = FakeLLMClient(
        [
            invalid.model_dump(mode="json"),
            repaired_plan.model_dump(mode="json"),
            clean_review(),
        ]
    )

    service = ProjectPlanRepairService(
        client,
        enable_semantic_review=True,
    )

    result = repair(
        service,
        original_plan,
        development_plan,
        agent_spec,
    )

    assert result.project_plan == repaired_plan
    assert result.attempts == 2
    assert len(client.calls) == 3


def test_unchanged_plan_skips_semantic_review(
    original_plan,
    repaired_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        [
            original_plan.model_dump(mode="json"),
            repaired_plan.model_dump(mode="json"),
            clean_review(),
        ]
    )

    service = ProjectPlanRepairService(
        client,
        enable_semantic_review=True,
    )

    result = repair(
        service,
        original_plan,
        development_plan,
        agent_spec,
    )

    assert result.project_plan == repaired_plan
    assert result.attempts == 2
    assert len(client.calls) == 3

    messages = json.dumps(client.calls[1]["messages"])

    assert "unchanged" in messages


def test_changed_project_name_skips_review(
    original_plan,
    repaired_plan,
    development_plan,
    agent_spec,
):
    invalid = repaired_plan.model_dump(mode="json")

    invalid["project_name"] = "different_agent"

    client = FakeLLMClient(
        [
            invalid,
            repaired_plan.model_dump(mode="json"),
            clean_review(),
        ]
    )

    service = ProjectPlanRepairService(
        client,
        enable_semantic_review=True,
    )

    result = repair(
        service,
        original_plan,
        development_plan,
        agent_spec,
    )

    assert result.project_plan == repaired_plan
    assert result.attempts == 2
    assert len(client.calls) == 3


def test_semantic_service_failure_aborts(
    original_plan,
    repaired_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        [
            repaired_plan.model_dump(mode="json"),
            RuntimeError("Reviewer unavailable."),
        ]
    )

    service = ProjectPlanRepairService(
        client,
        enable_semantic_review=True,
    )

    with pytest.raises(
        ProjectPlanRepairError,
        match="Semantic review failed",
    ) as caught:
        repair(
            service,
            original_plan,
            development_plan,
            agent_spec,
        )

    assert isinstance(
        caught.value.__cause__,
        ProjectPlanSemanticReviewError,
    )

    assert len(client.calls) == 2


def test_semantic_repair_budget_exhausted(
    original_plan,
    repaired_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        [
            repaired_plan.model_dump(mode="json"),
            blocking_review(),
            second_repair(repaired_plan).model_dump(mode="json"),
            blocking_review(),
        ]
    )

    service = ProjectPlanRepairService(
        client,
        enable_semantic_review=True,
        max_attempts=2,
    )

    with pytest.raises(
        ProjectPlanRepairError,
        match="after 2 attempt",
    ) as caught:
        repair(
            service,
            original_plan,
            development_plan,
            agent_spec,
        )

    assert isinstance(
        caught.value.__cause__,
        ProjectPlanValidationError,
    )

    assert len(client.calls) == 4


def test_review_retry_budget_independent(
    original_plan,
    repaired_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        [
            repaired_plan.model_dump(mode="json"),
            {},
            clean_review(),
        ]
    )

    service = ProjectPlanRepairService(
        client,
        enable_semantic_review=True,
        max_attempts=1,
        max_review_attempts=2,
    )

    result = repair(
        service,
        original_plan,
        development_plan,
        agent_spec,
    )

    assert result.attempts == 1
    assert len(client.calls) == 3


def test_review_receives_original_context(
    original_plan,
    repaired_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        [
            repaired_plan.model_dump(mode="json"),
            clean_review(),
        ]
    )

    service = ProjectPlanRepairService(
        client,
        enable_semantic_review=True,
    )

    repair(
        service,
        original_plan,
        development_plan,
        agent_spec,
    )

    payload = json.loads(client.calls[1]["messages"][1]["content"])

    assert payload["user_request"] == REQUEST
    assert payload["development_plan"] == development_plan
    assert payload["agent_specification"] == agent_spec

    assert payload["project_plan"] == repaired_plan.model_dump(mode="json")


def test_repair_model_receives_original_context(
    original_plan,
    repaired_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient([repaired_plan.model_dump(mode="json")])

    service = ProjectPlanRepairService(
        client,
        enable_consistency_validation=True,
    )

    repair(
        service,
        original_plan,
        development_plan,
        agent_spec,
    )

    payload = json.loads(client.calls[0]["messages"][1]["content"])

    context = payload["generation_failure"]["original_development_context"]

    assert context["development_plan"] == development_plan

    assert context["agent_specification"] == agent_spec


@pytest.mark.parametrize(
    "missing_field",
    ["development_plan", "agent_spec"],
)
def test_semantic_review_requires_context(
    original_plan,
    development_plan,
    agent_spec,
    missing_field,
):
    client = FakeLLMClient([])

    service = ProjectPlanRepairService(
        client,
        enable_semantic_review=True,
    )

    arguments = {
        "request": REQUEST,
        "project_plan": original_plan,
        "failure_evidence": FAILURE_EVIDENCE,
        "development_plan": development_plan,
        "agent_spec": agent_spec,
    }

    arguments.pop(missing_field)

    with pytest.raises(
        ValueError,
        match=missing_field,
    ):
        service.repair(**arguments)

    assert client.calls == []


def test_repair_inputs_not_modified(
    original_plan,
    repaired_plan,
    development_plan,
    agent_spec,
):
    original_snapshot = original_plan.model_dump(mode="json")

    development_snapshot = deepcopy(development_plan)
    spec_snapshot = deepcopy(agent_spec)
    evidence_snapshot = deepcopy(FAILURE_EVIDENCE)

    service = ProjectPlanRepairService(
        FakeLLMClient(
            [
                repaired_plan.model_dump(mode="json"),
                clean_review(),
            ]
        ),
        enable_semantic_review=True,
    )

    service.repair(
        request=REQUEST,
        project_plan=original_plan,
        failure_evidence=FAILURE_EVIDENCE,
        development_plan=development_plan,
        agent_spec=agent_spec,
    )

    assert original_plan.model_dump(mode="json") == original_snapshot

    assert development_plan == development_snapshot
    assert agent_spec == spec_snapshot
    assert FAILURE_EVIDENCE == evidence_snapshot


def test_review_token_configuration(
    original_plan,
    repaired_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        [
            repaired_plan.model_dump(mode="json"),
            clean_review(),
        ]
    )

    service = ProjectPlanRepairService(
        client,
        enable_semantic_review=True,
        max_output_tokens=8192,
        max_review_output_tokens=2048,
    )

    repair(
        service,
        original_plan,
        development_plan,
        agent_spec,
    )

    assert client.calls[0]["max_tokens"] == 8192
    assert client.calls[1]["max_tokens"] == 2048


@pytest.mark.parametrize(
    "flag",
    [
        "enable_consistency_validation",
        "enable_semantic_review",
    ],
)
@pytest.mark.parametrize(
    "value",
    [None, 1, "true"],
)
def test_invalid_validation_flags(flag, value):
    with pytest.raises(TypeError):
        ProjectPlanRepairService(
            FakeLLMClient([]),
            **{flag: value},
        )


@pytest.mark.parametrize(
    "adaptive",
    [False, True],
)
def test_controller_configures_validation(adaptive):
    generator = AutonomousProjectGenerator(
        FakeLLMClient([]),
        enable_adaptive_repair=adaptive,
        enable_semantic_review=True,
    )

    assert generator.unified_plan_validation_enabled
    assert generator.semantic_review_enabled

    assert generator._plan_repair_service.semantic_review_enabled


def test_controller_legacy_call_contract(
    original_plan,
    development_plan,
    agent_spec,
):
    generator = AutonomousProjectGenerator(FakeLLMClient([]))

    generator._plan_repair_service = Mock()

    generator._repair_project_plan(
        request=REQUEST,
        project_plan=original_plan,
        failure_evidence=FAILURE_EVIDENCE,
        development_plan=development_plan,
        agent_spec=agent_spec,
    )

    arguments = generator._plan_repair_service.repair.call_args.kwargs

    assert set(arguments) == {
        "request",
        "project_plan",
        "failure_evidence",
    }

    assert not generator.unified_plan_validation_enabled


@pytest.mark.parametrize(
    "adaptive",
    [False, True],
)
def test_controller_passes_context(
    original_plan,
    development_plan,
    agent_spec,
    adaptive,
):
    generator = AutonomousProjectGenerator(
        FakeLLMClient([]),
        enable_adaptive_repair=adaptive,
        enable_semantic_review=True,
    )

    generator._plan_repair_service = Mock()

    generator._repair_project_plan(
        request=REQUEST,
        project_plan=original_plan,
        failure_evidence=FAILURE_EVIDENCE,
        development_plan=development_plan,
        agent_spec=agent_spec,
    )

    arguments = generator._plan_repair_service.repair.call_args.kwargs

    assert arguments["request"] == REQUEST

    assert arguments["development_plan"] == development_plan

    assert arguments["agent_spec"] == agent_spec
    assert arguments["project_plan"] == original_plan

    assert arguments["development_plan"] is not development_plan

    assert arguments["agent_spec"] is not agent_spec
    assert arguments["project_plan"] is not original_plan


@pytest.mark.parametrize(
    "adaptive",
    [False, True],
)
def test_controller_uses_real_repair_service(
    original_plan,
    repaired_plan,
    development_plan,
    agent_spec,
    adaptive,
):
    client = FakeLLMClient(
        [
            repaired_plan.model_dump(mode="json"),
            clean_review(),
        ]
    )

    generator = AutonomousProjectGenerator(
        client,
        enable_adaptive_repair=adaptive,
        enable_semantic_review=True,
    )

    result = generator._repair_project_plan(
        request=REQUEST,
        project_plan=original_plan,
        failure_evidence=FAILURE_EVIDENCE,
        development_plan=development_plan,
        agent_spec=agent_spec,
    )

    assert result.project_plan == repaired_plan
    assert result.attempts == 1
    assert len(client.calls) == 2
