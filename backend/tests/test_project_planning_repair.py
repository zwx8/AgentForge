from __future__ import annotations

import json
from copy import deepcopy

import pytest

from backend.app.agents.generator.project_planning_prompt import (
    build_project_planning_messages,
    build_project_repair_messages,
)
from backend.app.agents.generator.project_planning_service import (
    ProjectPlanningError,
    ProjectPlanningService,
)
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


def test_initial_prompt_has_no_previous_plan(
    agent_spec,
    development_plan,
):
    messages = build_project_planning_messages(
        request="Build a custom Agent.",
        plan=development_plan,
        agent_spec=agent_spec,
    )

    payload = json.loads(messages[-1]["content"])

    assert "previous_project_plan" not in payload
    assert "previous_validation_feedback" not in payload


def test_repair_prompt_contains_previous_plan(
    agent_spec,
    development_plan,
    model_project_plan,
):
    messages = build_project_planning_messages(
        request="Build a custom Agent.",
        plan=development_plan,
        agent_spec=agent_spec,
        validation_feedback="Invalid entrypoint.",
        previous_project_plan=model_project_plan,
    )

    payload = json.loads(messages[-1]["content"])

    assert payload["previous_project_plan"] == model_project_plan

    assert payload["previous_validation_feedback"] == "Invalid entrypoint."

    assert "Preserve all valid engineering semantics" in (payload["revision_instruction"])
    assert "add-vs-narrow" in payload["revision_instruction"]


def test_structured_repair_messages_prefer_convergence(
    agent_spec,
    development_plan,
    model_project_plan,
):
    messages = build_project_repair_messages(
        request="Build a custom Agent.",
        plan=development_plan,
        agent_spec=agent_spec,
        validation_feedback="blocking: unimplemented tool crm_sync_apply",
        previous_project_plan=model_project_plan,
        repair_attempt=2,
    )
    assert "complete fix path" in messages[0]["content"]
    payload = json.loads(messages[-1]["content"])
    assert payload["repair_attempt"] == 2
    assert "remove unimplemented claims" in payload["revision_instruction"]


def test_feedback_without_previous_plan(
    agent_spec,
    development_plan,
):
    messages = build_project_planning_messages(
        request="Build a custom Agent.",
        plan=development_plan,
        agent_spec=agent_spec,
        validation_feedback="Invalid JSON response.",
    )

    payload = json.loads(messages[-1]["content"])

    assert "previous_project_plan" not in payload
    assert "previous_validation_feedback" in payload


def test_repair_prompt_preserves_original_request(
    agent_spec,
    development_plan,
    model_project_plan,
):
    request = "开发一个实验室设备排程 Agent。"

    messages = build_project_planning_messages(
        request=request,
        plan=development_plan,
        agent_spec=agent_spec,
        validation_feedback="Invalid entrypoint.",
        previous_project_plan=model_project_plan,
    )

    payload = json.loads(messages[-1]["content"])

    assert payload["user_request"] == request
    assert payload["development_plan"] == development_plan
    assert payload["agent_specification"] == agent_spec


@pytest.mark.parametrize(
    "error_kind",
    [
        "entrypoint",
        "requirements",
        "file_kind",
        "cycle",
    ],
)
def test_service_repairs_previous_plan(
    agent_spec,
    development_plan,
    model_project_plan,
    error_kind,
):
    invalid = deepcopy(model_project_plan)

    if error_kind == "entrypoint":
        invalid["entrypoint"] = "missing.py"

    elif error_kind == "requirements":
        invalid["files"][0].pop("implementation_requirements")

    elif error_kind == "file_kind":
        invalid["files"][0]["kind"] = "python"

    elif error_kind == "cycle":
        invalid["files"][1]["depends_on"] = ["main.py"]

    client = FakeLLMClient(
        [
            invalid,
            {"replace_files": [deepcopy(model_project_plan["files"][1])]}
            if error_kind == "cycle" else deepcopy(model_project_plan),
        ]
    )

    result = ProjectPlanningService(client).generate(
        request="Build a custom Agent.",
        plan=development_plan,
        agent_spec=agent_spec,
    )

    assert len(client.calls) == 2

    first_payload = json.loads(client.calls[0]["messages"][-1]["content"])

    second_payload = json.loads(client.calls[1]["messages"][-1]["content"])

    assert "previous_project_plan" not in first_payload

    assert second_payload["previous_project_plan"] == invalid

    assert second_payload["previous_validation_feedback"]

    assert result.entrypoint == (model_project_plan["entrypoint"])


def test_service_uses_latest_failed_plan(
    agent_spec,
    development_plan,
    model_project_plan,
):
    first = deepcopy(model_project_plan)
    first["entrypoint"] = "missing.py"

    second = deepcopy(model_project_plan)
    second["files"][0].pop("implementation_requirements")

    client = FakeLLMClient(
        [
            first,
            second,
            deepcopy(model_project_plan),
        ]
    )

    service = ProjectPlanningService(
        client,
        max_attempts=3,
    )

    service.generate(
        request="Build a custom Agent.",
        plan=development_plan,
        agent_spec=agent_spec,
    )

    assert len(client.calls) == 3

    payload = json.loads(client.calls[2]["messages"][-1]["content"])

    assert payload["previous_project_plan"] == second


def test_service_preserves_strict_validation(
    agent_spec,
    development_plan,
    model_project_plan,
):
    invalid = deepcopy(model_project_plan)
    invalid["entrypoint"] = "missing.py"

    client = FakeLLMClient(
        [
            invalid,
            invalid,
        ]
    )

    service = ProjectPlanningService(
        client,
        max_attempts=2,
    )

    with pytest.raises(ProjectPlanningError):
        service.generate(
            request="Build a custom Agent.",
            plan=development_plan,
            agent_spec=agent_spec,
        )

    assert len(client.calls) == 2


def test_service_omits_oversized_repair_context(
    agent_spec,
    development_plan,
    model_project_plan,
):
    invalid = deepcopy(model_project_plan)

    invalid["description"] = "x" * (72 * 1024)

    client = FakeLLMClient(
        [
            invalid,
            deepcopy(model_project_plan),
        ]
    )

    ProjectPlanningService(client).generate(
        request="Build a custom Agent.",
        plan=development_plan,
        agent_spec=agent_spec,
    )

    payload = json.loads(client.calls[1]["messages"][-1]["content"])

    assert "previous_project_plan" not in payload
    assert "previous_validation_feedback" in payload


def test_service_repairs_normalized_plan(
    agent_spec,
    development_plan,
    model_project_plan,
):
    invalid = deepcopy(model_project_plan)

    invalid["entrypoint"] = "missing.py"

    invalid["dependencies"] = [
        {
            "name": "ollama",
            "description": "Connect to local LLM.",
        }
    ]

    client = FakeLLMClient(
        [
            invalid,
            deepcopy(model_project_plan),
        ]
    )

    ProjectPlanningService(client).generate(
        request="Build a custom Agent.",
        plan=development_plan,
        agent_spec=agent_spec,
    )

    payload = json.loads(client.calls[1]["messages"][-1]["content"])

    dependency = payload["previous_project_plan"]["dependencies"][0]

    assert dependency["purpose"] == ("Connect to local LLM.")

    assert "description" not in dependency


def test_repair_does_not_mutate_original_response(
    agent_spec,
    development_plan,
    model_project_plan,
):
    invalid = deepcopy(model_project_plan)
    invalid["entrypoint"] = "missing.py"

    original = deepcopy(invalid)

    client = FakeLLMClient(
        [
            invalid,
            deepcopy(model_project_plan),
        ]
    )

    ProjectPlanningService(client).generate(
        request="Build a custom Agent.",
        plan=development_plan,
        agent_spec=agent_spec,
    )

    assert invalid == original
