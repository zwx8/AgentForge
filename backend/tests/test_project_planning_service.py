from __future__ import annotations

import json
from copy import deepcopy

import pytest

from backend.app.agents.generator.project_planning_prompt import (
    PROJECT_PLANNING_SYSTEM_PROMPT,
    build_project_planning_messages,
)
from backend.app.agents.generator.project_planning_service import (
    ProjectPlanningError,
    ProjectPlanningService,
)
from backend.app.schemas.project_plan import ProjectPlan


class FakeLLMClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat_json(
        self,
        messages,
        *,
        temperature=None,
        max_tokens=None,
        json_schema=None,
    ):
        self.calls.append(
            {
                "messages": deepcopy(messages),
                "temperature": temperature,
                "max_tokens": max_tokens,
                "json_schema": deepcopy(json_schema),
            }
        )

        if not self.responses:
            raise RuntimeError("No remaining fake responses.")

        response = self.responses.pop(0)

        if isinstance(response, Exception):
            raise response

        return deepcopy(response)


@pytest.fixture
def agent_spec():
    return {
        "schema_version": "1.1",
        "name": "custom_agent",
        "goal": "Implement custom user requirements.",
        "model": {
            "provider": "ollama",
            "model": "qwen3:4b-instruct",
            "base_url": None,
            "temperature": 0.2,
            "max_output_tokens": 2048,
        },
        "tools": [],
        "retrieval": {
            "enabled": False,
            "top_k": 5,
            "rerank": False,
        },
        "memory": {
            "conversation_memory": False,
            "long_term_memory": False,
        },
        "runtime": {
            "max_steps": 20,
            "max_tool_calls": 0,
            "timeout_seconds": 30,
            "require_approval_for_side_effects": True,
        },
    }


@pytest.fixture
def development_plan():
    return {
        "goal": "Develop a custom Agent.",
        "requirements": [
            "Process user input.",
            "Implement user-specific behavior.",
        ],
    }


@pytest.fixture
def model_project_plan():
    return {
        "schema_version": "1.0",
        "project_name": "custom_agent",
        "description": "A dynamically planned Agent.",
        "architecture_summary": ("A modular standalone Python application."),
        "entrypoint": "main.py",
        "files": [
            {
                "path": "main.py",
                "kind": "source",
                "purpose": "Application entrypoint.",
                "implementation_requirements": ["Start the application."],
                "depends_on": ["custom_logic.py"],
            },
            {
                "path": "custom_logic.py",
                "kind": "source",
                "purpose": "Implement custom behavior.",
                "implementation_requirements": ["Process user requirements."],
                "interfaces": [
                    {
                        "name": "run",
                        "signature": ("run(user_input: str) -> str"),
                        "description": "Run custom logic.",
                    }
                ],
            },
            {
                "path": "tests/test_custom_logic.py",
                "kind": "test",
                "purpose": "Verify application behavior.",
                "implementation_requirements": ["Test valid and invalid input."],
                "depends_on": ["custom_logic.py"],
            },
            {
                "path": "README.md",
                "kind": "documentation",
                "purpose": "Document application usage.",
                "implementation_requirements": ["Explain startup and testing."],
            },
        ],
        "dependencies": [],
        "acceptance_criteria": [
            "Application starts successfully.",
            "Custom behavior works correctly.",
            "Automated tests pass.",
        ],
    }


def test_prompt_contains_original_request(
    agent_spec,
    development_plan,
):
    messages = build_project_planning_messages(
        request="Build a custom scientific Agent.",
        plan=development_plan,
        agent_spec=agent_spec,
    )

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"

    payload = json.loads(messages[1]["content"])

    assert payload["user_request"] == ("Build a custom scientific Agent.")


def test_prompt_contains_development_context(
    agent_spec,
    development_plan,
):
    messages = build_project_planning_messages(
        request="Build an Agent.",
        plan=development_plan,
        agent_spec=agent_spec,
    )

    payload = json.loads(messages[1]["content"])

    assert payload["development_plan"] == development_plan

    assert payload["agent_specification"] == agent_spec


def test_prompt_contains_json_schema(
    agent_spec,
    development_plan,
):
    messages = build_project_planning_messages(
        request="Build an Agent.",
        plan=development_plan,
        agent_spec=agent_spec,
    )

    payload = json.loads(messages[1]["content"])

    assert payload["project_plan_schema"] == ProjectPlan.model_json_schema()


def test_prompt_supports_chinese(
    agent_spec,
    development_plan,
):
    messages = build_project_planning_messages(
        request="开发一个企业知识库智能助手。",
        plan=development_plan,
        agent_spec=agent_spec,
    )

    assert "开发一个企业知识库智能助手。" in messages[1]["content"]


def test_prompt_includes_validation_feedback(
    agent_spec,
    development_plan,
):
    messages = build_project_planning_messages(
        request="Build an Agent.",
        plan=development_plan,
        agent_spec=agent_spec,
        validation_feedback="Missing entrypoint.",
    )

    payload = json.loads(messages[1]["content"])

    assert payload["previous_validation_feedback"] == "Missing entrypoint."

    assert "revision_instruction" in payload


def test_prompt_does_not_require_fixed_templates():
    assert "NOT a template selection system" in PROJECT_PLANNING_SYSTEM_PROMPT

    assert "NOT a capability whitelist" in PROJECT_PLANNING_SYSTEM_PROMPT


def test_prompt_treats_planned_tools_as_target_project_implementation_requirements():
    assert 'status "planned" is a required capability' in PROJECT_PLANNING_SYSTEM_PROMPT
    assert "not a whitelist of tools that may be generated" in PROJECT_PLANNING_SYSTEM_PROMPT
    assert "target-Agent registration/dispatch" in PROJECT_PLANNING_SYSTEM_PROMPT


def test_generate_valid_project_plan(
    agent_spec,
    development_plan,
    model_project_plan,
):
    client = FakeLLMClient([model_project_plan])

    service = ProjectPlanningService(client)

    result = service.generate(
        request="Build a custom Agent.",
        plan=development_plan,
        agent_spec=agent_spec,
    )

    assert isinstance(result, ProjectPlan)
    assert result.file_count == 4
    assert result.entrypoint == "main.py"
    assert len(client.calls) == 1


def test_model_parameters(
    agent_spec,
    development_plan,
    model_project_plan,
):
    client = FakeLLMClient([model_project_plan])

    service = ProjectPlanningService(
        client,
        max_output_tokens=4096,
    )

    service.generate(
        request="Build an Agent.",
        plan=development_plan,
        agent_spec=agent_spec,
    )

    assert client.calls[0]["temperature"] == 0.1
    assert client.calls[0]["max_tokens"] == 4096
    assert client.calls[0]["json_schema"] == ProjectPlan.model_json_schema()


def test_validation_failure_retried(
    agent_spec,
    development_plan,
    model_project_plan,
):
    invalid = deepcopy(model_project_plan)
    invalid["entrypoint"] = "missing.py"

    client = FakeLLMClient([invalid, model_project_plan])

    result = ProjectPlanningService(client).generate(
        request="Build an Agent.",
        plan=development_plan,
        agent_spec=agent_spec,
    )

    assert result.entrypoint == "main.py"
    assert len(client.calls) == 2

    payload = json.loads(client.calls[1]["messages"][1]["content"])

    assert "Entrypoint is not a planned file" in payload["previous_validation_feedback"]
    assert all(call["json_schema"] == ProjectPlan.model_json_schema() for call in client.calls)


def test_model_failure_retried(
    agent_spec,
    development_plan,
    model_project_plan,
):
    client = FakeLLMClient(
        [
            RuntimeError("Temporary model failure."),
            model_project_plan,
        ]
    )

    result = ProjectPlanningService(client).generate(
        request="Build an Agent.",
        plan=development_plan,
        agent_spec=agent_spec,
    )

    assert result.file_count == 4
    assert len(client.calls) == 2


def test_retry_limit_enforced(
    agent_spec,
    development_plan,
):
    client = FakeLLMClient([{}, {}, {}])

    service = ProjectPlanningService(
        client,
        max_attempts=2,
    )

    with pytest.raises(
        ProjectPlanningError,
        match="after 2 attempt",
    ):
        service.generate(
            request="Build an Agent.",
            plan=development_plan,
            agent_spec=agent_spec,
        )

    assert len(client.calls) == 2


def test_failure_preserves_exception_cause(
    agent_spec,
    development_plan,
):
    client = FakeLLMClient([RuntimeError("Model unavailable.")])

    service = ProjectPlanningService(
        client,
        max_attempts=1,
    )

    with pytest.raises(ProjectPlanningError) as exc:
        service.generate(
            request="Build an Agent.",
            plan=development_plan,
            agent_spec=agent_spec,
        )

    assert isinstance(
        exc.value.__cause__,
        RuntimeError,
    )


@pytest.mark.parametrize(
    "response",
    [
        None,
        [],
        "invalid response",
        123,
        True,
    ],
)
def test_non_dictionary_response_rejected(
    agent_spec,
    development_plan,
    response,
):
    client = FakeLLMClient([response])

    service = ProjectPlanningService(
        client,
        max_attempts=1,
    )

    with pytest.raises(ProjectPlanningError):
        service.generate(
            request="Build an Agent.",
            plan=development_plan,
            agent_spec=agent_spec,
        )


@pytest.mark.parametrize(
    "user_request",
    ["", "   ", "a" * 20001],
)
def test_invalid_request_rejected(
    agent_spec,
    development_plan,
    user_request,
):
    client = FakeLLMClient([])

    with pytest.raises(ValueError):
        ProjectPlanningService(client).generate(
            request=user_request,
            plan=development_plan,
            agent_spec=agent_spec,
        )

    assert client.calls == []


def test_non_string_request_rejected(
    agent_spec,
    development_plan,
):
    client = FakeLLMClient([])

    with pytest.raises(TypeError):
        ProjectPlanningService(client).generate(
            request=None,
            plan=development_plan,
            agent_spec=agent_spec,
        )

    assert client.calls == []


def test_invalid_agent_spec_rejected(
    development_plan,
):
    client = FakeLLMClient([])

    with pytest.raises(
        ProjectPlanningError,
        match="Invalid Agent specification",
    ):
        ProjectPlanningService(client).generate(
            request="Build an Agent.",
            plan=development_plan,
            agent_spec={},
        )

    assert client.calls == []


def test_invalid_plan_type_rejected(agent_spec):
    client = FakeLLMClient([])

    with pytest.raises(TypeError):
        ProjectPlanningService(client).generate(
            request="Build an Agent.",
            plan=[],
            agent_spec=agent_spec,
        )

    assert client.calls == []


def test_non_serializable_context_rejected(agent_spec):
    client = FakeLLMClient([])

    with pytest.raises(
        ProjectPlanningError,
        match="JSON serializable",
    ):
        ProjectPlanningService(client).generate(
            request="Build an Agent.",
            plan={"invalid": object()},
            agent_spec=agent_spec,
        )

    assert client.calls == []


def test_context_size_limit(agent_spec):
    client = FakeLLMClient([])

    with pytest.raises(
        ProjectPlanningError,
        match="context exceeds size limit",
    ):
        ProjectPlanningService(client).generate(
            request="Build an Agent.",
            plan={"large": "x" * (129 * 1024)},
            agent_spec=agent_spec,
        )

    assert client.calls == []


def test_response_size_limit(
    agent_spec,
    development_plan,
):
    client = FakeLLMClient([{"large": "x" * (513 * 1024)}])

    service = ProjectPlanningService(
        client,
        max_attempts=1,
    )

    with pytest.raises(ProjectPlanningError) as exc:
        service.generate(
            request="Build an Agent.",
            plan=development_plan,
            agent_spec=agent_spec,
        )

    assert "exceeds size limit" in str(exc.value.__cause__)


def test_input_objects_not_mutated(
    agent_spec,
    development_plan,
    model_project_plan,
):
    original_spec = deepcopy(agent_spec)
    original_plan = deepcopy(development_plan)

    client = FakeLLMClient([model_project_plan])

    ProjectPlanningService(client).generate(
        request="Build an Agent.",
        plan=development_plan,
        agent_spec=agent_spec,
    )

    assert agent_spec == original_spec
    assert development_plan == original_plan


@pytest.mark.parametrize(
    "max_attempts",
    [0, 6, -1, True, 1.5],
)
def test_invalid_attempt_limits(max_attempts):
    with pytest.raises(ValueError):
        ProjectPlanningService(
            FakeLLMClient([]),
            max_attempts=max_attempts,
        )


@pytest.mark.parametrize(
    "max_output_tokens",
    [0, 511, 16385, True, 1024.5],
)
def test_invalid_token_limits(max_output_tokens):
    with pytest.raises(ValueError):
        ProjectPlanningService(
            FakeLLMClient([]),
            max_output_tokens=max_output_tokens,
        )


def test_invalid_llm_client_rejected():
    with pytest.raises(TypeError):
        ProjectPlanningService(object())


@pytest.mark.parametrize(
    "custom_module",
    [
        "retrieval_engine.py",
        "persistent_memory.py",
        "scientific_solver.py",
        "constraint_scheduler.py",
        "custom_domain_algorithm.py",
    ],
)
def test_dynamic_application_planning(
    agent_spec,
    development_plan,
    model_project_plan,
    custom_module,
):
    response = deepcopy(model_project_plan)

    response["files"][1]["path"] = custom_module

    response["files"][0]["depends_on"] = [custom_module]

    response["files"][2]["depends_on"] = [custom_module]

    client = FakeLLMClient([response])

    result = ProjectPlanningService(client).generate(
        request=f"Build an Agent using {custom_module}.",
        plan=development_plan,
        agent_spec=agent_spec,
    )

    assert custom_module in {file.path for file in result.files}


def test_semantic_rejection_preserves_repair_context(
    agent_spec,
    development_plan,
    model_project_plan,
):
    rejected = deepcopy(model_project_plan)
    rejected["description"] = "A plan with conflicting test expectations."
    issue = {
        "summary": "Contradictory test fixture.",
        "issues": [
            {
                "category": "test_coverage",
                "severity": "blocking",
                "affected_paths": ["custom_logic.py", "tests/test_custom_logic.py"],
                "description": "Fixture conflicts with expected outcome.",
                "evidence": "Input and expected output disagree.",
                "recommendation": "Align the fixture and expected outcome.",
            }
        ],
    }
    client = FakeLLMClient(
        [
            rejected,
            issue,
            {"description": model_project_plan["description"]},
            {"summary": "Accepted", "issues": []},
        ]
    )
    result = ProjectPlanningService(
        client,
        max_attempts=3,
        enable_semantic_review=True,
    ).generate(request="Build an Agent.", plan=development_plan, agent_spec=agent_spec)
    assert result.description == model_project_plan["description"]
    assert len(client.calls) == 4
    payload = json.loads(client.calls[2]["messages"][1]["content"])
    assert "Align the fixture" in payload["previous_validation_feedback"]
    assert "Input and expected output disagree" in payload["semantic_feedback_history"][0]
    assert payload["previous_project_plan"]["description"] == rejected["description"]


def test_semantic_feedback_history_is_bounded(agent_spec, development_plan):
    messages = build_project_planning_messages(
        request="Build an Agent.",
        plan=development_plan,
        agent_spec=agent_spec,
        validation_feedback="Current issue",
        semantic_feedback_history=["old", "previous", "current"],
    )
    payload = json.loads(messages[1]["content"])
    assert payload["semantic_feedback_history"] == ["previous", "current"]
