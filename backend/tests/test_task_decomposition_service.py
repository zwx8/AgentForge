from __future__ import annotations

import json
from copy import deepcopy

import pytest

from backend.app.agents.generator.generation_failure import (
    FileGenerationFailure,
    GenerationAttemptFailure,
    GenerationFailureKind,
    ProjectGenerationFailureContext,
)
from backend.app.agents.generator.task_decomposition_service import (
    MAX_CONTEXT_BYTES,
    TaskDecompositionError,
    TaskDecompositionService,
)
from backend.app.schemas.project_plan import ProjectPlan
from backend.tests.test_project_planning_service import model_project_plan as model_project_plan
from backend.tests.test_task_decomposition import proposal as proposal


class Client:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat_json(self, messages, **kwargs):
        self.calls.append((deepcopy(messages), kwargs))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture
def arguments(model_project_plan):
    plan = ProjectPlan.model_validate(model_project_plan)
    kind = GenerationFailureKind.CONTENT_VALIDATION
    failure = FileGenerationFailure.create(
        path="custom_logic.py",
        failures=[
            GenerationAttemptFailure.create(
                attempt=1,
                kind=kind,
                feedback="[MISSING_INTERFACE] run",
                candidate_source="def other(): pass",
            )
        ],
    )
    context = ProjectGenerationFailureContext.create(
        request="Build a custom Agent.",
        project_plan=plan,
        failed_path="custom_logic.py",
        completed_files={},
        kind=kind,
        feedback="Missing interface",
        file_failure=failure,
    )
    return dict(
        request=context.request,
        development_plan={"goal": "Custom Agent"},
        agent_spec={"name": "custom_agent"},
        project_plan=plan,
        failure_context=context,
    )


def test_success(arguments, proposal):
    client = Client([proposal])
    result = TaskDecompositionService(client).decompose(**arguments)
    assert result.decomposition.subtask_paths == ["worker.py"]
    assert result.attempts == 1 and result.retry_count == 0
    payload = json.loads(client.calls[0][0][1]["content"])
    assert payload["user_request"] == arguments["request"]
    assert payload["generation_failure"]["file_failure"]["failures"][0]["candidate_source"]
    assert payload["development_plan"] == arguments["development_plan"]
    assert payload["agent_specification"] == arguments["agent_spec"]
    assert client.calls[0][1]["max_tokens"] == 8192


@pytest.mark.parametrize("bad", [None, [], {}, {"approved": True}])
def test_retry(arguments, proposal, bad):
    client = Client([bad, proposal])
    result = TaskDecompositionService(client).decompose(**arguments)
    assert result.retry_count == 1
    payload = json.loads(client.calls[1][0][1]["content"])
    assert payload["previous_validation_feedback"]


def test_wrong_target(arguments, proposal):
    bad = deepcopy(proposal)
    bad["target_path"] = "main.py"
    client = Client([bad, proposal])
    assert TaskDecompositionService(client).decompose(**arguments).attempts == 2


def test_exhaustion(arguments):
    client = Client([{}, {}])
    with pytest.raises(TaskDecompositionError, match="after 2"):
        TaskDecompositionService(client, max_attempts=2).decompose(**arguments)
    assert len(client.calls) == 2


def test_model_failure(arguments):
    client = Client([RuntimeError("offline")])
    with pytest.raises(TaskDecompositionError, match="Model request failed"):
        TaskDecompositionService(client).decompose(**arguments)
    assert len(client.calls) == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("request", "different"),
        ("request", ""),
        ("development_plan", []),
        ("agent_spec", None),
        ("project_plan", {}),
        ("failure_context", None),
    ],
)
def test_invalid_input(arguments, field, value):
    arguments[field] = value
    client = Client([])
    with pytest.raises((ValueError, TypeError)):
        TaskDecompositionService(client).decompose(**arguments)
    assert not client.calls


@pytest.mark.parametrize(
    "options",
    [
        {"max_attempts": 0},
        {"max_attempts": 4},
        {"max_attempts": True},
        {"max_output_tokens": 511},
        {"max_output_tokens": 16385},
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        TaskDecompositionService(Client([]), **options)


def test_context_limit(arguments):
    arguments["development_plan"] = {
        "large": "x" * (MAX_CONTEXT_BYTES + 1),
    }
    client = Client([])
    with pytest.raises(TaskDecompositionError, match="context exceeds"):
        TaskDecompositionService(client).decompose(**arguments)
    assert not client.calls


def test_response_limit(arguments, proposal):
    client = Client([{"large": "x" * 530000}, proposal])
    assert TaskDecompositionService(client).decompose(**arguments).attempts == 2


def test_snapshot(arguments, proposal):
    before = deepcopy(arguments)
    response_before = deepcopy(proposal)
    result = TaskDecompositionService(Client([proposal])).decompose(**arguments)
    result.decomposition.subtask_paths.clear()
    assert arguments == before
    assert proposal == response_before
