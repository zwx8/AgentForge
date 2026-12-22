from unittest.mock import Mock

import pytest

from backend.app.agents.orchestrator import AgentOrchestrator
from backend.app.agents.runtime import (
    AgentRuntime,
    AgentRuntimeResult,
)


@pytest.fixture
def runtime():
    return Mock(spec=AgentRuntime)


@pytest.fixture
def orchestrator(runtime):
    return AgentOrchestrator(runtime)


def test_orchestrator_starts_agent_execution(
    runtime,
    orchestrator,
):
    spec = {"name": "test_agent"}
    user_input = "Complete a test task."

    expected = AgentRuntimeResult(
        status="completed",
        content="Task completed.",
        execution_id="execution-001",
    )

    runtime.run.return_value = expected

    result = orchestrator.run_agent(
        spec=spec,
        user_input=user_input,
    )

    runtime.run.assert_called_once_with(
        spec=spec,
        user_input=user_input,
    )

    assert result is expected
    assert result.status == "completed"


def test_orchestrator_returns_approval_required(
    runtime,
    orchestrator,
):
    expected = AgentRuntimeResult(
        status="approval_required",
        content="Human approval required.",
        execution_id="execution-002",
        approval_request_id="approval-001",
    )

    runtime.run.return_value = expected

    result = orchestrator.run_agent(
        spec={"name": "test_agent"},
        user_input="Execute protected operation.",
    )

    assert result.status == "approval_required"
    assert result.approval_request_id == "approval-001"


def test_orchestrator_returns_failed_execution(
    runtime,
    orchestrator,
):
    expected = AgentRuntimeResult(
        status="failed",
        content="Agent execution failed.",
        execution_id="execution-003",
        error="Simulated failure.",
    )

    runtime.run.return_value = expected

    result = orchestrator.run_agent(
        spec={"name": "test_agent"},
        user_input="Execute task.",
    )

    assert result.status == "failed"
    assert result.error == "Simulated failure."


def test_orchestrator_resumes_approved_execution(
    runtime,
    orchestrator,
):
    execution_id = "execution-004"
    approval_token = "approved-token"

    expected = AgentRuntimeResult(
        status="completed",
        content="Approved task completed.",
        execution_id=execution_id,
        tool_calls=1,
    )

    runtime.resume.return_value = expected

    result = orchestrator.resume_agent(
        execution_id=execution_id,
        approval_token=approval_token,
    )

    runtime.resume.assert_called_once_with(
        execution_id=execution_id,
        approval_token=approval_token,
    )

    assert result is expected
    assert result.status == "completed"


def test_orchestrator_does_not_accept_agentspec_on_resume(
    runtime,
    orchestrator,
):
    runtime.resume.return_value = AgentRuntimeResult(
        status="completed",
        content="Resumed.",
        execution_id="execution-005",
    )

    orchestrator.resume_agent(
        execution_id="execution-005",
        approval_token="approved-token",
    )

    runtime.resume.assert_called_once()

    _, kwargs = runtime.resume.call_args

    assert "spec" not in kwargs
    assert "agent_spec" not in kwargs


def test_orchestrator_closes_runtime(
    runtime,
    orchestrator,
):
    orchestrator.close()

    runtime.close.assert_called_once_with()
