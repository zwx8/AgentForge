from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from backend.app.agents.runtime import (
    AgentRuntime,
    AgentRuntimeResult,
)
from backend.app.services.agent_execution_service import (
    AgentExecutionService,
    AgentSpecNotFoundError,
)


@pytest.fixture
def spec_service():
    return Mock()


@pytest.fixture
def runtime():
    return Mock(spec=AgentRuntime)


@pytest.fixture
def execution_service(spec_service, runtime):
    return AgentExecutionService(
        agent_spec_service=spec_service,
        runtime=runtime,
    )


def test_execution_service_starts_agent(
    execution_service,
    spec_service,
    runtime,
):
    spec_id = uuid4()
    spec = object()

    spec_service.get.return_value = SimpleNamespace(
        spec=spec,
    )

    expected = AgentRuntimeResult(
        status="completed",
        content="Agent execution completed.",
        execution_id="execution-001",
        steps=1,
        tool_calls=0,
    )

    runtime.run.return_value = expected

    result = execution_service.execute(
        spec_id,
        "Answer my question.",
    )

    assert result is expected

    spec_service.get.assert_called_once_with(spec_id)

    runtime.run.assert_called_once_with(
        spec,
        "Answer my question.",
    )


def test_execution_service_rejects_unknown_spec(
    execution_service,
    spec_service,
    runtime,
):
    spec_service.get.return_value = None

    with pytest.raises(AgentSpecNotFoundError):
        execution_service.execute(
            uuid4(),
            "Answer my question.",
        )

    runtime.run.assert_not_called()


def test_execution_service_rejects_empty_input(
    execution_service,
    spec_service,
    runtime,
):
    with pytest.raises(ValueError, match="cannot be empty"):
        execution_service.execute(
            uuid4(),
            "   ",
        )

    spec_service.get.assert_not_called()
    runtime.run.assert_not_called()


def test_execution_service_resumes_execution(
    execution_service,
    runtime,
):
    expected = AgentRuntimeResult(
        status="completed",
        content="Approved execution completed.",
        execution_id="execution-001",
        steps=2,
        tool_calls=1,
    )

    runtime.resume.return_value = expected

    result = execution_service.resume(
        execution_id="execution-001",
        approval_token="approved-token",
    )

    assert result is expected

    runtime.resume.assert_called_once_with(
        execution_id="execution-001",
        approval_token="approved-token",
    )


def test_execution_service_rejects_empty_approval_token(
    execution_service,
    runtime,
):
    with pytest.raises(ValueError, match="approval_token"):
        execution_service.resume(
            execution_id="execution-001",
            approval_token=" ",
        )

    runtime.resume.assert_not_called()
