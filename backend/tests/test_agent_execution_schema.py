from uuid import uuid4

import pytest
from pydantic import ValidationError

from backend.app.schemas.agent_execution import (
    AgentExecutionRequest,
    AgentExecutionResponse,
    AgentExecutionResumeRequest,
)


def test_execution_request_accepts_valid_data():
    payload = AgentExecutionRequest(
        spec_id=uuid4(),
        user_input="  Analyze this document.  ",
    )

    assert payload.user_input == "Analyze this document."


def test_execution_request_rejects_empty_input():
    with pytest.raises(ValidationError):
        AgentExecutionRequest(
            spec_id=uuid4(),
            user_input="   ",
        )


def test_execution_request_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        AgentExecutionRequest(
            spec_id=uuid4(),
            user_input="Test",
            runtime_config={},
        )


def test_resume_request_accepts_valid_data():
    payload = AgentExecutionResumeRequest(
        execution_id="execution-001",
        approval_token="token-001",
    )

    assert payload.execution_id == "execution-001"


def test_resume_request_rejects_empty_token():
    with pytest.raises(ValidationError):
        AgentExecutionResumeRequest(
            execution_id="execution-001",
            approval_token=" ",
        )


def test_execution_response_accepts_completed_result():
    response = AgentExecutionResponse(
        status="completed",
        content="Completed.",
        execution_id="execution-001",
        steps=2,
        tool_calls=1,
    )

    assert response.status == "completed"


def test_execution_response_accepts_approval_required():
    response = AgentExecutionResponse(
        status="approval_required",
        content="Approval required.",
        execution_id="execution-001",
        approval_request_id="approval-001",
    )

    assert response.approval_request_id == "approval-001"


def test_execution_response_rejects_unknown_status():
    with pytest.raises(ValidationError):
        AgentExecutionResponse(
            status="running",
            content="Running.",
            execution_id="execution-001",
        )
