from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

ExecutionStatus = Literal[
    "completed",
    "approval_required",
    "failed",
]


class AgentExecutionRequest(BaseModel):
    """Request to start an Agent execution."""

    model_config = ConfigDict(extra="forbid")

    spec_id: UUID

    user_input: str = Field(
        min_length=1,
        max_length=10000,
    )

    @field_validator("user_input")
    @classmethod
    def validate_user_input(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("user_input cannot be empty.")

        return value


class AgentExecutionResumeRequest(BaseModel):
    """Request to resume an execution after approval."""

    model_config = ConfigDict(extra="forbid")

    execution_id: str = Field(
        min_length=1,
        max_length=128,
    )

    approval_token: str = Field(
        min_length=1,
        max_length=4096,
    )

    @field_validator("execution_id", "approval_token")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Value cannot be empty.")

        return value


class AgentExecutionResponse(BaseModel):
    """Normalized Agent execution response."""

    model_config = ConfigDict(extra="forbid")

    status: ExecutionStatus

    content: str

    execution_id: str

    steps: int = Field(default=0, ge=0)

    tool_calls: int = Field(default=0, ge=0)

    approval_request_id: str | None = None

    error: str | None = None
