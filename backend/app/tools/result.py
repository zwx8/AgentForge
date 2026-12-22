from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ToolResult(BaseModel):
    """Normalized result returned by a tool executor."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str = Field(min_length=2, max_length=64)

    status: Literal["success", "failure"] = "success"

    output: Any = None

    error: str | None = None

    execution_time_ms: float = Field(default=0.0, ge=0)

    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @property
    def succeeded(self) -> bool:
        return self.status == "success"
