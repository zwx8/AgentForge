from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ToolDefinition(BaseModel):
    """Trusted runtime tool metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(
        min_length=2,
        max_length=64,
        pattern=r"^[a-z][a-z0-9_]*$",
    )

    description: str = Field(min_length=1, max_length=500)

    input_schema: dict[str, Any]

    requires_approval: bool = True

    timeout_seconds: int = Field(default=30, ge=1, le=600)


class BaseTool(ABC):
    """Abstract interface implemented by executable tools."""

    @property
    @abstractmethod
    def definition(self) -> ToolDefinition:
        """Return trusted tool metadata."""

    @abstractmethod
    def execute(self, arguments: dict[str, Any]) -> Any:
        """Execute the tool with validated arguments."""
