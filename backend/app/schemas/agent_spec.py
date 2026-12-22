from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ModelConfig(BaseModel):
    """Describes which model an Agent should use; credentials are never stored here."""

    model_config = ConfigDict(extra="forbid")

    provider: Literal[
        "openai_compatible",
        "qwen",
        "deepseek",
        "huawei_maas",
        "ollama",
    ] = "openai_compatible"
    model: str = Field(min_length=1, max_length=120)
    base_url: str | None = Field(default=None, max_length=500)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=2048, ge=1, le=32768)


class ToolSpec(BaseModel):
    """A declared tool requirement or registered runtime tool."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        min_length=2,
        max_length=64,
        pattern=r"^[a-z][a-z0-9_]*$",
        description="Unique snake_case tool name.",
    )

    description: str = Field(
        min_length=1,
        max_length=1000,
    )

    purpose: str = Field(default="", max_length=200)

    output_requirements: list[str] = Field(default_factory=list, max_length=20)

    side_effects: bool = False

    input_schema: dict[str, Any] = Field(
        default_factory=lambda: {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        }
    )

    # planned: the generated target Agent must implement this tool
    # available: implemented and registered in the target Agent runtime
    # unsupported: explicitly unsupported for a documented technical reason;
    #             absence from AgentForge's design preset catalog is not enough
    status: Literal[
        "planned",
        "available",
        "unsupported",
    ] = "planned"

    # Conservative default: tools require human approval.
    requires_approval: bool = True


class RetrievalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    top_k: int = Field(default=5, ge=1, le=50)
    rerank: bool = False


class MemoryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conversation_memory: bool = True
    long_term_memory: bool = False


class RuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_steps: int = Field(default=8, ge=1, le=50)
    max_tool_calls: int = Field(default=8, ge=0, le=100)
    timeout_seconds: int = Field(default=120, ge=1, le=600)
    require_approval_for_side_effects: bool = True


class AgentSpecDefinition(BaseModel):
    """Portable, validated intermediate representation of an Agent."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0", "1.1"] = "1.0"
    name: str = Field(min_length=2, max_length=64, pattern=r"^[a-z][a-z0-9_]*$")
    goal: str = Field(min_length=10, max_length=1000)
    model: ModelConfig
    tools: list[ToolSpec] = Field(default_factory=list, max_length=30)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)

    @model_validator(mode="after")
    def tool_names_must_be_unique(self) -> "AgentSpecDefinition":
        names = [tool.name for tool in self.tools]
        if len(names) != len(set(names)):
            raise ValueError("Tool names must be unique within an AgentSpec.")
        return self


class AgentSpecRecord(BaseModel):
    """Current snapshot plus stable identity metadata."""

    id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    current_version: int = Field(ge=1)
    spec: AgentSpecDefinition


class AgentSpecVersionSummary(BaseModel):
    version: int
    change_summary: str
    created_at: datetime


class AgentSpecVersionRecord(AgentSpecVersionSummary):
    agent_spec_id: UUID
    spec: AgentSpecDefinition


class AgentSpecUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_version: int = Field(ge=1)
    change_summary: str = Field(default="Updated AgentSpec", min_length=1, max_length=500)
    spec: AgentSpecDefinition


class AgentSpecRollbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_version: int = Field(ge=1)
    target_version: int = Field(ge=1)
