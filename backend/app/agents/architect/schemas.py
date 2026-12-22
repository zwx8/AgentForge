from pydantic import BaseModel, ConfigDict, Field


class ArchitectDecision(BaseModel):
    """Bounded architecture decisions produced by the LLM."""

    model_config = ConfigDict(extra="forbid")

    retrieval_top_k: int = Field(
        default=5,
        ge=1,
        le=50,
    )

    max_steps: int = Field(
        default=8,
        ge=1,
        le=50,
    )

    max_tool_calls: int = Field(
        default=8,
        ge=0,
        le=100,
    )

    timeout_seconds: int = Field(
        default=120,
        ge=1,
        le=600,
    )

    conversation_memory: bool = True
