from pydantic import BaseModel, ConfigDict, Field, field_validator


class AgentBuildRequest(BaseModel):
    """Natural-language requirements for building a new Agent."""

    model_config = ConfigDict(extra="forbid")

    request: str = Field(
        ...,
        min_length=1,
        max_length=20000,
        description="Natural-language Agent development requirements.",
    )

    @field_validator("request", mode="before")
    @classmethod
    def validate_request(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("Agent build request must be a string.")

        value = value.strip()

        if not value:
            raise ValueError("Agent build request cannot be empty.")

        return value


class AgentBuildErrorResponse(BaseModel):
    """Public error response for a failed Agent build."""

    model_config = ConfigDict(extra="forbid")

    detail: str
