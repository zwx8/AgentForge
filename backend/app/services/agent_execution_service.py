from uuid import UUID

from backend.app.agents.runtime import (
    AgentRuntime,
    AgentRuntimeResult,
)
from backend.app.services.agent_spec_service import AgentSpecService


class AgentSpecNotFoundError(Exception):
    """Raised when the requested AgentSpec does not exist."""


class AgentExecutionService:
    """
    Connect persisted AgentSpecs to the AgentRuntime.

    Responsibilities:
    1. Load the current AgentSpec from the database.
    2. Start an execution using the trusted server-side specification.
    3. Resume an execution using its existing server-side state.
    """

    def __init__(
        self,
        *,
        agent_spec_service: AgentSpecService,
        runtime: AgentRuntime,
    ) -> None:
        self._agent_spec_service = agent_spec_service
        self._runtime = runtime

    def execute(
        self,
        spec_id: UUID,
        user_input: str,
    ) -> AgentRuntimeResult:
        """Execute an existing AgentSpec."""

        if not isinstance(user_input, str) or not user_input.strip():
            raise ValueError("user_input cannot be empty.")

        record = self._agent_spec_service.get(spec_id)

        if record is None:
            raise AgentSpecNotFoundError(f"AgentSpec '{spec_id}' was not found.")

        # Always use the persisted server-side AgentSpec.
        return self._runtime.run(
            record.spec,
            user_input.strip(),
        )

    def resume(
        self,
        execution_id: str,
        approval_token: str,
    ) -> AgentRuntimeResult:
        """Resume an execution after human approval."""

        if not isinstance(execution_id, str) or not execution_id.strip():
            raise ValueError("execution_id cannot be empty.")

        if not isinstance(approval_token, str) or not approval_token.strip():
            raise ValueError("approval_token cannot be empty.")

        # AgentSpec is deliberately not accepted from the client.
        return self._runtime.resume(
            execution_id=execution_id,
            approval_token=approval_token,
        )
