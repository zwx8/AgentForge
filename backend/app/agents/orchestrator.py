from typing import Any

from backend.app.agents.runtime import (
    AgentRuntime,
    AgentRuntimeResult,
)
from backend.app.schemas.agent_spec import AgentSpecDefinition


class AgentOrchestrator:
    """
    Coordinate Agent execution lifecycle.

    Responsibilities:
        1. Start Agent execution.
        2. Resume execution after human approval.
        3. Manage Runtime lifecycle.

    Agent reasoning, tool execution and approval
    verification are delegated to AgentRuntime.
    """

    def __init__(
        self,
        runtime: AgentRuntime,
    ) -> None:
        self._runtime = runtime

    def run_agent(
        self,
        spec: AgentSpecDefinition | dict[str, Any],
        user_input: str,
    ) -> AgentRuntimeResult:
        """Start a new Agent execution."""

        return self._runtime.run(
            spec=spec,
            user_input=user_input,
        )

    def resume_agent(
        self,
        execution_id: str,
        approval_token: str,
    ) -> AgentRuntimeResult:
        """
        Resume a suspended Agent execution.

        Only execution ID and approval token are accepted.
        AgentSpec and tool arguments remain server-side.
        """

        return self._runtime.resume(
            execution_id=execution_id,
            approval_token=approval_token,
        )

    def close(self) -> None:
        """Close the underlying Runtime."""

        self._runtime.close()
