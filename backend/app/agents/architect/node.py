from typing import Any

from backend.app.agents.architect.service import ArchitectService
from backend.app.agents.state import AgentBuildState


def build_llm_architect_node(
    architect_service: ArchitectService,
):
    """Build an injectable LangGraph Architect node."""

    def llm_architect_node(
        state: AgentBuildState,
    ) -> dict[str, Any]:

        plan = state.get("plan")

        if not isinstance(plan, dict):
            raise ValueError("Architect requires a valid Planner result.")

        revision_instructions = state.get(
            "revision_instructions",
            [],
        )

        agent_spec = architect_service.create_agent_spec(
            plan,
            revision_instructions=revision_instructions,
        )

        return {
            "agent_spec": agent_spec,
        }

    return llm_architect_node
