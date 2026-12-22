from typing import Any

from backend.app.agents.planner.service import (
    MAX_AGENT_REQUIREMENT_LENGTH,
    PlannerService,
)
from backend.app.agents.state import AgentBuildState


def build_llm_planner_node(
    planner_service: PlannerService,
):
    """Create a LangGraph-compatible LLM Planner node."""

    def llm_planner_node(
        state: AgentBuildState,
    ) -> dict[str, Any]:
        request = state.get("request", "").strip()

        if len(request) < 10:
            raise ValueError("Agent requirement must contain at least 10 characters.")
        if len(request) > MAX_AGENT_REQUIREMENT_LENGTH:
            raise ValueError(
                f"Agent requirement cannot exceed {MAX_AGENT_REQUIREMENT_LENGTH} characters."
            )

        max_revisions = state.get("max_revisions", 2)
        if type(max_revisions) is not int or max_revisions < 0:
            raise ValueError("max_revisions must be a non-negative integer.")
        max_revisions = min(max_revisions, 3)

        # The service returns only after BOTH schema and evaluator checks pass.
        # It owns the single shared repair attempt for either failure type.
        plan_model, evaluation = planner_service.create_plan_with_evaluation(
            request
        )
        plan = plan_model.model_dump(mode="json")

        return {
            "plan": plan,
            "planner_evaluation": evaluation,
            "revision_count": 0,
            "max_revisions": max_revisions,
            "review_feedback": [],
        }

    return llm_planner_node
