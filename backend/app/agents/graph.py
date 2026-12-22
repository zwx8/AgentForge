from typing import Any

from langgraph.graph import END, START, StateGraph

from backend.app.agents.architect.node import (
    build_llm_architect_node,
)
from backend.app.agents.architect.service import ArchitectService
from backend.app.agents.nodes import (
    architect_node,
    evaluator_node,
    generator_node,
    planner_node,
    reviewer_node,
    revision_node,
    route_after_review,
)
from backend.app.agents.planner.node import (
    build_llm_planner_node,
)
from backend.app.agents.planner.service import PlannerService
from backend.app.agents.state import AgentBuildState
from backend.app.schemas.agent_spec import ModelConfig


def build_agent_graph(
    checkpointer=None,
    *,
    llm_client=None,
    planner_service=None,
    architect_llm_client=None,
    target_model: ModelConfig | dict[str, Any] | None = None,
):
    """
    Build the AgentForge multi-agent workflow.

    Without an injected LLM client:
        Use the original deterministic Planner.

    With an injected LLM client:
        Use the real LLM-powered Planner.
    """

    if llm_client is not None and planner_service is not None:
        raise ValueError("Provide either llm_client or planner_service, not both.")

    if llm_client is not None:
        planner_service = PlannerService(llm_client)

    selected_planner = (
        build_llm_planner_node(planner_service) if planner_service is not None else planner_node
    )

    # Select Architect implementation.
    if architect_llm_client is None:
        if target_model is not None:
            raise ValueError("target_model requires architect_llm_client.")

        selected_architect = architect_node

    else:
        if target_model is None:
            raise ValueError("LLM Architect requires an explicit target_model.")

        if llm_client is None and planner_service is None:
            raise ValueError("LLM Architect requires a structured LLM Planner.")

        normalized_target_model = (
            target_model
            if isinstance(target_model, ModelConfig)
            else ModelConfig.model_validate(target_model)
        )

        architect_service = ArchitectService(
            llm_client=architect_llm_client,
            target_model=normalized_target_model,
        )

        selected_architect = build_llm_architect_node(architect_service)

    workflow = StateGraph(AgentBuildState)

    # Register nodes.
    workflow.add_node("planner", selected_planner)
    workflow.add_node("architect", selected_architect)
    workflow.add_node("reviewer", reviewer_node)
    workflow.add_node("generator", generator_node)
    workflow.add_node("revision", revision_node)
    workflow.add_node("evaluator", evaluator_node)

    # Main execution path.
    workflow.add_edge(START, "planner")
    workflow.add_edge("planner", "architect")
    workflow.add_edge("architect", "reviewer")

    # Review and revision routing.
    workflow.add_conditional_edges(
        "reviewer",
        route_after_review,
        {
            "generate": "generator",
            "revise": "revision",
            "evaluate": "evaluator",
        },
    )

    # Failed reviews can return to architecture.
    workflow.add_edge("revision", "architect")

    # Generate artifacts only after successful review.
    workflow.add_edge("generator", "evaluator")

    # Finish.
    workflow.add_edge("evaluator", END)

    return workflow.compile(
        checkpointer=checkpointer,
    )
