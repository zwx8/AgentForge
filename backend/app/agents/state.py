from typing import Any, Literal, TypedDict


class AgentBuildState(TypedDict, total=False):
    """
    Shared state for the AgentForge multi-agent workflow.

    Each LangGraph node reads the state and returns
    only the fields it wants to update.
    """

    # Original user requirement
    request: str

    # Planner output
    plan: dict[str, Any]
    planner_evaluation: dict[str, Any]

    # Architect output
    agent_spec: dict[str, Any]

    # Generated project files
    generated_files: dict[str, str]

    # Reviewer output
    review_feedback: list[str]
    review_passed: bool
    # Revision instructions passed to Architect
    revision_instructions: list[str]

    # Retry control
    revision_count: int
    max_revisions: int

    # Evaluator output
    evaluation: dict[str, Any]

    # Workflow status
    status: Literal["completed", "failed"]
