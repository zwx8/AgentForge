from typing import Any

from backend.app.agents.planner.schemas import AgentPlan


def evaluate_plan(
    plan: AgentPlan | dict[str, Any],
) -> dict[str, Any]:
    """Evaluate structural and safety quality of a plan."""

    validated = plan if isinstance(plan, AgentPlan) else AgentPlan.model_validate(plan)

    checks = {
        "goal_present": len(validated.goal.strip()) >= 10,
        "rerank_requires_retrieval": (
            not validated.features.rerank_enabled or validated.features.retrieval_enabled
        ),
        "external_api_has_tool_requirement": (
            not validated.features.external_api_required or bool(validated.tool_requirements)
        ),
        "side_effects_require_approval": (validated.require_approval_for_side_effects),
        "implementation_steps_present": (len(validated.implementation_steps) >= 1),
        "tool_names_unique": (
            len(validated.tool_requirements)
            == len({item.name for item in validated.tool_requirements})
        ),
        "tool_descriptions_complete": all(
            item.name and item.purpose and item.description
            for item in validated.tool_requirements
        ),
        "side_effect_tools_require_approval": (
            not any(item.side_effects for item in validated.tool_requirements)
            or validated.require_approval_for_side_effects
        ),
    }

    passed_count = sum(checks.values())

    total_checks = len(checks)

    score = round(passed_count / total_checks * 100)

    feedback = [name for name, passed in checks.items() if not passed]

    return {
        "passed": all(checks.values()),
        "score": score,
        "checks": checks,
        "feedback": feedback,
    }
