import hashlib
import re
from typing import Any

from pydantic import ValidationError

from backend.app.agents.generator import generate_project_files
from backend.app.agents.state import AgentBuildState
from backend.app.schemas.agent_spec import AgentSpecDefinition

# ---------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------


def _make_agent_name(request: str) -> str:
    """Convert a natural-language requirement into a valid AgentSpec name."""

    slug = re.sub(
        r"[^a-z0-9]+",
        "_",
        request.lower(),
    ).strip("_")

    if not slug:
        digest = hashlib.sha256(request.encode("utf-8")).hexdigest()[:8]

        return f"agent_{digest}"

    if not slug[0].isalpha():
        slug = f"agent_{slug}"

    return slug[:64].rstrip("_")


def _find_sensitive_fields(
    value: Any,
    path: str = "",
) -> list[str]:
    """Find credential-like field names recursively."""

    sensitive_names = {
        "api_key",
        "password",
        "secret",
        "access_token",
        "refresh_token",
    }

    found: list[str] = []

    if isinstance(value, dict):
        for key, item in value.items():
            current_path = f"{path}.{key}" if path else key

            if key.lower() in sensitive_names:
                found.append(current_path)

            found.extend(_find_sensitive_fields(item, current_path))

    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(
                _find_sensitive_fields(
                    item,
                    f"{path}[{index}]",
                )
            )

    return found


# ---------------------------------------------------------
# Agent 1: Planner
# ---------------------------------------------------------


def planner_node(
    state: AgentBuildState,
) -> dict[str, Any]:
    """
    Analyze the user's requirement and produce a structured plan.

    Phase 3.1 uses deterministic rules.
    Phase 3.2 will replace this implementation with an LLM.
    """

    request = state.get("request", "").strip()

    if len(request) < 10:
        raise ValueError("Agent requirement must contain at least 10 characters.")

    if len(request) > 1000:
        raise ValueError("Agent requirement cannot exceed 1000 characters.")

    normalized = request.lower()

    retrieval_enabled = any(
        keyword in normalized
        for keyword in (
            "知识库",
            "文档",
            "检索",
            "rag",
            "向量",
        )
    )

    rerank_enabled = any(
        keyword in normalized
        for keyword in (
            "重排序",
            "rerank",
            "reranking",
        )
    )

    long_term_memory = any(
        keyword in normalized
        for keyword in (
            "长期记忆",
            "长期保存",
            "跨会话",
            "long-term memory",
        )
    )

    external_api_required = any(
        keyword in normalized
        for keyword in (
            "内部api",
            "企业api",
            "内部接口",
            "调用api",
            "调用接口",
        )
    )

    plan = {
        "agent_name": _make_agent_name(request),
        "goal": request,
        "features": {
            "retrieval_enabled": retrieval_enabled,
            "rerank_enabled": rerank_enabled,
            "long_term_memory": long_term_memory,
            "external_api_required": external_api_required,
        },
        "tool_requirements": (["enterprise_api"] if external_api_required else []),
        "require_approval_for_side_effects": True,
    }

    max_revisions = state.get("max_revisions", 2)

    if not isinstance(max_revisions, int) or max_revisions < 0:
        raise ValueError("max_revisions must be a non-negative integer.")

    return {
        "plan": plan,
        "revision_count": 0,
        "max_revisions": min(max_revisions, 3),
        "review_feedback": [],
    }


# ---------------------------------------------------------
# Agent 2: Architect
# ---------------------------------------------------------


def architect_node(
    state: AgentBuildState,
) -> dict[str, Any]:
    """
    Transform the Planner's output into a validated AgentSpec structure.
    """

    plan = state["plan"]
    features = plan["features"]

    spec = {
        "schema_version": "1.0",
        "name": plan["agent_name"],
        "goal": plan["goal"],
        "model": {
            "provider": "openai_compatible",
            "model": "your-model-name",
            "temperature": 0.2,
            "max_output_tokens": 2048,
        },
        "tools": [],
        "retrieval": {
            "enabled": features["retrieval_enabled"],
            "top_k": 5,
            "rerank": features["rerank_enabled"],
        },
        "memory": {
            "conversation_memory": True,
            "long_term_memory": features["long_term_memory"],
        },
        "runtime": {
            "max_steps": 8,
            "max_tool_calls": 8,
            "timeout_seconds": 120,
            "require_approval_for_side_effects": (
                plan.get("require_approval_for_side_effects", True)
            ),
        },
    }

    return {"agent_spec": spec}


# ---------------------------------------------------------
# Agent 3: Generator
# ---------------------------------------------------------


def generator_node(
    state: AgentBuildState,
) -> dict[str, Any]:
    """
    Generate a standalone Agent project from AgentSpec.
    """

    spec = state.get("agent_spec")
    plan = state.get("plan", {})

    if not isinstance(spec, dict):
        raise ValueError("Generator requires a valid AgentSpec dictionary.")

    if not isinstance(plan, dict):
        raise ValueError("Generator requires a valid Planner output.")

    generated_files = generate_project_files(
        spec=spec,
        plan=plan,
    )

    return {
        "generated_files": generated_files,
    }


# ---------------------------------------------------------
# Agent 4: Reviewer
# ---------------------------------------------------------


def reviewer_node(
    state: AgentBuildState,
) -> dict[str, Any]:
    """
    Review AgentSpec schema validity and basic security requirements.
    """
    spec = state.get("agent_spec", {})
    feedback: list[str] = []

    sensitive_fields = _find_sensitive_fields(spec)

    if sensitive_fields:
        feedback.append(
            "Credential-like fields must not be stored in AgentSpec: " + ", ".join(sensitive_fields)
        )

    try:
        validated_spec = AgentSpecDefinition.model_validate(spec)

        for tool in validated_spec.tools:
            if tool.status == "available":
                feedback.append(
                    f"Tool '{tool.name}' cannot be marked available "
                    "without trusted runtime registration."
                )

            if tool.side_effects and not tool.requires_approval:
                feedback.append(f"Tool '{tool.name}' must require human approval.")

        if not validated_spec.runtime.require_approval_for_side_effects:
            feedback.append("Side effects must require human approval.")

        normalized_spec = validated_spec.model_dump(mode="json")

    except ValidationError as exc:
        feedback.append("AgentSpec schema validation failed: " + str(exc)[:1000])
        normalized_spec = spec

    return {
        "agent_spec": normalized_spec,
        "review_feedback": feedback,
        "review_passed": len(feedback) == 0,
    }


def revision_node(
    state: AgentBuildState,
) -> dict[str, Any]:
    """
    Prepare a bounded revision attempt based on review feedback.
    """

    plan = dict(state["plan"])

    feedback = state.get("review_feedback", [])

    if not isinstance(feedback, list):
        raise ValueError("Review feedback must be a list.")

    revision_instructions = [
        item.strip() for item in feedback if isinstance(item, str) and item.strip()
    ]

    if not revision_instructions:
        raise ValueError("Revision requires valid review feedback.")

    # Security policy is controlled by AgentForge.
    plan["require_approval_for_side_effects"] = True

    return {
        "plan": plan,
        "revision_instructions": revision_instructions,
        "revision_count": state.get("revision_count", 0) + 1,
    }


# ---------------------------------------------------------
# Agent 5: Evaluator
# ---------------------------------------------------------


def evaluator_node(
    state: AgentBuildState,
) -> dict[str, Any]:
    """
    Evaluate the final AgentSpec and workflow result.
    """

    passed = state.get("review_passed", False)

    evaluation = {
        "passed": passed,
        "score": 100 if passed else 0,
        "checks": {
            "schema_validation": passed,
            "security_review": passed,
            "human_approval_policy": passed,
        },
        "feedback": state.get("review_feedback", []),
    }

    return {
        "evaluation": evaluation,
        "status": "completed" if passed else "failed",
    }


# ---------------------------------------------------------
# Conditional routing
# ---------------------------------------------------------


def route_after_review(
    state: AgentBuildState,
) -> str:
    """
    Route based on the review result.

    Successful review:
        Generate final artifacts.

    Failed review with remaining attempts:
        Retry architecture.

    Failed review without remaining attempts:
        Stop and evaluate failure.
    """

    if state.get("review_passed", False):
        return "generate"

    revision_count = state.get("revision_count", 0)
    max_revisions = state.get("max_revisions", 2)

    if revision_count < max_revisions:
        return "revise"

    return "evaluate"
