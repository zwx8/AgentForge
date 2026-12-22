import hashlib
import json
import logging
import re
from typing import Any

from pydantic import ValidationError

from backend.app.agents.planner.evaluator import evaluate_plan
from backend.app.agents.planner.prompts import (
    PLANNER_REPAIR_PROMPT,
    PLANNER_SYSTEM_PROMPT,
)
from backend.app.agents.planner.schemas import AgentPlan
from backend.app.agents.planner.semantic_reviewer import (
    PlanSemanticReviewer,
    PlanSemanticReviewError,
)
from backend.app.llm.base import LLMClient, LLMResponseError


logger = logging.getLogger(__name__)

MAX_AGENT_REQUIREMENT_LENGTH = 5000

def _compact_schema(value: Any) -> Any:
    """Remove annotations only; preserve property names and validation keywords."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key in {"title", "description", "examples"}:
                continue
            if key in {"properties", "$defs", "patternProperties"} and isinstance(item, dict):
                result[key] = {name: _compact_schema(spec) for name, spec in item.items()}
            else:
                result[key] = _compact_schema(item)
        return result
    if isinstance(value, list):
        return [_compact_schema(item) for item in value]
    return value

def _planner_system_prompt() -> str:
    return PLANNER_SYSTEM_PROMPT + "\n\nAgentPlan JSON Schema (validation contract):\n" + json.dumps(
        _compact_schema(AgentPlan.model_json_schema()), ensure_ascii=False, separators=(",", ":")
    )


class PlannerOutputError(RuntimeError):
    """Raised when the Planner cannot produce a valid AgentPlan."""


class _PlanEvaluationError(ValueError):
    """Internal error used to route evaluator failures through the shared repair."""

    def __init__(self, evaluation: dict[str, Any]) -> None:
        self.evaluation = evaluation
        failed_checks = evaluation.get("feedback", [])
        super().__init__("Evaluator rejected the plan: " + ", ".join(failed_checks))


class _PlanSemanticError(ValueError):
    """Internal error used to route semantic review failures through the shared repair."""

    def __init__(self, review: dict[str, Any]) -> None:
        self.review = review
        issues = review.get("issues", [])
        details = [
            f"{item.get('category')}: {item.get('description')}"
            for item in issues
            if isinstance(item, dict) and item.get("severity") == "blocking"
        ]
        super().__init__(
            "Plan semantic review rejected the plan: "
            + ("; ".join(details) if details else review.get("summary", "failed"))
        )


def _fallback_agent_name(request: str) -> str:
    """Generate a deterministic ASCII identifier."""

    digest = hashlib.sha256(request.encode("utf-8")).hexdigest()[:12]
    return f"agent_{digest}"


class PlannerService:
    """Generate, validate, semantically review, and repair structured Agent plans."""

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        max_output_tokens: int = 1800,
        enable_semantic_review: bool = False,
        semantic_review_output_tokens: int = 1400,
    ) -> None:
        self._llm_client = llm_client
        if max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive.")
        self._max_output_tokens = max_output_tokens
        self._semantic_reviewer = (
            PlanSemanticReviewer(
                llm_client,
                max_output_tokens=semantic_review_output_tokens,
            )
            if enable_semantic_review
            else None
        )

    def _normalize_payload(self, payload: dict, request: str) -> dict:
        normalized = dict(payload)
        agent_name = normalized.get("agent_name")
        if not isinstance(agent_name, str) or not re.fullmatch(
            r"[a-z][a-z0-9_]{1,63}",
            agent_name,
        ):
            normalized["agent_name"] = _fallback_agent_name(request)

        # Security policy is controlled by AgentForge, not by the LLM.
        normalized["require_approval_for_side_effects"] = True
        return normalized

    def create_plan(self, request: str) -> AgentPlan:
        """Backward-compatible API returning only the validated AgentPlan."""
        plan, _ = self.create_plan_with_evaluation(request)
        return plan

    def create_plan_with_evaluation(
        self,
        request: str,
    ) -> tuple[AgentPlan, dict[str, Any]]:
        """Generate a plan and run all enabled checks with one shared repair.

        Order: Pydantic Schema -> Python Evaluator -> optional LLM semantic review.
        Any failure consumes the same single repair attempt. After repair, all
        enabled checks run again. A second failure is terminal.
        """
        request = request.strip()
        if len(request) < 10:
            raise ValueError("Agent requirement must contain at least 10 characters.")
        if len(request) > MAX_AGENT_REQUIREMENT_LENGTH:
            raise ValueError(
                f"Agent requirement cannot exceed {MAX_AGENT_REQUIREMENT_LENGTH} characters."
            )

        messages = [
            {"role": "system", "content": _planner_system_prompt()},
            {
                "role": "user",
                "content": (
                    "请分析以下用户需求：\n"
                    + json.dumps({"requirement": request}, ensure_ascii=False)
                ),
            },
        ]

        last_error: Exception | None = None

        # Exactly two plan generations at most: initial generation + one repair.
        # Exactly two plan generations at most: initial generation + one repair.
        for attempt in range(2):
            response_received = False

            try:
                raw = self._llm_client.chat_json(
                    messages,
                    temperature=0.1,
                    max_tokens=self._max_output_tokens,
                    json_schema=AgentPlan.model_json_schema(),
                )
                response_received = True


                # 1. Validate JSON root.
                if not isinstance(raw, dict):
                    raise TypeError(
                        "Planner output must be a JSON object."
                    )

                # 2. Normalize platform-controlled fields.
                normalized = self._normalize_payload(
                    raw,
                    request,
                )

                # A tool-shaped object is not a complete AgentPlan. Let schema
                # validation reject it so the repair prompt can regenerate the
                # whole plan; never invent a hard-coded business goal here.

                # 3. Pydantic Schema validation.
                plan = AgentPlan.model_validate(normalized)

                # 4. Python Evaluator.
                evaluation = evaluate_plan(plan)

                if not evaluation.get("passed"):
                    raise _PlanEvaluationError(evaluation)

                # 5. Optional semantic review.
                semantic_review = None

                if self._semantic_reviewer is not None:
                    try:
                        review_result = self._semantic_reviewer.review(
                            request=request,
                            plan=plan.model_dump(),
                        )
                    except (LLMResponseError, TypeError, ValueError) as exc:
                        # A reviewer execution/format failure is NOT evidence that
                        # the AgentPlan missed a user requirement. Do not consume
                        # the Planner's single plan-repair attempt or ask the
                        # Planner to rewrite an otherwise valid plan. Fail this
                        # review stage explicitly and preserve the original cause.
                        logger.error(
                            "Planner semantic reviewer execution failed "
                            "(error_type=%s, detail=%s); plan was not classified as rejected",
                            type(exc).__name__,
                            str(exc)[:1200],
                        )
                        raise PlannerOutputError(
                            "Planner semantic review could not be completed; "
                            "the generated AgentPlan was not rejected. "
                            "Inspect the semantic reviewer error above."
                        ) from exc

                    semantic_review = review_result.model_dump()

                    if not review_result.passed:
                        blocking_issues = [
                            {
                                "category": issue.category,
                                "requirement": issue.requirement,
                                "description": issue.description,
                                "suggested_fix": issue.suggested_fix,
                            }
                            for issue in review_result.issues
                            if issue.severity == "blocking"
                        ]
                        logger.warning(
                            "Planner semantic review rejected the plan "
                            "(summary=%s, blocking_issues=%s)",
                            review_result.summary[:800],
                            json.dumps(blocking_issues, ensure_ascii=False)[:2400],
                        )
                        raise _PlanSemanticError(semantic_review)

                # 6. Record validation stages.
                evaluation["semantic_review"] = semantic_review

                evaluation["validation_stages"] = {
                    "schema": True,
                    "evaluator": True,
                    "semantic_review": (
                        True
                        if semantic_review is not None
                        else None
                    ),
                }

                # 7. Return validated result.
                return plan, evaluation




            except LLMResponseError as exc:

                previous_error = last_error

                last_error = exc

                response_content = getattr(exc, "response_content", None)
                logger.warning(
                    "Planner JSON response rejected (attempt %s/2, root_type=%s, "
                    "content_length=%s, finish_reason=%s)",
                    attempt + 1,
                    getattr(exc, "actual_root_type", "unknown"),
                    len(response_content) if isinstance(response_content, str) else None,
                    getattr(exc, "finish_reason", "unknown"),
                )

                if attempt == 0:
                    # 尽可能保留模型上一次的真实输出。
                    previous_content = getattr(
                        exc,
                        "response_content",
                        None,
                    )

                    if isinstance(previous_content, str) and previous_content.strip():
                        messages.append({
                            "role": "assistant",
                            "content": previous_content[:12000],
                        })

                    root_type = getattr(exc, "actual_root_type", None)
                    if root_type is None and isinstance(previous_content, str):
                        try:
                            root_type = type(json.loads(previous_content)).__name__
                        except (json.JSONDecodeError, TypeError):
                            root_type = "invalid_json"

                    repair_detail = (
                        "\n本次失败类型：" + str(root_type or "invalid_response")
                        + "。请按修复规则重新生成完整 AgentPlan。"
                    )
                    if root_type == "list":
                        repair_detail += (
                            "\n特别注意：上一轮根节点是数组。若数组包含多个候选 Agent 或模块规划，"
                            "请合并其有效业务目标、能力和工具需求为一个目标 Agent；不得提取第一项后丢弃其余项。"
                        )
                    messages.append({
                        "role": "user",
                        "content": (
                            PLANNER_REPAIR_PROMPT
                            + repair_detail
                            + "\n必须遵循系统消息中的 AgentPlan JSON Schema。"
                            + "\n必须以最初的用户需求为依据，不得改变行业或核心目标。"
                            + "\n不能仅输出修复说明。"
                        ),
                    })

                    continue

                # Preserve the diagnostic when both generations fail
                # at the LLM response layer.
                if isinstance(previous_error, LLMResponseError):
                    raise

                # A response failure after a Schema/Evaluator/Semantic
                # validation failure must use the unified Planner error.
                break


            except (ValidationError, TypeError, _PlanEvaluationError, _PlanSemanticError) as exc:

                if not response_received:
                    raise

                last_error = exc

                logger.warning(
                    "Planner validation rejected (attempt %s/2, type=%s, detail=%s)",
                    attempt + 1,
                    type(exc).__name__,
                    str(exc)[:1600],
                )

                if attempt == 0:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": json.dumps(raw, ensure_ascii=False, default=str),
                        }
                    )

                    if isinstance(exc, _PlanEvaluationError):
                        validation_stage = "Evaluator 业务规则校验"
                        repair_feedback = str(exc)[:2500]

                    elif isinstance(exc, _PlanSemanticError):
                        validation_stage = "PlanSemanticReviewer 需求语义校验"

                        # 保留完整的语义审核结构化反馈。
                        repair_feedback = json.dumps(
                            exc.review,
                            ensure_ascii=False,
                            indent=2,
                        )

                    else:
                        validation_stage = "AgentPlan Schema 结构校验"
                        repair_feedback = str(exc)[:2500]

                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                PLANNER_REPAIR_PROMPT
                                + f"\n\n校验阶段：{validation_stage}"
                                + "\n校验错误及修复反馈：\n"
                                + repair_feedback[:8000]
                                + "\n\n请始终以最初的用户需求为准，修复完整 AgentPlan，"
                                "不要删除已经正确覆盖的其他需求。"
                            ),
                        }
                    )
                    continue

        raise PlannerOutputError(
            "Planner failed to produce an AgentPlan that passed all enabled "
            "validation stages after one shared repair attempt."
        ) from last_error
