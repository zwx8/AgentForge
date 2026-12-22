import json
from typing import Any

from pydantic import ValidationError

from backend.app.agents.architect.catalog import build_tool_specs
from backend.app.agents.architect.prompts import (
    ARCHITECT_REPAIR_PROMPT,
    ARCHITECT_SYSTEM_PROMPT,
)
from backend.app.agents.architect.schemas import ArchitectDecision
from backend.app.agents.planner.schemas import AgentPlan
from backend.app.llm.base import LLMClient, LLMResponseError
from backend.app.schemas.agent_spec import (
    AgentSpecDefinition,
    ModelConfig,
)


class ArchitectOutputError(RuntimeError):
    """Raised when Architect cannot generate a valid decision."""


class ArchitectService:
    """Build a validated AgentSpec from a Planner result."""

    def __init__(
        self,
        llm_client: LLMClient,
        target_model: ModelConfig,
        *,
        max_output_tokens: int = 900,
    ) -> None:
        self._llm_client = llm_client
        if max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive.")
        self._max_output_tokens = max_output_tokens
        self._target_model = target_model

    def _create_decision(
        self,
        plan: AgentPlan,
        revision_instructions: list[str] | None = None,
    ) -> ArchitectDecision:
        messages = [
            {
                "role": "system",
                "content": ARCHITECT_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": (
                    "Analyze this validated AgentPlan and apply "
                    "the review feedback if provided:\n"
                    + json.dumps(
                        {
                            "agent_plan": plan.model_dump(mode="json"),
                            "review_feedback": revision_instructions or [],
                        },
                        ensure_ascii=False,
                    )
                ),
            },
        ]

        last_error = None

        for attempt in range(2):
            raw: dict[str, Any] | None = None
            try:
                raw = self._llm_client.chat_json(
                    messages,
                    temperature=0.1,
                    max_tokens=self._max_output_tokens,
                    json_schema=ArchitectDecision.model_json_schema(),
                )
                if not isinstance(raw, dict):
                    raise TypeError("Architect output must be a JSON object.")
                return ArchitectDecision.model_validate(raw)

            except LLMResponseError as exc:
                last_error = exc
                response_content = getattr(exc, "response_content", None)
                if attempt == 0:
                    if isinstance(response_content, str) and response_content.strip():
                        messages.append({"role": "assistant", "content": response_content[:12000]})
                    messages.append({
                        "role": "user",
                        "content": (
                            ARCHITECT_REPAIR_PROMPT
                            + "\n上一次输出无法解析为符合要求的 JSON 对象。"
                            + "请根据完整 AgentPlan 重新生成一个完整 ArchitectDecision 对象。"
                            + "不得输出数组、Markdown 或解释文字。"
                            + "\n错误类型：" + str(getattr(exc, "actual_root_type", "invalid_response"))
                        ),
                    })
                    continue
                break

            except (ValidationError, TypeError) as exc:
                last_error = exc
                if attempt == 0:
                    messages.append({
                        "role": "assistant",
                        "content": json.dumps(raw, ensure_ascii=False, default=str),
                    })
                    messages.append({
                        "role": "user",
                        "content": ARCHITECT_REPAIR_PROMPT + "\nValidation error: " + str(exc)[:1500],
                    })

        raise ArchitectOutputError(
            "Architect failed to generate a valid decision after one repair attempt."
        ) from last_error

    def create_agent_spec(
        self,
        plan_data: dict[str, Any],
        revision_instructions: list[str] | None = None,
    ) -> dict[str, Any]:
        """Compile a validated AgentPlan into AgentSpec 1.1."""

        plan = AgentPlan.model_validate(plan_data)

        if revision_instructions is None:
            revision_instructions = []

        if not isinstance(revision_instructions, list) or not all(
            isinstance(item, str) for item in revision_instructions
        ):
            raise ValueError("Revision instructions must be a list of strings.")

        decision = self._create_decision(
            plan,
            revision_instructions=revision_instructions,
        )

        # Build target-Agent tool specifications. The catalog supplies reusable
        # interface presets only; catalog absence does not block custom tool design.
        tools = build_tool_specs(plan.tool_requirements)

        # AgentSpec is the design contract for the Agent being generated, not a
        # snapshot of AgentForge's own runtime registry. A requested tool must
        # therefore receive a positive execution budget even while its status is
        # still "planned" (the target project has not been generated yet).
        max_tool_calls = max(1, decision.max_tool_calls) if tools else 0

        spec_data = {
            "schema_version": "1.1",
            "name": plan.agent_name,
            "goal": plan.goal,
            # Target Agent model is explicitly injected.
            # It is separate from the Builder LLM.
            "model": self._target_model.model_dump(mode="json"),
            "tools": [tool.model_dump(mode="json") for tool in tools],
            "retrieval": {
                "enabled": plan.features.retrieval_enabled,
                "top_k": decision.retrieval_top_k,
                "rerank": plan.features.rerank_enabled,
            },
            "memory": {
                "conversation_memory": (decision.conversation_memory),
                "long_term_memory": (plan.features.long_term_memory),
            },
            "runtime": {
                "max_steps": decision.max_steps,
                "max_tool_calls": max_tool_calls,
                "timeout_seconds": decision.timeout_seconds,
                # Controlled by AgentForge, never by the LLM.
                "require_approval_for_side_effects": True,
            },
        }

        # Final Pydantic validation.
        validated_spec = AgentSpecDefinition.model_validate(spec_data)

        return validated_spec.model_dump(mode="json")
