from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from backend.app.agents.generator.generation_failure import (
    GenerationFailureKind,
    ProjectGenerationFailureContext,
)
from backend.app.agents.generator.task_decomposition_prompt import (
    build_task_decomposition_messages,
)
from backend.app.llm.base import LLMClient
from backend.app.schemas.project_plan import ProjectFileKind, ProjectPlan
from backend.app.schemas.task_decomposition import TaskDecomposition

MAX_CONTEXT_BYTES = 512 * 1024
MAX_RESPONSE_BYTES = 512 * 1024
MAX_PREVIOUS_BYTES = 32 * 1024
MAX_FEEDBACK_LENGTH = 4000


class TaskDecompositionError(RuntimeError):
    """A decomposition candidate could not be obtained."""


@dataclass(frozen=True, slots=True)
class TaskDecompositionResult:
    decomposition: TaskDecomposition
    attempts: int
    elapsed_seconds: float

    @property
    def retry_count(self) -> int:
        return self.attempts - 1


def _encode(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")


class TaskDecompositionService:
    """Produce a candidate only; authorization belongs to the controller."""

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        max_attempts: int = 3,
        max_output_tokens: int = 8192,
    ) -> None:
        if not callable(getattr(llm_client, "chat_json", None)):
            raise TypeError("llm_client must provide chat_json().")
        if type(max_attempts) is not int or not 1 <= max_attempts <= 3:
            raise ValueError("max_attempts must be between 1 and 3.")
        if type(max_output_tokens) is not int or not 512 <= max_output_tokens <= 16384:
            raise ValueError("max_output_tokens must be between 512 and 16384.")
        self._llm_client = llm_client
        self._max_attempts = max_attempts
        self._max_output_tokens = max_output_tokens

    def decompose(
        self,
        *,
        request: str,
        development_plan: dict[str, Any],
        agent_spec: dict[str, Any],
        project_plan: ProjectPlan,
        failure_context: ProjectGenerationFailureContext,
    ) -> TaskDecompositionResult:
        started = time.perf_counter()
        if not isinstance(request, str) or not request.strip() or len(request.strip()) > 20000:
            raise ValueError("Invalid original request.")
        request = request.strip()
        if not isinstance(development_plan, dict) or not isinstance(agent_spec, dict):
            raise TypeError("Development plan and AgentSpec must be dictionaries.")
        if not isinstance(project_plan, ProjectPlan):
            raise TypeError("project_plan must be a ProjectPlan.")
        if not isinstance(failure_context, ProjectGenerationFailureContext):
            raise TypeError("Invalid failure context.")
        plan = ProjectPlan.model_validate(project_plan.model_dump(mode="json"))
        if failure_context.request != request or failure_context.project_plan != plan:
            raise ValueError("Failure context does not match the current request and plan.")
        target = next((f for f in plan.files if f.path == failure_context.failed_path), None)
        if (
            target is None
            or target.kind != ProjectFileKind.SOURCE
            or not target.path.endswith(".py")
        ):
            raise ValueError("Decomposition requires a failed Python source file.")
        failure = failure_context.file_failure
        if (
            failure_context.kind != GenerationFailureKind.CONTENT_VALIDATION
            or failure is None
            or failure.path != target.path
            or not failure.failures
            or failure.last_failure.kind != GenerationFailureKind.CONTENT_VALIDATION
        ):
            raise ValueError("Decomposition requires matching content validation evidence.")
        evidence = failure_context.to_payload()
        evidence.pop("user_request")
        evidence.pop("project_plan")
        try:
            context = json.loads(
                _encode(
                    {
                        "user_request": request,
                        "development_plan": development_plan,
                        "agent_specification": agent_spec,
                        "current_project_plan": plan.model_dump(mode="json"),
                        "generation_failure": evidence,
                    }
                )
            )
        except (TypeError, ValueError, UnicodeError) as exc:
            raise TaskDecompositionError("Invalid JSON context.") from exc
        feedback = None
        previous = None
        last_error = None
        for attempt in range(1, self._max_attempts + 1):
            messages = build_task_decomposition_messages(
                context=context,
                validation_feedback=feedback,
                previous_candidate=previous,
            )
            if len(_encode(messages)) > MAX_CONTEXT_BYTES and previous is not None:
                messages = build_task_decomposition_messages(
                    context=context,
                    validation_feedback=feedback,
                )
            if len(_encode(messages)) > MAX_CONTEXT_BYTES:
                raise TaskDecompositionError("Decomposition context exceeds size limit.")
            try:
                response = self._llm_client.chat_json(
                    messages,
                    temperature=0.1,
                    max_tokens=self._max_output_tokens,
                )
            except Exception as exc:
                raise TaskDecompositionError("Model request failed during decomposition.") from exc
            previous = None
            try:
                if not isinstance(response, dict):
                    raise ValueError("Model response must be a JSON object.")
                encoded = _encode(response)
                if len(encoded) > MAX_RESPONSE_BYTES:
                    raise ValueError("Model response exceeds size limit.")
                if len(encoded) <= MAX_PREVIOUS_BYTES:
                    previous = json.loads(encoded)
                proposal = TaskDecomposition.model_validate(json.loads(encoded))
                if proposal.target_path != target.path:
                    raise ValueError("Proposal target does not match the failed file.")
                return TaskDecompositionResult(proposal, attempt, time.perf_counter() - started)
            except (ValueError, TypeError, UnicodeError) as exc:
                last_error = exc
                if isinstance(exc, ValidationError):
                    feedback = "\n".join(
                        f"{issue['loc']}: {issue['msg']}"
                        for issue in exc.errors(include_input=False)
                    )[:MAX_FEEDBACK_LENGTH]
                else:
                    feedback = str(exc)[:MAX_FEEDBACK_LENGTH]
        raise TaskDecompositionError(
            f"Failed to obtain decomposition after {self._max_attempts} attempt(s)."
        ) from last_error
