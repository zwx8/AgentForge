from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import ValidationError

from backend.app.agents.generator.approval_scope import (
    align_agent_spec_with_request,
    align_development_plan_with_spec,
    approval_explicitly_forbidden,
    approval_policy_notes,
    approval_scoped_to_customer_mutations,
    approval_scoped_to_mutations,
    is_forbidden_approval_plan_path,
    strip_forbidden_approval_plan_artifacts,
)
from backend.app.agents.generator.project_dependency_graph import (
    CircularDependencyError,
    ProjectDependencyGraph,
)
from backend.app.agents.generator.project_plan_consistency import (
    ProjectPlanConsistencyError,
)
from backend.app.agents.generator.project_plan_normalizer import (
    ProjectPlanNormalizer,
)
from backend.app.agents.generator.project_plan_quality import (
    ProjectPlanQualityError,
    ProjectPlanQualityValidator,
)
from backend.app.agents.generator.project_plan_semantic_reviewer import (
    ProjectPlanSemanticReviewError,
)
from backend.app.agents.generator.project_plan_validation import (
    ProjectPlanValidationError,
    ProjectPlanValidationService,
)
from backend.app.agents.generator.project_planning_prompt import (
    build_project_planning_messages,
    build_project_repair_messages,
)
from backend.app.agents.generator.project_plan_repair import ProjectPlanRepair
from backend.app.llm.base import LLMClient, LLMResponseError
from backend.app.schemas.agent_spec import AgentSpecDefinition
from backend.app.schemas.kb_qa_canonical_contract import (
    apply_kb_qa_canonical_alignment,
)
from backend.app.schemas.project_plan import ProjectPlan

logger = logging.getLogger(__name__)

# Re-export approval helpers for existing imports/tests.
__all__ = (
    "ProjectPlanningError",
    "ProjectPlanningService",
    "align_agent_spec_with_request",
    "approval_policy_notes",
    "approval_scoped_to_customer_mutations",
    "approval_scoped_to_mutations",
)

MAX_SEMANTIC_FEEDBACK_LENGTH = 16000
MAX_REPAIR_CONTEXT_BYTES = 64 * 1024
MAX_REQUEST_LENGTH = 20_000
MAX_CONTEXT_BYTES = 128 * 1024
MAX_RESPONSE_BYTES = 512 * 1024
MAX_FEEDBACK_LENGTH = 4000


class ProjectPlanningError(RuntimeError):
    """Raised when autonomous project planning fails."""


class ProjectPlanningService:
    """Generate an engineering plan using an LLM.

    This service performs planning only.

    It does not generate source files, install
    dependencies or execute generated code.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        max_attempts: int = 2,
        max_output_tokens: int = 8192,
        enforce_quality: bool = False,
        enable_consistency_validation: bool = False,
        enable_semantic_review: bool = False,
        max_review_attempts: int = 2,
        max_review_output_tokens: int = 4096,
    ) -> None:
        if not callable(getattr(llm_client, "chat_json", None)):
            raise TypeError("LLM client must provide chat_json().")

        if type(max_attempts) is not int or not 1 <= max_attempts <= 5:
            raise ValueError("max_attempts must be between 1 and 5.")

        if type(max_output_tokens) is not int or not 512 <= max_output_tokens <= 16384:
            raise ValueError("max_output_tokens must be between 512 and 16384.")

        if type(enforce_quality) is not bool:
            raise TypeError("enforce_quality must be a boolean.")

        if type(enable_consistency_validation) is not bool:
            raise TypeError("enable_consistency_validation must be a boolean.")

        if type(enable_semantic_review) is not bool:
            raise TypeError("enable_semantic_review must be a boolean.")

        self._llm_client = llm_client
        self._max_attempts = max_attempts
        self._max_output_tokens = max_output_tokens
        self._enforce_quality = enforce_quality

        validation_service = ProjectPlanValidationService(
            llm_client,
            enable_semantic_review=enable_semantic_review,
            max_review_attempts=max_review_attempts,
            max_review_output_tokens=max_review_output_tokens,
        )

        self._validation_service = (
            validation_service
            if (enable_consistency_validation or enable_semantic_review)
            else None
        )

    def generate(
        self,
        *,
        request: str,
        plan: dict[str, Any],
        agent_spec: dict[str, Any],
    ) -> ProjectPlan:
        """Generate and validate a dynamic project plan."""

        normalized_request = self._validate_request(request)

        if not isinstance(plan, dict):
            raise TypeError("Development plan must be a dictionary.")

        if not isinstance(agent_spec, dict):
            raise TypeError("Agent specification must be a dictionary.")

        try:
            normalized_spec = AgentSpecDefinition.model_validate(agent_spec).model_dump(mode="json")
        except ValidationError as exc:
            raise ProjectPlanningError("Invalid Agent specification.") from exc

        normalized_spec = align_agent_spec_with_request(normalized_request, normalized_spec)
        try:
            normalized_spec = AgentSpecDefinition.model_validate(normalized_spec).model_dump(mode="json")
        except ValidationError as exc:
            raise ProjectPlanningError("Invalid Agent specification after approval alignment.") from exc

        # True alignment entry: Spec shares kb_qa_canonical_contract before
        # any LLM emit / semantic review (no dual-truth windows).
        normalized_spec, _ = apply_kb_qa_canonical_alignment(
            request=normalized_request,
            agent_spec=normalized_spec,
            project_plan=None,
        )
        try:
            normalized_spec = AgentSpecDefinition.model_validate(normalized_spec).model_dump(
                mode="json"
            )
        except ValidationError as exc:
            raise ProjectPlanningError(
                "Invalid Agent specification after KB-QA canonical alignment."
            ) from exc

        aligned_plan = align_development_plan_with_spec(dict(plan), normalized_spec)
        normalized_plan = self._normalize_context(
            aligned_plan,
            normalized_spec,
            normalized_request,
        )

        feedback: str | None = None
        last_error: Exception | None = None
        previous_project_plan: dict[str, Any] | None = None

        semantic_history: list[str] = []

        for attempt in range(1, self._max_attempts + 1):
            repair_base = None
            if previous_project_plan is not None and feedback:
                try:
                    repair_base = ProjectPlan.model_validate(previous_project_plan)
                except ValidationError:
                    pass
            policy = approval_policy_notes(normalized_request, normalized_spec)
            if repair_base is not None:
                messages = build_project_repair_messages(
                    request=normalized_request,
                    plan=normalized_plan,
                    agent_spec=normalized_spec,
                    validation_feedback=feedback,
                    semantic_feedback_history=semantic_history,
                    previous_project_plan=previous_project_plan,
                    repair_attempt=attempt,
                    approval_policy=policy,
                )
            else:
                messages = build_project_planning_messages(
                    request=normalized_request,
                    plan=normalized_plan,
                    agent_spec=normalized_spec,
                    validation_feedback=feedback,
                    semantic_feedback_history=semantic_history,
                    previous_project_plan=previous_project_plan,
                    approval_policy=policy,
                )

            prior_feedback = feedback
            patch_applied = False
            try:
                response = self._llm_client.chat_json(
                    messages,
                    temperature=0.1,
                    max_tokens=self._max_output_tokens,
                    json_schema=(ProjectPlanRepair if repair_base is not None else ProjectPlan).model_json_schema(),
                )

                self._validate_response(response)

                if repair_base is not None:
                    try:
                        repair = ProjectPlanRepair.model_validate(response)
                        # When approve/token flows are forbidden, merge without
                        # immediate ProjectPlan validation so strip can remove
                        # leftover approval.py edges (main.py -> approval.py)
                        # before pydantic rejects the graph. Also ignore remove
                        # targets already stripped in prior attempts.
                        if approval_explicitly_forbidden(normalized_request):
                            existing_paths = {file.path for file in repair_base.files}
                            filtered_removes = [
                                path
                                for path in repair.remove_files
                                if path in existing_paths
                                or not is_forbidden_approval_plan_path(path)
                            ]
                            if filtered_removes != list(repair.remove_files):
                                repair = repair.model_copy(
                                    update={"remove_files": filtered_removes}
                                )
                            merged = repair.merge_dict(repair_base)
                            merged = ProjectPlanNormalizer.normalize(
                                merged, request=normalized_request
                            )
                            merged = strip_forbidden_approval_plan_artifacts(merged)
                            if ProjectPlan.model_validate(merged) == repair_base:
                                raise ValueError(
                                    "Repair must change the candidate plan."
                                )
                            response = merged
                        else:
                            response = repair.apply(repair_base).model_dump(mode="json")
                    except ValueError as repair_exc:
                        # Empty/no-op patches are common when the model restates policy.
                        # Fall back to a full plan regeneration for this attempt.
                        if "must change the candidate plan" not in str(repair_exc):
                            raise
                        logger.warning(
                            "Project planning attempt %d/%d: empty repair patch; regenerating full plan.",
                            attempt,
                            self._max_attempts,
                        )
                        full_messages = build_project_planning_messages(
                            request=normalized_request,
                            plan=normalized_plan,
                            agent_spec=normalized_spec,
                            validation_feedback=feedback,
                            semantic_feedback_history=semantic_history,
                            previous_project_plan=previous_project_plan,
                            approval_policy=policy,
                        )
                        response = self._llm_client.chat_json(
                            full_messages,
                            temperature=0.1,
                            max_tokens=self._max_output_tokens,
                            json_schema=ProjectPlan.model_json_schema(),
                        )
                        self._validate_response(response)
                        repair_base = None
                    else:
                        self._validate_response(response)
                        patch_applied = True
                normalized_response = ProjectPlanNormalizer.normalize(
                    response, request=normalized_request
                )
                if approval_explicitly_forbidden(normalized_request):
                    normalized_response = strip_forbidden_approval_plan_artifacts(
                        normalized_response
                    )
                # Re-align Spec+Plan from the single contract kernel after every
                # LLM emit so semantic validation never sees mismatched keys.
                normalized_spec, normalized_response = apply_kb_qa_canonical_alignment(
                    request=normalized_request,
                    agent_spec=normalized_spec,
                    project_plan=normalized_response,
                )
                previous_project_plan = None

                repair_context = json.dumps(
                    normalized_response,
                    ensure_ascii=False,
                    allow_nan=False,
                )

                repair_context_bytes = len(repair_context.encode("utf-8"))

                if repair_context_bytes <= MAX_REPAIR_CONTEXT_BYTES:
                    previous_project_plan = json.loads(repair_context)

                logger.warning(
                    "Project planning attempt %d/%d: "
                    "repair_context_bytes=%d, "
                    "repair_context_limit=%d, "
                    "previous_project_plan_retained=%s",
                    attempt,
                    self._max_attempts,
                    repair_context_bytes,
                    MAX_REPAIR_CONTEXT_BYTES,
                    previous_project_plan is not None,
                )

                project_plan = ProjectPlan.model_validate(normalized_response)

                if self._validation_service is not None:
                    self._validation_service.validate(
                        request=normalized_request,
                        development_plan=normalized_plan,
                        agent_spec=normalized_spec,
                        project_plan=project_plan,
                    )

                else:
                    ProjectDependencyGraph(project_plan)

                    if self._enforce_quality:
                        ProjectPlanQualityValidator.validate(project_plan)

                return project_plan

            except ValidationError as exc:
                last_error = exc

                feedback = self._format_validation_feedback(exc)

            except CircularDependencyError as exc:
                last_error = exc

                feedback = (
                    str(exc) + ". Redesign the file dependencies "
                    "to remove the cycle."
                )[:MAX_FEEDBACK_LENGTH]

            except ProjectPlanValidationError as exc:
                last_error = exc
                feedback = (
                    "Resolve every blocking issue across all affected files. "
                    "Preserve original requirements, not contradictory details. "
                    "For each issue pick one complete fix: either land the missing "
                    "capability in concrete files/interfaces/tests, or remove the "
                    "unimplemented claim from architecture and acceptance criteria. "
                    "Do not promise tools that are not planned in files.\n" + str(exc)
                )[:MAX_SEMANTIC_FEEDBACK_LENGTH]
                semantic_history.append(feedback)
                logger.warning(
                    "Project planning attempt %d/%d rejected: "
                    "%d blocking issues\n%s",
                    attempt,
                    self._max_attempts,
                    exc.result.blocking_count,
                    feedback,
                )

            except (
                ProjectPlanQualityError,
                ProjectPlanConsistencyError,
            ) as exc:
                last_error = exc

                feedback = (
                    str(exc)
                    + "\nRepair the previous project plan. "
                    + "Preserve valid architecture and interfaces. "

                )[:MAX_FEEDBACK_LENGTH]

            except ProjectPlanSemanticReviewError as exc:
                raise ProjectPlanningError(
                    "Semantic review failed during project planning."
                ) from exc


            except LLMResponseError as exc:

                last_error = exc

                logger.warning(

                    "Project planning attempt %d/%d "

                    "LLM response error: %s",

                    attempt,

                    self._max_attempts,

                    str(exc)[:MAX_FEEDBACK_LENGTH],

                )

                if repair_base is None:
                    previous_project_plan = None
                feedback = (
                    "The previous model response could not be parsed. "
                    
                    "Keep descriptions and requirements concise, avoid repetition, "
                    "and include all required fields and original user requirements."
                )
                if "finish_reason=length" in str(exc):
                    feedback += (
                        " The previous output reached its token limit. "
                        "Use shorter descriptions and compact JSON."
                    )

            except (TypeError, ValueError) as exc:
                last_error = exc

                feedback = (
                    "The previous response was invalid: " + str(exc)[:MAX_FEEDBACK_LENGTH]
                )

            except Exception as exc:
                last_error = exc

                feedback = (
                    "The previous model request failed."
                )

            if repair_base is not None and not patch_applied and prior_feedback:
                feedback = (prior_feedback + "\nRepair response error: " + (feedback or ""))[:MAX_SEMANTIC_FEEDBACK_LENGTH]
            logger.warning(
                "Project planning attempt %d/%d failed: %s",
                attempt,
                self._max_attempts,
                type(last_error).__name__,
            )

        detail = ""
        if last_error is not None:
            detail = f" Last error: {str(last_error)[:1500]}"
        raise ProjectPlanningError(
            f"Project planning failed after {self._max_attempts} attempt(s).{detail}"
        ) from last_error

    @staticmethod
    def _validate_request(request: str) -> str:
        if not isinstance(request, str):
            raise TypeError("User request must be a string.")

        request = request.strip()

        if not request:
            raise ValueError("User request cannot be empty.")

        if len(request) > MAX_REQUEST_LENGTH:
            raise ValueError("User request exceeds length limit.")

        return request

    @staticmethod
    def _normalize_context(
        plan: dict[str, Any],
        agent_spec: dict[str, Any],
        request: str,
    ) -> dict[str, Any]:
        try:
            serialized = json.dumps(
                {
                    "request": request,
                    "plan": plan,
                    "agent_spec": agent_spec,
                },
                ensure_ascii=False,
                allow_nan=False,
            )

            encoded = serialized.encode("utf-8")

        except (TypeError, ValueError) as exc:
            raise ProjectPlanningError("Planning context must be JSON serializable.") from exc

        if len(encoded) > MAX_CONTEXT_BYTES:
            raise ProjectPlanningError("Planning context exceeds size limit.")

        return json.loads(serialized)["plan"]

    @staticmethod
    def _validate_response(response: Any) -> None:
        if not isinstance(response, dict):
            raise TypeError("Model response must be a dictionary.")

        serialized = json.dumps(
            response,
            ensure_ascii=False,
            allow_nan=False,
        )

        if len(serialized.encode("utf-8")) > MAX_RESPONSE_BYTES:
            raise ValueError("Project planning response exceeds size limit.")

    @staticmethod
    def _format_validation_feedback(
        error: ValidationError,
    ) -> str:
        errors = error.errors(
            include_url=False,
            include_context=False,
            include_input=False,
        )

        messages: list[str] = []

        for item in errors:
            location = ".".join(str(part) for part in item["loc"])

            messages.append(f"{location or 'project'}: {item['msg']}")

        return "\n".join(messages)[:MAX_FEEDBACK_LENGTH]
