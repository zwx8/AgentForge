from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from backend.app.agents.generator.code_generation_context import (
    MAX_FILE_BYTES,
    CodeGenerationContext,
)
from backend.app.agents.generator.code_generation_prompt import (
    build_code_generation_messages,
)
from backend.app.agents.generator.context_optimization import optimize_messages
from backend.app.agents.generator.generated_file_validator import (
    GeneratedFileValidationError,
    GeneratedFileValidator,
    align_imports_with_declared_dependencies,
    heal_chunk_overlap_clamp,
    heal_kb_qa_generated_content,
    heal_top_level_relative_imports,
    validate_configuration_content,
    validate_kb_qa_codegen_contract,
)
from backend.app.schemas.kb_qa_test_templates import kb_qa_test_template_for_path
from backend.app.agents.generator.generation_failure import (
    FileGenerationFailure,
    GenerationAttemptFailure,
    GenerationFailureKind,
)
from backend.app.llm.base import LLMClient, LLMConnectionError, LLMResponseError
from backend.app.llm.routing import file_route

MAX_RESPONSE_BYTES = 1024 * 1024
MAX_FEEDBACK_LENGTH = 2000
MAX_PREVIOUS_CONTENT_BYTES = 16 * 1024
MAX_TRUNCATION_TOKENS = 32768


def truncate_content_for_repair_context(
    content: str,
    *,
    limit: int = MAX_PREVIOUS_CONTENT_BYTES,
) -> str:
    """Keep head+tail when a candidate exceeds repair context (01f7b7).

    Prefer healing known contract gaps before relying on this. Truncation is the
    fallback so oversized invalid files still get feedback-driven retries instead
    of aborting the whole build.
    """
    if not isinstance(content, str):
        return ""
    raw = content.encode("utf-8")
    if len(raw) <= limit:
        return content
    marker = (
        "\n\n# ... [truncated for repair context; original exceeded size limit] ...\n\n"
    )
    marker_bytes = marker.encode("utf-8")
    budget = max(1024, limit - len(marker_bytes))
    head = (budget * 2) // 3
    tail = budget - head
    head_s = raw[:head].decode("utf-8", errors="ignore")
    tail_s = raw[-tail:].decode("utf-8", errors="ignore")
    return head_s + marker + tail_s


class FileCodeGenerationError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        failure: FileGenerationFailure | None = None,
    ) -> None:
        super().__init__(message)

        self.failure = failure


class GeneratedContentError(ValueError):
    """Raised when generated file content is invalid."""


@dataclass(frozen=True, slots=True)
class GeneratedFile:
    """A generated project file that has passed configured checks."""

    path: str
    content: str
    attempts: int

    @property
    def size_bytes(self) -> int:
        return len(self.content.encode("utf-8"))


class FileCodeGenerator:
    """Generate and repair complete project files using an LLM.

    Generated code is never executed or imported here.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        max_attempts: int = 2,
        max_output_tokens: int = 4096,
        validator: GeneratedFileValidator | None = None,
    ) -> None:
        if not callable(getattr(llm_client, "chat_json", None)):
            raise TypeError("LLM client must provide chat_json().")

        if type(max_attempts) is not int or not 1 <= max_attempts <= 5:
            raise ValueError("max_attempts must be between 1 and 5.")

        if type(max_output_tokens) is not int or not 256 <= max_output_tokens <= 32768:
            raise ValueError("max_output_tokens must be between 256 and 32768.")

        if validator is not None and not isinstance(
            validator,
            GeneratedFileValidator,
        ):
            raise TypeError("Expected a GeneratedFileValidator.")

        self._llm_client = llm_client
        self._max_attempts = max_attempts
        self._max_output_tokens = max_output_tokens
        self._validator = validator

    @property
    def advanced_validation_enabled(self) -> bool:
        return self._validator is not None

    def generate(
        self,
        context: CodeGenerationContext,
    ) -> GeneratedFile:
        """Generate a new target file."""

        self._validate_context(context)

        templated = self._try_kb_qa_test_template(context)
        if templated is not None:
            return templated

        return self._run_generation(
            context,
            feedback=None,
            previous_content=None,
        )

    def repair(
        self,
        context: CodeGenerationContext,
        content: str,
    ) -> GeneratedFile:
        """Validate and repair an existing target file.

        A valid file is returned unchanged without an LLM call.
        Invalid source is supplied to the LLM for repair.
        """

        self._validate_context(context)

        if self._validator is None:
            raise FileCodeGenerationError(
                "Autonomous repair requires an enabled GeneratedFileValidator."
            )

        if not isinstance(content, str):
            raise TypeError("File content must be a string.")

        try:
            content_bytes = len(content.encode("utf-8"))

        except UnicodeError as exc:
            raise FileCodeGenerationError("Existing file is not valid UTF-8.") from exc

        if content_bytes > MAX_FILE_BYTES:
            raise FileCodeGenerationError("Existing file exceeds size limit.")

        # Do not replace existing content with a fresh contract template during
        # repair/recovery — that would discard failure-local context. generate()
        # still lands templates; repair relies on heals + stubs + LLM.

        try:
            content = align_imports_with_declared_dependencies(
                content,
                context.project_plan.dependencies,
            )
            target_path = getattr(context, "target_path", None)
            content = heal_top_level_relative_imports(content, path=target_path)
            content = heal_kb_qa_generated_content(content, path=target_path)
            self._enforce_kb_qa_codegen_contract(context, content)
            self._validate_candidate(
                context,
                content,
            )

        except GeneratedContentError as exc:
            previous = content
            if content_bytes > MAX_PREVIOUS_CONTENT_BYTES:
                previous = truncate_content_for_repair_context(content)

            return self._run_generation(
                context,
                feedback=str(exc)[:MAX_FEEDBACK_LENGTH],
                previous_content=previous,
            )

        return GeneratedFile(
            path=context.target_path,
            content=content,
            attempts=0,
        )

    def _run_generation(
        self,
        context: CodeGenerationContext,
        *,
        feedback: str | None,
        previous_content: str | None,
    ) -> GeneratedFile:
        last_error: Exception | None = None

        failures: list[GenerationAttemptFailure] = []

        request_tokens = self._max_output_tokens
        for attempt in range(
            1,
            self._max_attempts + 1,
        ):
            messages = build_code_generation_messages(
                context,
                validation_feedback=feedback,
                previous_content=previous_content,
            )

            messages = optimize_messages(
                messages, retry=attempt > 1 or feedback is not None or previous_content is not None
            )

            try:
                with file_route(context, retry=attempt > 1 or feedback is not None):
                    response = self._llm_client.chat_json(
                        messages,
                        temperature=0.1,
                        max_tokens=request_tokens,
                    )

            except LLMResponseError as exc:
                truncated = (
                    getattr(exc, "finish_reason", None) == "length"
                    or "finish_reason=length" in str(exc)
                )
                transient = truncated or any(
                    token in str(exc).lower()
                    for token in ("timeout", "timed out", "temporarily unavailable", "429", "rate limit")
                )
                failures.append(
                    GenerationAttemptFailure.create(
                        attempt=attempt,
                        kind=(GenerationFailureKind.MODEL_REQUEST),
                        feedback=(
                            f"Model output truncated at {request_tokens} tokens."
                            if truncated
                            else f"Model request failed: {type(exc).__name__}: {str(exc)[:400]}"
                        ),
                    )
                )
                if attempt < self._max_attempts and (truncated or truncated):
                    if truncated or request_tokens < MAX_TRUNCATION_TOKENS:
                        request_tokens = min(
                            max(request_tokens * 2, request_tokens + 4096),
                            MAX_TRUNCATION_TOKENS,
                        )
                    feedback = (
                        "Previous JSON output was truncated. "
                        "Return a complete JSON object for the target file only."
                        if truncated
                        else "Previous model request failed transiently; regenerate the same file."
                    )
                    continue
                raise FileCodeGenerationError(
                    f"Model request failed while generating '{context.target_path}': {exc}",
                    failure=FileGenerationFailure.create(
                        path=context.target_path,
                        failures=failures,
                    ),
                ) from exc

            except LLMConnectionError as exc:
                failures.append(
                    GenerationAttemptFailure.create(
                        attempt=attempt,
                        kind=(GenerationFailureKind.MODEL_REQUEST),
                        feedback=(f"Model connection failed: {type(exc).__name__}: {str(exc)[:400]}"),
                    )
                )
                if attempt < self._max_attempts:
                    request_tokens = min(
                        max(request_tokens, self._max_output_tokens),
                        MAX_TRUNCATION_TOKENS,
                    )
                    feedback = "Model provider was temporarily unavailable; retry the same file."
                    continue
                raise FileCodeGenerationError(
                    f"Model request failed while generating '{context.target_path}': {exc}",
                    failure=FileGenerationFailure.create(
                        path=context.target_path,
                        failures=failures,
                    ),
                ) from exc

            except Exception as exc:
                failures.append(
                    GenerationAttemptFailure.create(
                        attempt=attempt,
                        kind=(GenerationFailureKind.MODEL_REQUEST),
                        feedback=(f"Model request failed: {type(exc).__name__}"),
                    )
                )
                message = str(exc).lower()
                retryable = any(
                    token in message for token in ("timeout", "timed out", "connection", "temporarily")
                )
                if attempt < self._max_attempts and retryable:
                    feedback = "Transient model/provider failure; retry the same file."
                    continue

                raise FileCodeGenerationError(
                    f"Model request failed while generating '{context.target_path}': {type(exc).__name__}",
                    failure=FileGenerationFailure.create(
                        path=context.target_path,
                        failures=failures,
                    ),
                ) from exc

            try:
                content = self._extract_content(
                    response,
                    expected_path=context.target_path,
                )

            except GeneratedContentError as exc:
                last_error = exc

                feedback = str(exc)[:MAX_FEEDBACK_LENGTH]

                failures.append(
                    GenerationAttemptFailure.create(
                        attempt=attempt,
                        kind=(GenerationFailureKind.INVALID_RESPONSE),
                        feedback=feedback,
                    )
                )

                continue

            try:
                content = align_imports_with_declared_dependencies(
                    content,
                    context.project_plan.dependencies,
                )
                target_path = getattr(context, "target_path", None)
                content = heal_top_level_relative_imports(content, path=target_path)
                content = heal_kb_qa_generated_content(content, path=target_path)
                self._enforce_kb_qa_codegen_contract(context, content)
                self._validate_candidate(
                    context,
                    content,
                )

            except GeneratedContentError as exc:
                last_error = exc

                feedback = str(exc)[:MAX_FEEDBACK_LENGTH]

                failures.append(
                    GenerationAttemptFailure.create(
                        attempt=attempt,
                        kind=(GenerationFailureKind.CONTENT_VALIDATION),
                        feedback=feedback,
                        candidate_source=content,
                    )
                )

                if len(content.encode("utf-8")) <= MAX_PREVIOUS_CONTENT_BYTES:
                    previous_content = content
                else:
                    # 01f7b7: do not abort the build — retry with a truncated
                    # excerpt plus validation feedback (heals run first).
                    previous_content = truncate_content_for_repair_context(content)

                continue

            return GeneratedFile(
                path=context.target_path,
                content=content,
                attempts=attempt,
            )

        raise FileCodeGenerationError(
            f"Failed to generate '{context.target_path}' after {self._max_attempts} attempt(s).",
            failure=FileGenerationFailure.create(
                path=context.target_path,
                failures=failures,
            ),
        ) from last_error

    def _try_kb_qa_test_template(
        self,
        context: CodeGenerationContext,
    ) -> GeneratedFile | None:
        """Land contract-derived test skeletons without an LLM call."""
        template = kb_qa_test_template_for_path(
            context.target_path,
            request=getattr(context, "request", None),
        )
        if template is None:
            return None
        content = heal_kb_qa_generated_content(template, path=context.target_path)
        self._enforce_kb_qa_codegen_contract(context, content)
        self._validate_content(context.target_path, content)
        if self._validator is not None:
            try:
                self._validator.require_valid(context, content)
            except GeneratedFileValidationError as exc:
                # Templates are deterministic; surface as generation error.
                raise FileCodeGenerationError(
                    f"KB-QA test template failed validation for "
                    f"'{context.target_path}': {exc.result.to_feedback()}"
                ) from exc
        return GeneratedFile(
            path=context.target_path,
            content=content,
            attempts=0,
        )

    @staticmethod
    def _enforce_kb_qa_codegen_contract(
        context: CodeGenerationContext,
        content: str,
    ) -> None:
        issues = validate_kb_qa_codegen_contract(
            content,
            path=context.target_path,
            request=getattr(context, "request", None),
        )
        if issues:
            raise GeneratedContentError(" ".join(issues))

    def _validate_candidate(
        self,
        context: CodeGenerationContext,
        content: str,
    ) -> None:
        if not content.strip():
            raise GeneratedContentError("Generated file content cannot be empty.")

        if "\x00" in content:
            raise GeneratedContentError("Generated file contains null characters.")

        self._validate_content(
            context.target_path,
            content,
        )

        if self._validator is not None:
            try:
                self._validator.require_valid(
                    context,
                    content,
                )

            except GeneratedFileValidationError as exc:
                raise GeneratedContentError(exc.result.to_feedback()) from exc

    @staticmethod
    def _validate_context(
        context: CodeGenerationContext,
    ) -> None:
        if not isinstance(
            context,
            CodeGenerationContext,
        ):
            raise TypeError("Expected a CodeGenerationContext instance.")

    @staticmethod
    def _extract_content(
        response: Any,
        *,
        expected_path: str,
    ) -> str:
        if not isinstance(response, dict):
            raise GeneratedContentError("Model response must be a JSON object.")

        try:
            encoded = json.dumps(
                response,
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")

        except (
            TypeError,
            ValueError,
            UnicodeError,
        ) as exc:
            raise GeneratedContentError("Model response is not valid JSON data.") from exc

        if len(encoded) > MAX_RESPONSE_BYTES:
            raise GeneratedContentError("Model response exceeds size limit.")

        if set(response) != {"path", "content"}:
            raise GeneratedContentError("Return exactly two fields: 'path' and 'content'.")

        path = response["path"]

        if not isinstance(path, str) or path != expected_path:
            raise GeneratedContentError(
                f"Generated file path must exactly match '{expected_path}'."
            )

        content = response["content"]

        if not isinstance(content, str):
            raise GeneratedContentError("File content must be a string.")

        if not content.strip():
            raise GeneratedContentError("Generated file content cannot be empty.")

        if "\x00" in content:
            raise GeneratedContentError("Generated file contains null characters.")

        try:
            size = len(content.encode("utf-8"))

        except UnicodeError as exc:
            raise GeneratedContentError("Generated file is not valid UTF-8.") from exc

        if size > MAX_FILE_BYTES:
            raise GeneratedContentError("Generated file exceeds size limit.")

        return content

    @staticmethod
    def _validate_content(
        path: str,
        content: str,
    ) -> None:
        suffix = PurePosixPath(path).suffix.lower()
        stripped = content.strip()

        if suffix not in {".md", ".markdown"}:
            if stripped.startswith("```"):
                raise GeneratedContentError("Return raw file content without Markdown code fences.")

        try:
            validate_configuration_content(path, content)

        except ValueError as exc:
            raise GeneratedContentError(str(exc)) from exc

        if suffix == ".py":
            try:
                compile(
                    content,
                    path,
                    "exec",
                    dont_inherit=True,
                )

            except (
                SyntaxError,
                ValueError,
                OverflowError,
                RecursionError,
            ) as exc:
                if isinstance(exc, SyntaxError):
                    detail = f"line {exc.lineno}: {exc.msg}"
                else:
                    detail = type(exc).__name__

                raise GeneratedContentError(f"Invalid Python syntax in '{path}': {detail}") from exc

        elif suffix == ".json":
            try:
                json.loads(
                    content,
                    parse_constant=(FileCodeGenerator._reject_json_constant),
                    object_pairs_hook=(FileCodeGenerator._reject_duplicate_json_keys),
                )

            except (ValueError, RecursionError) as exc:
                raise GeneratedContentError(f"Invalid JSON content in '{path}': {exc}") from exc

    @staticmethod
    def _reject_json_constant(
        value: str,
    ) -> Any:
        raise ValueError(f"Invalid JSON constant: {value}")

    @staticmethod
    def _reject_duplicate_json_keys(
        pairs: list[tuple[str, Any]],
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}

        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")

            result[key] = value

        return result
