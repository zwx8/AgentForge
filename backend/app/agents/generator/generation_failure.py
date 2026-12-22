from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from backend.app.schemas.project_plan import (
    ProjectPlan,
    validate_project_path,
)

MAX_FAILURE_FEEDBACK_LENGTH = 4000

MAX_CANDIDATE_SOURCE_BYTES = 16 * 1024

MAX_COMPLETED_SOURCE_BYTES = 64 * 1024

# Must cover FileCodeGenerator.max_attempts (allowed up to 5).
MAX_FAILURE_ATTEMPTS = 5


class GenerationFailureKind(StrEnum):
    MODEL_REQUEST = "model_request"

    INVALID_RESPONSE = "invalid_response"

    CONTENT_VALIDATION = "content_validation"

    CONTEXT_BUILD = "context_build"

    PROJECT_INTEGRITY = "project_integrity"

    UNKNOWN = "unknown"


def _bounded_text(
    value: str,
    limit: int,
) -> str:
    if not isinstance(value, str):
        raise TypeError("Expected a string.")

    return value[:limit]


def _bounded_source(
    source: str | None,
    max_bytes: int,
) -> tuple[str | None, bool]:
    if source is None:
        return None, False

    if not isinstance(source, str):
        raise TypeError("Source must be a string or None.")

    encoded = source.encode("utf-8")

    if len(encoded) <= max_bytes:
        return source, False

    truncated = encoded[:max_bytes].decode(
        "utf-8",
        errors="ignore",
    )

    return truncated, True


@dataclass(frozen=True, slots=True)
class GenerationAttemptFailure:
    attempt: int

    kind: GenerationFailureKind

    feedback: str

    candidate_source: str | None = None

    candidate_truncated: bool = False

    @classmethod
    def create(
        cls,
        *,
        attempt: int,
        kind: GenerationFailureKind,
        feedback: str,
        candidate_source: str | None = None,
    ) -> GenerationAttemptFailure:
        if type(attempt) is not int or not 1 <= attempt <= MAX_FAILURE_ATTEMPTS:
            raise ValueError("Invalid generation attempt.")

        if not isinstance(
            kind,
            GenerationFailureKind,
        ):
            raise TypeError("Invalid failure kind.")

        source, truncated = _bounded_source(
            candidate_source,
            MAX_CANDIDATE_SOURCE_BYTES,
        )

        return cls(
            attempt=attempt,
            kind=kind,
            feedback=_bounded_text(
                feedback,
                MAX_FAILURE_FEEDBACK_LENGTH,
            ),
            candidate_source=source,
            candidate_truncated=truncated,
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt,
            "kind": self.kind.value,
            "feedback": self.feedback,
            "candidate_source": self.candidate_source,
            "candidate_truncated": (self.candidate_truncated),
        }


@dataclass(frozen=True, slots=True)
class FileGenerationFailure:
    path: str

    failures: tuple[
        GenerationAttemptFailure,
        ...,
    ]

    @classmethod
    def create(
        cls,
        *,
        path: str,
        failures: list[GenerationAttemptFailure] | tuple[GenerationAttemptFailure, ...],
    ) -> FileGenerationFailure:
        path = validate_project_path(path)

        records = tuple(failures)

        if not records:
            raise ValueError("At least one failure is required.")

        if len(records) > MAX_FAILURE_ATTEMPTS:
            raise ValueError("Too many failure records.")

        for index, record in enumerate(
            records,
            start=1,
        ):
            if not isinstance(
                record,
                GenerationAttemptFailure,
            ):
                raise TypeError("Invalid failure record.")

            if record.attempt != index:
                raise ValueError("Failure attempts must be sequential.")

        return cls(
            path=path,
            failures=records,
        )

    @property
    def attempt_count(self) -> int:
        return len(self.failures)

    @property
    def last_failure(
        self,
    ) -> GenerationAttemptFailure:
        return self.failures[-1]

    @property
    def latest_candidate(self) -> str | None:
        for failure in reversed(self.failures):
            if failure.candidate_source is not None:
                return failure.candidate_source

        return None

    def to_payload(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "attempt_count": self.attempt_count,
            "last_failure_kind": (self.last_failure.kind.value),
            "failures": [failure.to_payload() for failure in self.failures],
        }


@dataclass(frozen=True, slots=True)
class CompletedSourceSnapshot:
    path: str

    source: str

    size_bytes: int

    truncated: bool

    def to_payload(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "source": self.source,
            "size_bytes": self.size_bytes,
            "truncated": self.truncated,
        }


@dataclass(frozen=True, slots=True)
class ProjectGenerationFailureContext:
    request: str

    project_plan_json: str

    failed_path: str

    kind: GenerationFailureKind

    feedback: str

    completed_files: tuple[str, ...]

    completed_sources: tuple[
        CompletedSourceSnapshot,
        ...,
    ]

    omitted_source_paths: tuple[str, ...]

    file_failure: FileGenerationFailure | None

    @classmethod
    def create(
        cls,
        *,
        request: str,
        project_plan: ProjectPlan,
        failed_path: str,
        completed_files: dict[str, str],
        kind: GenerationFailureKind,
        feedback: str,
        file_failure: FileGenerationFailure | None = None,
    ) -> ProjectGenerationFailureContext:
        if not isinstance(request, str):
            raise TypeError("Request must be a string.")

        request = request.strip()

        if not request or len(request) > 20_000:
            raise ValueError("Invalid original request.")

        if not isinstance(
            project_plan,
            ProjectPlan,
        ):
            raise TypeError("Invalid project plan.")

        plan = ProjectPlan.model_validate(project_plan.model_dump(mode="json"))

        if not isinstance(
            kind,
            GenerationFailureKind,
        ):
            raise TypeError("Invalid failure kind.")

        failed_path = validate_project_path(failed_path)

        planned_paths = {file.path for file in plan.files}

        if failed_path not in planned_paths:
            raise ValueError("Failed path is not in the project plan.")

        if not isinstance(
            completed_files,
            dict,
        ):
            raise TypeError("Completed files must be a dictionary.")

        if failed_path in completed_files:
            raise ValueError("Failed file cannot be completed.")

        if file_failure is not None:
            if not isinstance(
                file_failure,
                FileGenerationFailure,
            ):
                raise TypeError("Invalid file failure.")

            if file_failure.path != failed_path:
                raise ValueError("File failure path mismatch.")

        for path, source in completed_files.items():
            validate_project_path(path)

            if path not in planned_paths:
                raise ValueError(f"Unplanned completed file: {path}")

            if not isinstance(source, str):
                raise TypeError("Completed source must be a string.")

        target = next(file for file in plan.files if file.path == failed_path)

        # Prioritize direct dependencies of the
        # failed file when collecting source context.
        prioritized_paths = [path for path in target.depends_on if path in completed_files]

        prioritized_paths.extend(path for path in completed_files if path not in prioritized_paths)

        remaining_bytes = MAX_COMPLETED_SOURCE_BYTES

        snapshots = []
        omitted = []

        for path in prioritized_paths:
            source = completed_files[path]

            if remaining_bytes <= 0:
                omitted.append(path)
                continue

            bounded, truncated = _bounded_source(
                source,
                remaining_bytes,
            )

            assert bounded is not None

            snapshots.append(
                CompletedSourceSnapshot(
                    path=path,
                    source=bounded,
                    size_bytes=len(source.encode("utf-8")),
                    truncated=truncated,
                )
            )

            remaining_bytes -= len(bounded.encode("utf-8"))

        return cls(
            request=request,
            project_plan_json=(plan.model_dump_json()),
            failed_path=failed_path,
            kind=kind,
            feedback=_bounded_text(
                feedback,
                MAX_FAILURE_FEEDBACK_LENGTH,
            ),
            completed_files=tuple(completed_files),
            completed_sources=tuple(snapshots),
            omitted_source_paths=tuple(omitted),
            file_failure=file_failure,
        )

    @property
    def project_plan(self) -> ProjectPlan:
        return ProjectPlan.model_validate_json(self.project_plan_json)

    @property
    def completed_file_count(self) -> int:
        return len(self.completed_files)

    def to_payload(self) -> dict[str, Any]:
        return {
            "user_request": self.request,
            "project_plan": (self.project_plan.model_dump(mode="json")),
            "failed_path": self.failed_path,
            "failure_kind": self.kind.value,
            "feedback": self.feedback,
            "completed_files": list(self.completed_files),
            "completed_sources": [snapshot.to_payload() for snapshot in self.completed_sources],
            "omitted_source_paths": list(self.omitted_source_paths),
            "file_failure": (
                self.file_failure.to_payload() if self.file_failure is not None else None
            ),
        }
