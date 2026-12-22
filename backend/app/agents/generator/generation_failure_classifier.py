from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import ClassVar

from backend.app.agents.generator.generation_failure import (
    GenerationAttemptFailure,
    GenerationFailureKind,
    ProjectGenerationFailureContext,
)


class FailureCategory(StrEnum):
    SYNTAX = "syntax"
    NAME_RESOLUTION = "name_resolution"
    INTERFACE = "interface"
    DEPENDENCY = "dependency"
    MODULE_RELATIONSHIP = "module_relationship"
    IMPLEMENTATION = "implementation"
    OUTPUT_CONTRACT = "output_contract"
    INFRASTRUCTURE = "infrastructure"
    ANALYSIS_FAILURE = "analysis_failure"
    CONTEXT = "context"
    PROJECT_INTEGRITY = "project_integrity"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class ClassifiedAttempt:
    attempt: int
    failure_kind: GenerationFailureKind
    categories: tuple[FailureCategory, ...]
    diagnostic_codes: tuple[str, ...]
    feedback: str

    @property
    def is_mixed(self) -> bool:
        return len(self.categories) > 1

    def to_payload(self) -> dict:
        return {
            "attempt": self.attempt,
            "failure_kind": self.failure_kind.value,
            "categories": [category.value for category in self.categories],
            "diagnostic_codes": list(self.diagnostic_codes),
            "feedback": self.feedback,
        }


@dataclass(frozen=True, slots=True)
class FailureClassification:
    failed_path: str | None
    failure_kind: GenerationFailureKind
    current_categories: tuple[FailureCategory, ...]
    historical_categories: tuple[FailureCategory, ...]
    persistent_categories: tuple[FailureCategory, ...]
    attempts: tuple[ClassifiedAttempt, ...]

    @property
    def attempt_count(self) -> int:
        return len(self.attempts)

    @property
    def is_mixed(self) -> bool:
        return len(self.current_categories) > 1

    @property
    def has_persistent_failure(self) -> bool:
        return bool(self.persistent_categories)

    @property
    def has_dependency_evidence(self) -> bool:
        return FailureCategory.DEPENDENCY in self.current_categories

    @property
    def has_interface_evidence(self) -> bool:
        return FailureCategory.INTERFACE in self.current_categories

    def has_category(
        self,
        category: FailureCategory,
    ) -> bool:
        return category in self.current_categories

    def to_payload(self) -> dict:
        return {
            "failed_path": self.failed_path,
            "failure_kind": self.failure_kind.value,
            "attempt_count": self.attempt_count,
            "current_categories": [category.value for category in self.current_categories],
            "historical_categories": [category.value for category in self.historical_categories],
            "persistent_categories": [category.value for category in self.persistent_categories],
            "attempts": [attempt.to_payload() for attempt in self.attempts],
        }


class GenerationFailureClassifier:
    """Classify observed failures without changing project plans."""

    DIAGNOSTIC_PATTERN: ClassVar = re.compile(r"(?m)^\s*\[([A-Z][A-Z0-9_]{1,80})\]")

    KIND_CATEGORIES: ClassVar = MappingProxyType(
        {
            GenerationFailureKind.MODEL_REQUEST: (FailureCategory.INFRASTRUCTURE),
            GenerationFailureKind.INVALID_RESPONSE: (FailureCategory.OUTPUT_CONTRACT),
            GenerationFailureKind.CONTEXT_BUILD: (FailureCategory.CONTEXT),
            GenerationFailureKind.PROJECT_INTEGRITY: (FailureCategory.PROJECT_INTEGRITY),
            GenerationFailureKind.UNKNOWN: (FailureCategory.UNKNOWN),
        }
    )

    CODE_CATEGORIES: ClassVar = MappingProxyType(
        {
            "PYTHON_SYNTAX_ERROR": (FailureCategory.SYNTAX),
            "DUPLICATE_ARGUMENT": (FailureCategory.SYNTAX),
            "INVALID_FUTURE_IMPORT": (FailureCategory.SYNTAX),
            "INVALID_RETURN": FailureCategory.SYNTAX,
            "INVALID_YIELD": FailureCategory.SYNTAX,
            "INVALID_BREAK": FailureCategory.SYNTAX,
            "INVALID_CONTINUE": FailureCategory.SYNTAX,
            "INVALID_FORWARD_ANNOTATION": (FailureCategory.SYNTAX),
            "UNDEFINED_NAME": (FailureCategory.NAME_RESOLUTION),
            "UNDEFINED_LOCAL": (FailureCategory.NAME_RESOLUTION),
            "AMBIGUOUS_STAR_IMPORT": (FailureCategory.NAME_RESOLUTION),
            "INVALID_STAR_IMPORT": (FailureCategory.NAME_RESOLUTION),
            "MISSING_INTERFACE": (FailureCategory.INTERFACE),
            "INTERFACE_KIND_MISMATCH": (FailureCategory.INTERFACE),
            "SIGNATURE_MISMATCH": (FailureCategory.INTERFACE),
            "UNDECLARED_EXTERNAL_IMPORT": (FailureCategory.DEPENDENCY),
            "UNDECLARED_LOCAL_IMPORT": (FailureCategory.MODULE_RELATIONSHIP),
            "UNKNOWN_LOCAL_MODULE": (FailureCategory.MODULE_RELATIONSHIP),
            "INVALID_RELATIVE_IMPORT": (FailureCategory.MODULE_RELATIONSHIP),
            "PLATFORM_IMPORT": (FailureCategory.IMPLEMENTATION),
            "PLACEHOLDER_IMPLEMENTATION": (FailureCategory.IMPLEMENTATION),
            "EMPTY_PYTHON_SOURCE": (FailureCategory.IMPLEMENTATION),
            "INVALID_SOURCE_ENCODING": (FailureCategory.OUTPUT_CONTRACT),
            "SOURCE_TOO_LARGE": (FailureCategory.OUTPUT_CONTRACT),
            "STATIC_ANALYSIS_ERROR": (FailureCategory.ANALYSIS_FAILURE),
            "DIAGNOSTICS_TRUNCATED": (FailureCategory.UNKNOWN),
        }
    )

    SYNTAX_PREFIXES: ClassVar = (
        "invalid python syntax",
        "invalid json syntax",
        "invalid json content",
        "invalid json in",
        "python source could not be parsed",
    )

    def classify_attempt(
        self,
        failure: GenerationAttemptFailure,
    ) -> ClassifiedAttempt:
        if not isinstance(
            failure,
            GenerationAttemptFailure,
        ):
            raise TypeError("failure must be a GenerationAttemptFailure.")

        categories, codes = self._classify_feedback(
            failure.kind,
            failure.feedback,
        )

        return ClassifiedAttempt(
            attempt=failure.attempt,
            failure_kind=failure.kind,
            categories=categories,
            diagnostic_codes=codes,
            feedback=failure.feedback,
        )

    def classify(
        self,
        context: ProjectGenerationFailureContext,
    ) -> FailureClassification:
        if not isinstance(
            context,
            ProjectGenerationFailureContext,
        ):
            raise TypeError("context must be a ProjectGenerationFailureContext.")

        attempts: tuple[ClassifiedAttempt, ...] = ()

        if context.file_failure is not None:
            attempts = tuple(
                self.classify_attempt(failure) for failure in (context.file_failure.failures)
            )

        # The project-level failure is authoritative.
        # Earlier attempts remain historical evidence.
        current_categories, _ = self._classify_feedback(
            context.kind,
            context.feedback,
        )

        if attempts:
            last_attempt = attempts[-1]

            if (
                last_attempt.failure_kind == context.kind
                and last_attempt.feedback == context.feedback
            ):
                current_categories = last_attempt.categories

        historical_categories = self._unique(
            category for attempt in attempts for category in attempt.categories
        )

        historical_categories = self._unique(
            (
                *historical_categories,
                *current_categories,
            )
        )

        persistent_categories = self._find_persistent_categories(
            attempts,
            current_categories,
        )

        return FailureClassification(
            failed_path=context.failed_path,
            failure_kind=context.kind,
            current_categories=current_categories,
            historical_categories=(historical_categories),
            persistent_categories=(persistent_categories),
            attempts=attempts,
        )

    def _classify_feedback(
        self,
        kind: GenerationFailureKind,
        feedback: str,
    ) -> tuple[
        tuple[FailureCategory, ...],
        tuple[str, ...],
    ]:
        if kind != GenerationFailureKind.CONTENT_VALIDATION:
            category = self.KIND_CATEGORIES.get(
                kind,
                FailureCategory.UNKNOWN,
            )

            return (category,), ()

        codes = self._unique(self.DIAGNOSTIC_PATTERN.findall(feedback))

        categories = self._unique(
            self.CODE_CATEGORIES.get(
                code,
                FailureCategory.UNKNOWN,
            )
            for code in codes
        )

        if categories:
            return categories, codes

        normalized = feedback.strip().lower()

        if normalized.startswith(self.SYNTAX_PREFIXES):
            return (
                (FailureCategory.SYNTAX,),
                (),
            )

        return (
            (FailureCategory.UNKNOWN,),
            (),
        )

    @staticmethod
    def _find_persistent_categories(
        attempts: tuple[ClassifiedAttempt, ...],
        current_categories: tuple[FailureCategory, ...],
    ) -> tuple[FailureCategory, ...]:
        if len(attempts) < 2:
            return ()

        previous = attempts[-2]
        latest = attempts[-1]

        # Persistence means the same category appears
        # in consecutive attempts and is still current.
        # It does not prove an architectural defect.
        return tuple(
            category
            for category in current_categories
            if (
                category != FailureCategory.UNKNOWN
                and category in previous.categories
                and category in latest.categories
            )
        )

    @staticmethod
    def _unique(values) -> tuple:
        return tuple(dict.fromkeys(values))
