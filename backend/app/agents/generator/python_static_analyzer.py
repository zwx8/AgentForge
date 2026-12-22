from __future__ import annotations

import ast
from dataclasses import dataclass
from types import MappingProxyType
from typing import ClassVar

from pyflakes.checker import Checker

MAX_SOURCE_BYTES = 512 * 1024
MAX_DIAGNOSTICS = 100
MAX_MESSAGE_LENGTH = 1000


@dataclass(frozen=True, slots=True)
class PythonStaticIssue:
    code: str
    message: str
    line: int | None = None
    column: int | None = None


@dataclass(frozen=True, slots=True)
class PythonStaticAnalysisResult:
    path: str
    issues: tuple[PythonStaticIssue, ...]

    @property
    def passed(self) -> bool:
        return not self.issues

    @property
    def issue_count(self) -> int:
        return len(self.issues)

    def to_feedback(self) -> str:
        messages: list[str] = []

        for issue in self.issues:
            location = ""

            if issue.line is not None:
                location = f" line {issue.line}"

                if issue.column is not None:
                    location += f", column {issue.column}"

            messages.append(f"[{issue.code}]{location}: {issue.message}")

        return "\n".join(messages)


class PythonStaticAnalyzer:
    """Analyze Python source without importing or executing it."""

    BLOCKING_MESSAGES: ClassVar = MappingProxyType(
        {
            "UndefinedName": "UNDEFINED_NAME",
            "UndefinedLocal": "UNDEFINED_LOCAL",
            "DuplicateArgument": "DUPLICATE_ARGUMENT",
            "LateFutureImport": "INVALID_FUTURE_IMPORT",
            "FutureFeatureNotDefined": "INVALID_FUTURE_IMPORT",
            "ImportStarUsage": "AMBIGUOUS_STAR_IMPORT",
            "ImportStarNotPermitted": "INVALID_STAR_IMPORT",
            "ReturnOutsideFunction": "INVALID_RETURN",
            "YieldOutsideFunction": "INVALID_YIELD",
            "BreakOutsideLoop": "INVALID_BREAK",
            "ContinueOutsideLoop": "INVALID_CONTINUE",
            "ForwardAnnotationSyntaxError": ("INVALID_FORWARD_ANNOTATION"),
        }
    )

    def analyze(
        self,
        path: str,
        source: str,
    ) -> PythonStaticAnalysisResult:
        if not isinstance(path, str) or not path.strip():
            raise ValueError("path must be a non-empty string.")

        if not isinstance(source, str):
            raise TypeError("source must be a string.")

        if not source.strip():
            return self._single_issue(
                path,
                code="EMPTY_PYTHON_SOURCE",
                message="Python source is empty.",
            )

        try:
            source_size = len(source.encode("utf-8"))
        except UnicodeError:
            return self._single_issue(
                path,
                code="INVALID_SOURCE_ENCODING",
                message=("Python source cannot be encoded as UTF-8."),
            )

        if source_size > MAX_SOURCE_BYTES:
            return self._single_issue(
                path,
                code="SOURCE_TOO_LARGE",
                message=(f"Python source exceeds {MAX_SOURCE_BYTES} bytes."),
            )

        try:
            tree = ast.parse(
                source,
                filename=path,
                mode="exec",
            )

            # Compilation validates additional Python syntax
            # constraints without executing the code.
            compile(
                tree,
                path,
                "exec",
                dont_inherit=True,
            )

        except SyntaxError as exc:
            return self._single_issue(
                path,
                code="PYTHON_SYNTAX_ERROR",
                message=exc.msg,
                line=exc.lineno,
                column=exc.offset,
            )

        except (ValueError, OverflowError, RecursionError):
            return self._single_issue(
                path,
                code="PYTHON_SYNTAX_ERROR",
                message="Python source could not be parsed.",
            )

        try:
            checker = Checker(
                tree,
                filename=path,
            )

            issues = self._collect_issues(checker.messages)

        except Exception as exc:
            # Fail closed: an analysis failure must not
            # silently mark generated source as valid.
            return self._single_issue(
                path,
                code="STATIC_ANALYSIS_ERROR",
                message=(f"Python static analysis failed: {type(exc).__name__}."),
            )

        return PythonStaticAnalysisResult(
            path=path,
            issues=issues,
        )

    def _collect_issues(
        self,
        messages,
    ) -> tuple[PythonStaticIssue, ...]:
        issues: list[PythonStaticIssue] = []

        for diagnostic in messages:
            diagnostic_type = type(diagnostic).__name__

            code = self.BLOCKING_MESSAGES.get(diagnostic_type)

            if code is None:
                continue

            message = diagnostic.message % diagnostic.message_args

            line = getattr(
                diagnostic,
                "lineno",
                None,
            )

            raw_column = getattr(
                diagnostic,
                "col",
                None,
            )

            # Pyflakes uses zero-based column offsets.
            column = raw_column + 1 if isinstance(raw_column, int) else None

            issues.append(
                PythonStaticIssue(
                    code=code,
                    message=self._bounded_message(message),
                    line=line,
                    column=column,
                )
            )

        issues.sort(
            key=lambda issue: (
                issue.line or 0,
                issue.column or 0,
                issue.code,
                issue.message,
            )
        )

        if len(issues) > MAX_DIAGNOSTICS:
            omitted_count = len(issues) - MAX_DIAGNOSTICS + 1

            issues = issues[: MAX_DIAGNOSTICS - 1]

            issues.append(
                PythonStaticIssue(
                    code="DIAGNOSTICS_TRUNCATED",
                    message=(f"{omitted_count} additional diagnostics were omitted."),
                )
            )

        return tuple(issues)

    @staticmethod
    def _bounded_message(message: str) -> str:
        if len(message) <= MAX_MESSAGE_LENGTH:
            return message

        return message[: MAX_MESSAGE_LENGTH - 3] + "..."

    @staticmethod
    def _single_issue(
        path: str,
        *,
        code: str,
        message: str,
        line: int | None = None,
        column: int | None = None,
    ) -> PythonStaticAnalysisResult:
        return PythonStaticAnalysisResult(
            path=path,
            issues=(
                PythonStaticIssue(
                    code=code,
                    message=(PythonStaticAnalyzer._bounded_message(message)),
                    line=line,
                    column=column,
                ),
            ),
        )
