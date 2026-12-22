"""Deterministic evaluation of independent acceptance assertions."""

from __future__ import annotations

import json
import math
import re
from decimal import Decimal

from backend.app.schemas.acceptance_plan import (
    AcceptanceAssertion,
    AcceptanceStep,
    _strict_json,
)
from backend.app.schemas.acceptance_report import (
    AcceptanceStatus,
    AssertionResult,
    AcceptanceStepResult,
)
from backend.app.sandbox.executor import (
    SandboxExecutionResult,
)


MAX_EVIDENCE_LENGTH = 2000

_MISSING = object()


def _preview(value: object) -> str:
    try:
        text = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
        )
    except (ValueError, TypeError, RecursionError):
        text = repr(value)

    if len(text) > MAX_EVIDENCE_LENGTH:
        return text[:MAX_EVIDENCE_LENGTH] + "..."

    return text


def resolve_json_pointer(
    document: object,
    pointer: str,
) -> object:
    """Resolve an RFC 6901 JSON pointer."""

    if pointer == "":
        return document

    if not pointer.startswith("/"):
        raise ValueError("Invalid JSON pointer.")

    if re.search(r"~(?![01])", pointer):
        raise ValueError("Invalid JSON pointer escape.")

    current = document

    for raw_token in pointer[1:].split("/"):
        token = raw_token.replace("~1", "/").replace(
            "~0", "~"
        )

        if isinstance(current, dict):
            if token not in current:
                return _MISSING

            current = current[token]

        elif isinstance(current, list):
            if not re.fullmatch(r"0|[1-9][0-9]*", token):
                return _MISSING

            if len(token) > 10:
                return _MISSING

            index = int(token)

            if index >= len(current):
                return _MISSING

            current = current[index]

        else:
            return _MISSING

    return current


def _json_equal(left: object, right: object) -> bool:
    """Compare JSON values without bool/int coercion."""

    if type(left) in {int, float}:
        if type(right) not in {int, float}:
            return False

        return left == right

    if type(left) is not type(right):
        return False

    if isinstance(left, dict):
        if left.keys() != right.keys():
            return False

        return all(
            _json_equal(left[key], right[key])
            for key in left
        )

    if isinstance(left, list):
        if len(left) != len(right):
            return False

        return all(
            _json_equal(a, b)
            for a, b in zip(left, right)
        )

    return left == right


class AssertionEvaluator:
    """Evaluate observable evidence without using an LLM."""

    def evaluate(
        self,
        assertion: AcceptanceAssertion,
        execution: SandboxExecutionResult,
    ) -> AssertionResult:

        def result(
            status: AcceptanceStatus,
            message: str,
            actual: str | None = None,
        ) -> AssertionResult:
            return AssertionResult(
                kind=assertion.kind,
                status=status,
                message=message,
                expected=assertion.expected,
                actual=actual,
                pointer=assertion.pointer,
            )

        def verdict(
            matched: bool,
            message: str,
            actual: str | None = None,
        ) -> AssertionResult:
            return result(
                AcceptanceStatus.PASSED
                if matched
                else AcceptanceStatus.FAILED,
                message,
                actual,
            )

        if execution.timed_out:
            return result(
                AcceptanceStatus.FAILED,
                "Execution exceeded its timeout.",
            )

        kind = assertion.kind

        if kind == "exit_code":
            expected = _strict_json(assertion.expected)
            if isinstance(expected, list):
                passed = execution.exit_code in expected
            else:
                passed = execution.exit_code == expected

            return verdict(
                passed,
                "Exit code comparison.",
                str(execution.exit_code),
            )

        if kind in {
            "stdout_contains",
            "stdout_not_contains",
            "stderr_contains",
            "stderr_not_contains",
        }:
            is_stdout = kind.startswith("stdout_")

            output = (
                execution.stdout
                if is_stdout
                else execution.stderr
            )

            truncated = (
                execution.stdout_truncated
                if is_stdout
                else execution.stderr_truncated
            )

            if truncated:
                return result(
                    AcceptanceStatus.INCONCLUSIVE,
                    "Output was truncated.",
                )

            expected = assertion.expected
            found = isinstance(expected, str) and expected in output

            # KB-QA load success: accept equivalent success spellings (4165b87).
            # Canonical oracle may be "index_status: success" while generated
            # CLIs print "Status: success" / "Ingested chunks: N".
            if (
                not found
                and kind == "stdout_contains"
                and isinstance(expected, str)
                and isinstance(output, str)
            ):
                from backend.app.schemas.acceptance_design_contract import (
                    is_load_success_contains_oracle,
                    output_shows_load_success,
                )

                if is_load_success_contains_oracle(expected) and output_shows_load_success(
                    output
                ):
                    found = True

            negative = kind.endswith("_not_contains")

            return verdict(
                not found if negative else found,
                "Output substring comparison.",
                _preview(output),
            )

        if kind.startswith("json_"):
            if execution.stdout_truncated:
                return result(
                    AcceptanceStatus.INCONCLUSIVE,
                    "JSON output was truncated.",
                )

            try:
                document = _strict_json(execution.stdout)
            except (ValueError, RecursionError):
                return result(
                    AcceptanceStatus.FAILED,
                    "Stdout is not a strict JSON document.",
                )

            try:
                actual = resolve_json_pointer(
                    document,
                    assertion.pointer,
                )
            except ValueError:
                return result(
                    AcceptanceStatus.INCONCLUSIVE,
                    "Invalid JSON pointer.",
                )

            if actual is _MISSING:
                return result(
                    AcceptanceStatus.FAILED,
                    "Required JSON pointer does not exist.",
                )

            if kind == "json_exists":
                return result(
                    AcceptanceStatus.PASSED,
                    "JSON pointer exists.",
                    _preview(actual),
                )

            expected = _strict_json(assertion.expected)

            if kind == "json_equals":
                try:
                    matched = _json_equal(
                        actual,
                        expected,
                    )
                except RecursionError:
                    return result(
                        AcceptanceStatus.INCONCLUSIVE,
                        "JSON nesting exceeds comparison limit.",
                    )

                return verdict(
                    matched,
                    "JSON value comparison.",
                    _preview(actual),
                )

            if kind == "json_number_close":
                if type(actual) not in {int, float}:
                    return result(
                        AcceptanceStatus.FAILED,
                        "Actual value is not a JSON number.",
                        _preview(actual),
                    )

                try:
                    if not math.isfinite(actual):
                        raise ValueError(
                            "Non-finite numeric value."
                        )

                    difference = abs(
                        Decimal(str(actual))
                        - Decimal(str(expected))
                    )

                    tolerance = Decimal(
                        str(assertion.tolerance)
                    )

                    matched = difference <= tolerance

                except (ValueError, OverflowError):
                    return result(
                        AcceptanceStatus.FAILED,
                        "Numeric value exceeds supported range.",
                    )

                return verdict(
                    matched,
                    "Absolute numeric tolerance comparison.",
                    _preview(actual),
                )

        return result(
            AcceptanceStatus.INCONCLUSIVE,
            "Unsupported assertion type.",
        )

    def evaluate_step(
        self,
        *,
        step_index: int,
        step: AcceptanceStep,
        execution: SandboxExecutionResult,
    ) -> AcceptanceStepResult:

        if type(step_index) is not int or step_index < 1:
            raise ValueError(
                "step_index must be a positive integer."
            )

        return AcceptanceStepResult(
            step_index=step_index,
            assertions=tuple(
                self.evaluate(assertion, execution)
                for assertion in step.assertions
            ),
            elapsed_seconds=execution.elapsed_seconds,
        )