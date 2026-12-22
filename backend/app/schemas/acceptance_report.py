"""Independent acceptance execution results."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum


class AcceptanceStatus(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    INCONCLUSIVE = "inconclusive"
    BLOCKED = "blocked"


def aggregate_status(
    statuses: tuple[AcceptanceStatus, ...],
) -> AcceptanceStatus:
    """Fail closed when evidence is incomplete."""

    if not statuses:
        return AcceptanceStatus.INCONCLUSIVE

    for status in (
        AcceptanceStatus.FAILED,
        AcceptanceStatus.BLOCKED,
        AcceptanceStatus.INCONCLUSIVE,
    ):
        if status in statuses:
            return status

    if all(s == AcceptanceStatus.PASSED for s in statuses):
        return AcceptanceStatus.PASSED

    return AcceptanceStatus.INCONCLUSIVE


@dataclass(frozen=True, slots=True)
class AssertionResult:
    kind: str
    status: AcceptanceStatus
    message: str
    expected: str | None = None
    actual: str | None = None
    pointer: str | None = None

    @property
    def passed(self) -> bool:
        return self.status == AcceptanceStatus.PASSED

    def to_payload(self) -> dict:
        return {
            **asdict(self),
            "status": self.status.value,
            "passed": self.passed,
        }


@dataclass(frozen=True, slots=True)
class AcceptanceStepResult:
    step_index: int
    assertions: tuple[AssertionResult, ...]
    elapsed_seconds: float = 0.0
    blocked_reason: str | None = None
    diagnostics: dict | None = None

    @property
    def status(self) -> AcceptanceStatus:
        if self.blocked_reason is not None:
            return AcceptanceStatus.BLOCKED

        return aggregate_status(
            tuple(a.status for a in self.assertions)
        )

    def to_payload(self) -> dict:
        return {
            "step_index": self.step_index,
            "status": self.status.value,
            "elapsed_seconds": self.elapsed_seconds,
            "blocked_reason": self.blocked_reason,
            "diagnostics": self.diagnostics,
            "assertions": [
                a.to_payload() for a in self.assertions
            ],
        }


@dataclass(frozen=True, slots=True)
class AcceptanceCaseResult:
    case_id: str
    title: str
    steps: tuple[AcceptanceStepResult, ...]
    expected_step_count: int
    blocked_reason: str | None = None

    @property
    def status(self) -> AcceptanceStatus:
        if self.blocked_reason is not None:
            return AcceptanceStatus.BLOCKED

        statuses = tuple(s.status for s in self.steps)

        if (
            self.expected_step_count < 1
            or tuple(s.step_index for s in self.steps)
            != tuple(range(1, self.expected_step_count + 1))
        ):
            statuses += (AcceptanceStatus.INCONCLUSIVE,)

        return aggregate_status(statuses)

    def to_payload(self) -> dict:
        return {
            "case_id": self.case_id,
            "title": self.title,
            "status": self.status.value,
            "expected_step_count": self.expected_step_count,
            "blocked_reason": self.blocked_reason,
            "steps": [s.to_payload() for s in self.steps],
        }


@dataclass(frozen=True, slots=True)
class AcceptanceReport:
    project_name: str
    acceptance_plan_digest: str
    project_digest: str
    expected_case_ids: tuple[str, ...]
    cases: tuple[AcceptanceCaseResult, ...]
    elapsed_seconds: float = 0.0
    blocked_reason: str | None = None
    requested_launch: str | None = None
    effective_launch: str | None = None
    diagnostics: dict | None = None
    failure_classification: str | None = None

    @property
    def status(self) -> AcceptanceStatus:
        if self.blocked_reason is not None:
            return AcceptanceStatus.BLOCKED

        statuses = tuple(c.status for c in self.cases)

        actual_ids = tuple(c.case_id for c in self.cases)

        if (
            not self.expected_case_ids
            or len(actual_ids) != len(set(actual_ids))
            or len(self.expected_case_ids)
            != len(set(self.expected_case_ids))
            or set(actual_ids) != set(self.expected_case_ids)
        ):
            statuses += (AcceptanceStatus.INCONCLUSIVE,)

        return aggregate_status(statuses)

    @property
    def passed(self) -> bool:
        return self.status == AcceptanceStatus.PASSED

    @property
    def summary(self) -> dict[str, int]:
        return {
            status.value: sum(
                case.status == status
                for case in self.cases
            )
            for status in AcceptanceStatus
        }

    def to_payload(self) -> dict:
        return {
            "project_name": self.project_name,
            "acceptance_plan_digest": (
                self.acceptance_plan_digest
            ),
            "project_digest": self.project_digest,
            "status": self.status.value,
            "passed": self.passed,
            "elapsed_seconds": self.elapsed_seconds,
            "expected_case_ids": list(
                self.expected_case_ids
            ),
            "requested_launch": self.requested_launch,
            "effective_launch": self.effective_launch,
            "diagnostics": self.diagnostics,
            "failure_classification": self.failure_classification,
            "case_count": len(self.cases),
            "summary": self.summary,
            "blocked_reason": self.blocked_reason,
            "cases": [
                case.to_payload()
                for case in self.cases
            ],
        }
