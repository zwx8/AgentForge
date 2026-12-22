from dataclasses import dataclass
from datetime import UTC, datetime
from time import perf_counter

from sqlalchemy.orm import Session, sessionmaker

from backend.app.models.audit_verification import AuditVerificationModel
from backend.app.tools.audit_verification_repository import (
    AuditVerificationRepository,
)
from backend.app.tools.audit_verifier import (
    ApprovalAuditVerifier,
    AuditVerificationResult,
)


@dataclass(frozen=True, slots=True)
class AuditVerificationRun:
    """A completed verification together with its persisted history."""

    history_id: str
    result: AuditVerificationResult
    started_at: datetime
    completed_at: datetime
    duration_ms: int


class AuditVerificationService:
    """Execute audit verification and persist every completed result."""

    def __init__(
        self,
        *,
        session_factory: sessionmaker[Session],
    ) -> None:
        self._verifier = ApprovalAuditVerifier(session_factory)

        self._repository = AuditVerificationRepository(session_factory)

    def run(
        self,
        *,
        triggered_by: str = "manual",
    ) -> AuditVerificationRun:
        """Verify the audit chain and persist the verification result."""

        if not triggered_by or len(triggered_by) > 128:
            raise ValueError("triggered_by must contain 1 to 128 characters.")

        started_at = datetime.now(UTC)
        start_counter = perf_counter()

        result = self._verifier.verify()

        completed_at = datetime.now(UTC)

        duration_ms = max(
            0,
            int((perf_counter() - start_counter) * 1000),
        )

        record: AuditVerificationModel = self._repository.create(
            status="valid" if result.valid else "invalid",
            checked_records=result.checked_records,
            last_sequence=result.last_sequence,
            last_hash=result.last_hash,
            error_code=result.error_code,
            error_message=result.error_message,
            triggered_by=triggered_by,
            started_at=started_at,
            completed_at=completed_at,
            duration_ms=duration_ms,
        )

        return AuditVerificationRun(
            history_id=record.id,
            result=result,
            started_at=started_at,
            completed_at=completed_at,
            duration_ms=duration_ms,
        )

    def get_history(
        self,
        verification_id: str,
    ) -> AuditVerificationModel | None:
        """Retrieve one persisted verification result."""

        return self._repository.get(verification_id)

    def list_history(
        self,
        *,
        offset: int = 0,
        limit: int = 20,
        status: str | None = None,
        triggered_by: str | None = None,
    ) -> tuple[list[AuditVerificationModel], int]:
        """Query verification history with pagination and filters."""

        return self._repository.list(
            offset=offset,
            limit=limit,
            status=status,
            triggered_by=triggered_by,
        )
