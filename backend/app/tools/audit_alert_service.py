import hashlib
from datetime import datetime

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from backend.app.models.audit_alert import AuditAlertModel
from backend.app.tools.audit_alert_repository import AuditAlertRepository
from backend.app.tools.audit_verification_service import AuditVerificationRun


class AuditAlertService:
    """Generate, deduplicate, and manage audit verification alerts."""

    def __init__(
        self,
        *,
        session_factory: sessionmaker[Session],
    ) -> None:
        self._repository = AuditAlertRepository(session_factory)

    @staticmethod
    def generate_fingerprint(error_code: str) -> str:
        """Generate a stable fingerprint for the same error category."""

        normalized_code = error_code.strip().lower()

        if not normalized_code:
            raise ValueError("error_code cannot be empty.")

        return hashlib.sha256(normalized_code.encode("utf-8")).hexdigest()

    @staticmethod
    def classify_severity(error_code: str) -> str:
        """Classify audit integrity failures."""

        critical_errors = {
            "chain_state_missing",
            "sequence_mismatch",
            "previous_hash_mismatch",
            "entry_hash_mismatch",
            "chain_sequence_state_mismatch",
            "chain_hash_state_mismatch",
        }

        if error_code.strip().lower() in critical_errors:
            return "critical"

        return "warning"

    def process_verification(
        self,
        verification: AuditVerificationRun,
    ) -> AuditAlertModel | None:
        """Create or update an alert from a verification result."""

        result = verification.result

        # A valid audit chain automatically resolves active alerts.
        if result.valid:
            self._repository.resolve_active(
                resolved_by="system:audit-recovery",
                resolved_at=verification.completed_at,
            )
            return None

        error_code = (result.error_code or "audit_verification_failed").strip().lower()

        if not error_code or len(error_code) > 64:
            raise ValueError("Invalid audit verification error code.")

        message = (result.error_message or "Audit verification failed.")[:1024]

        fingerprint = self.generate_fingerprint(error_code)

        severity = self.classify_severity(error_code)

        observed_at: datetime = verification.completed_at

        existing = self._repository.get_by_fingerprint(fingerprint)

        if existing is not None:
            updated = self._repository.update_occurrence(
                fingerprint,
                last_seen_at=observed_at,
                last_verification_id=verification.history_id,
                message=message,
                severity=severity,
            )

            if updated is None:
                raise RuntimeError("Existing audit alert disappeared during update.")

            return updated

        try:
            return self._repository.create(
                fingerprint=fingerprint,
                severity=severity,
                error_code=error_code,
                message=message,
                first_seen_at=observed_at,
                last_seen_at=observed_at,
                first_verification_id=verification.history_id,
                last_verification_id=verification.history_id,
            )
        except IntegrityError:
            # Another worker may have inserted the same fingerprint.
            # Retry as an occurrence update after the failed transaction
            # has been rolled back by the repository.
            updated = self._repository.update_occurrence(
                fingerprint,
                last_seen_at=observed_at,
                last_verification_id=verification.history_id,
                message=message,
                severity=severity,
            )

            if updated is None:
                raise

            return updated

    def get_alert(
        self,
        alert_id: str,
    ) -> AuditAlertModel | None:
        """Retrieve an alert."""

        return self._repository.get(alert_id)

    def list_alerts(
        self,
        *,
        offset: int = 0,
        limit: int = 20,
        status: str | None = None,
        severity: str | None = None,
    ) -> tuple[list[AuditAlertModel], int]:
        """List alerts with pagination and filters."""

        return self._repository.list(
            offset=offset,
            limit=limit,
            status=status,
            severity=severity,
        )

    def acknowledge(
        self,
        alert_id: str,
        *,
        acknowledged_by: str,
    ) -> AuditAlertModel | None:
        """Acknowledge an open alert."""

        return self._repository.acknowledge(
            alert_id,
            acknowledged_by=acknowledged_by,
        )

    def resolve(
        self,
        alert_id: str,
        *,
        resolved_by: str,
    ) -> AuditAlertModel | None:
        """Resolve an open or acknowledged alert."""

        return self._repository.resolve(
            alert_id,
            resolved_by=resolved_by,
        )
