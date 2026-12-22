from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from backend.app.models.audit_verification import AuditVerificationModel


class AuditVerificationRepository:
    """Persist and query audit verification history."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def create(
        self,
        *,
        status: str,
        checked_records: int,
        last_sequence: int,
        last_hash: str,
        triggered_by: str,
        started_at,
        completed_at,
        duration_ms: int,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> AuditVerificationModel:
        """Persist one completed audit verification."""

        if status not in {"valid", "invalid"}:
            raise ValueError("status must be 'valid' or 'invalid'.")

        if checked_records < 0 or last_sequence < 0:
            raise ValueError("Verification counters cannot be negative.")

        if duration_ms < 0:
            raise ValueError("duration_ms cannot be negative.")

        if not triggered_by or len(triggered_by) > 128:
            raise ValueError("triggered_by must contain 1 to 128 characters.")

        record = AuditVerificationModel(
            status=status,
            checked_records=checked_records,
            last_sequence=last_sequence,
            last_hash=last_hash,
            triggered_by=triggered_by,
            started_at=started_at,
            completed_at=completed_at,
            duration_ms=duration_ms,
            error_code=error_code,
            error_message=error_message,
        )

        with self._session_factory.begin() as session:
            session.add(record)
            session.flush()
            session.refresh(record)
            session.expunge(record)

        return record

    def get(
        self,
        verification_id: str,
    ) -> AuditVerificationModel | None:
        """Retrieve one verification history record."""

        with self._session_factory() as session:
            record = session.get(
                AuditVerificationModel,
                verification_id,
            )

            if record is None:
                return None

            session.expunge(record)
            return record

    def list(
        self,
        *,
        offset: int = 0,
        limit: int = 20,
        status: str | None = None,
        triggered_by: str | None = None,
    ) -> tuple[list[AuditVerificationModel], int]:
        """Return filtered verification history and total count."""

        if offset < 0:
            raise ValueError("offset cannot be negative.")

        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100.")

        conditions = []

        if status is not None:
            if status not in {"valid", "invalid"}:
                raise ValueError("Invalid verification status.")

            conditions.append(AuditVerificationModel.status == status)

        if triggered_by is not None:
            conditions.append(AuditVerificationModel.triggered_by == triggered_by)

        count_statement = (
            select(func.count()).select_from(AuditVerificationModel).where(*conditions)
        )

        list_statement = (
            select(AuditVerificationModel)
            .where(*conditions)
            .order_by(
                AuditVerificationModel.completed_at.desc(),
                AuditVerificationModel.id.asc(),
            )
            .offset(offset)
            .limit(limit)
        )

        with self._session_factory() as session:
            total = session.scalar(count_statement) or 0

            records = list(session.scalars(list_statement).all())

            for record in records:
                session.expunge(record)

            return records, total
