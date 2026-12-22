from datetime import UTC, datetime

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, sessionmaker

from backend.app.models.audit_alert import AuditAlertModel


class AuditAlertRepository:
    """Persist and manage audit alerts."""

    VALID_STATUSES = {"open", "acknowledged", "resolved"}
    VALID_SEVERITIES = {"warning", "critical"}

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    @staticmethod
    def _validate_text(
        value: str,
        field: str,
        max_length: int,
    ) -> None:
        if not value or not value.strip():
            raise ValueError(f"{field} cannot be empty.")

        if len(value) > max_length:
            raise ValueError(f"{field} cannot exceed {max_length} characters.")

    def create(
        self,
        *,
        fingerprint: str,
        severity: str,
        error_code: str,
        message: str,
        first_seen_at: datetime,
        last_seen_at: datetime,
        first_verification_id: str | None = None,
        last_verification_id: str | None = None,
    ) -> AuditAlertModel:
        """Create a new audit alert."""

        self._validate_text(fingerprint, "fingerprint", 64)
        self._validate_text(error_code, "error_code", 64)
        self._validate_text(message, "message", 1024)

        if severity not in self.VALID_SEVERITIES:
            raise ValueError("Invalid alert severity.")

        record = AuditAlertModel(
            fingerprint=fingerprint,
            status="open",
            severity=severity,
            error_code=error_code,
            message=message,
            occurrence_count=1,
            first_verification_id=first_verification_id,
            last_verification_id=last_verification_id,
            first_seen_at=first_seen_at,
            last_seen_at=last_seen_at,
        )

        with self._session_factory.begin() as session:
            session.add(record)
            session.flush()
            session.refresh(record)
            session.expunge(record)

        return record

    def get(
        self,
        alert_id: str,
    ) -> AuditAlertModel | None:
        """Retrieve an alert by ID."""

        with self._session_factory() as session:
            record = session.get(AuditAlertModel, alert_id)

            if record is None:
                return None

            session.expunge(record)
            return record

    def get_by_fingerprint(
        self,
        fingerprint: str,
    ) -> AuditAlertModel | None:
        """Retrieve an alert by its unique fingerprint."""

        with self._session_factory() as session:
            record = session.scalar(
                select(AuditAlertModel).where(AuditAlertModel.fingerprint == fingerprint)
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
        severity: str | None = None,
    ) -> tuple[list[AuditAlertModel], int]:
        """List alerts with filtering and pagination."""

        if offset < 0:
            raise ValueError("offset cannot be negative.")

        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100.")

        conditions = []

        if status is not None:
            if status not in self.VALID_STATUSES:
                raise ValueError("Invalid alert status.")

            conditions.append(AuditAlertModel.status == status)

        if severity is not None:
            if severity not in self.VALID_SEVERITIES:
                raise ValueError("Invalid alert severity.")

            conditions.append(AuditAlertModel.severity == severity)

        count_statement = select(func.count()).select_from(AuditAlertModel).where(*conditions)

        list_statement = (
            select(AuditAlertModel)
            .where(*conditions)
            .order_by(
                AuditAlertModel.created_at.desc(),
                AuditAlertModel.id.asc(),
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

    def update_occurrence(
        self,
        fingerprint: str,
        *,
        last_seen_at: datetime,
        last_verification_id: str | None,
        message: str,
        severity: str,
    ) -> AuditAlertModel | None:
        """Atomically increment an existing alert's occurrence count."""

        self._validate_text(message, "message", 1024)

        if severity not in self.VALID_SEVERITIES:
            raise ValueError("Invalid alert severity.")

        with self._session_factory.begin() as session:
            result = session.execute(
                update(AuditAlertModel)
                .where(AuditAlertModel.fingerprint == fingerprint)
                .values(
                    occurrence_count=AuditAlertModel.occurrence_count + 1,
                    last_seen_at=last_seen_at,
                    last_verification_id=last_verification_id,
                    message=message,
                    severity=severity,
                    status="open",
                    acknowledged_by=None,
                    acknowledged_at=None,
                    resolved_by=None,
                    resolved_at=None,
                    updated_at=datetime.now(UTC),
                )
            )

            if result.rowcount == 0:
                return None

            record = session.scalar(
                select(AuditAlertModel).where(AuditAlertModel.fingerprint == fingerprint)
            )

            if record is None:
                return None

            session.expunge(record)
            return record

    def acknowledge(
        self,
        alert_id: str,
        *,
        acknowledged_by: str,
    ) -> AuditAlertModel | None:
        """Acknowledge an open alert."""

        self._validate_text(acknowledged_by, "acknowledged_by", 128)

        with self._session_factory.begin() as session:
            record = session.scalar(
                select(AuditAlertModel).where(AuditAlertModel.id == alert_id).with_for_update()
            )

            if record is None:
                return None

            if record.status != "open":
                raise ValueError("Only open alerts can be acknowledged.")

            record.status = "acknowledged"
            record.acknowledged_by = acknowledged_by
            record.acknowledged_at = datetime.now(UTC)
            record.updated_at = datetime.now(UTC)

            session.flush()
            session.expunge(record)

            return record

    def resolve_active(
        self,
        *,
        resolved_by: str,
        resolved_at: datetime,
    ) -> int:
        """Automatically resolve all open and acknowledged audit alerts."""

        self._validate_text(resolved_by, "resolved_by", 128)

        with self._session_factory.begin() as session:
            records = session.scalars(
                select(AuditAlertModel)
                .where(AuditAlertModel.status.in_({"open", "acknowledged"}))
                .with_for_update()
            ).all()

            for record in records:
                record.status = "resolved"
                record.resolved_by = resolved_by
                record.resolved_at = resolved_at
                record.updated_at = resolved_at

            session.flush()

            return len(records)

    def resolve(
        self,
        alert_id: str,
        *,
        resolved_by: str,
    ) -> AuditAlertModel | None:
        """Resolve an open or acknowledged alert."""

        self._validate_text(resolved_by, "resolved_by", 128)

        with self._session_factory.begin() as session:
            record = session.scalar(
                select(AuditAlertModel).where(AuditAlertModel.id == alert_id).with_for_update()
            )

            if record is None:
                return None

            if record.status == "resolved":
                raise ValueError("Alert is already resolved.")

            record.status = "resolved"
            record.resolved_by = resolved_by
            record.resolved_at = datetime.now(UTC)
            record.updated_at = datetime.now(UTC)

            session.flush()
            session.expunge(record)

            return record
