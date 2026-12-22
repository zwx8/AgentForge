from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Index,
    Integer,
    String,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.db.base import Base


class AuditVerificationModel(Base):
    """Persisted result of an approval audit-chain verification."""

    __tablename__ = "audit_verification_history"

    __table_args__ = (
        CheckConstraint(
            "status IN ('valid', 'invalid')",
            name="ck_audit_verification_status",
        ),
        CheckConstraint(
            "checked_records >= 0",
            name="ck_audit_verification_checked_records",
        ),
        CheckConstraint(
            "last_sequence >= 0",
            name="ck_audit_verification_last_sequence",
        ),
        CheckConstraint(
            "duration_ms >= 0",
            name="ck_audit_verification_duration",
        ),
        Index(
            "ix_audit_verification_status_completed",
            "status",
            "completed_at",
        ),
        Index(
            "ix_audit_verification_completed_at",
            "completed_at",
        ),
    )

    id: Mapped[str] = mapped_column(
        String(64),
        primary_key=True,
        default=lambda: uuid4().hex,
    )

    status: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
    )

    checked_records: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )

    last_sequence: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False,
        default=0,
    )

    last_hash: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    error_code: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
    )

    error_message: Mapped[str | None] = mapped_column(
        String(1024),
        nullable=True,
    )

    triggered_by: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
        default="manual",
    )

    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    completed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    duration_ms: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
        server_default=func.now(),
    )
