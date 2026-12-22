from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    CheckConstraint,
    DateTime,
    Index,
    Integer,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.db.base import Base


class ToolApprovalAuditLogModel(Base):
    """Immutable audit event with a cryptographic hash chain."""

    __tablename__ = "tool_approval_audit_logs"

    __table_args__ = (
        Index(
            "ix_approval_audit_request_created",
            "request_id",
            "created_at",
        ),
        Index(
            "ix_approval_audit_event_created",
            "event_type",
            "created_at",
        ),
        Index(
            "ix_approval_audit_actor",
            "actor_id",
        ),
        UniqueConstraint(
            "chain_sequence",
            name="uq_approval_audit_chain_sequence",
        ),
        UniqueConstraint(
            "entry_hash",
            name="uq_approval_audit_entry_hash",
        ),
    )

    id: Mapped[str] = mapped_column(
        String(64),
        primary_key=True,
    )

    request_id: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True,
    )

    event_type: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    actor_id: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
    )

    tool_name: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    outcome: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
    )

    details: Mapped[dict[str, Any]] = mapped_column(
        JSON().with_variant(JSONB, "postgresql"),
        nullable=False,
        default=dict,
    )

    chain_sequence: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False,
    )

    previous_hash: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    entry_hash: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
        server_default=func.now(),
    )


class ToolApprovalAuditChainStateModel(Base):
    """Singleton row serializing global audit-chain appends."""

    __tablename__ = "tool_approval_audit_chain_state"

    __table_args__ = (
        CheckConstraint(
            "id = 1",
            name="ck_approval_audit_chain_singleton",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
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

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
        onupdate=func.now(),
        server_default=func.now(),
    )
