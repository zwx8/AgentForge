from datetime import UTC, datetime

from sqlalchemy import (
    JSON,
    DateTime,
    Index,
    String,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.db.base import Base


class ToolApprovalRequestModel(Base):
    """Persistent human approval request for tool execution."""

    __tablename__ = "tool_approval_requests"

    __table_args__ = (
        Index(
            "ix_tool_approval_status_expires",
            "status",
            "expires_at",
        ),
        Index(
            "ix_tool_approval_requester",
            "requester_id",
        ),
    )

    id: Mapped[str] = mapped_column(
        String(64),
        primary_key=True,
    )

    tool_name: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True,
    )

    arguments: Mapped[dict] = mapped_column(
        JSON().with_variant(JSONB, "postgresql"),
        nullable=False,
    )

    arguments_hash: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    requester_id: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
    )

    approver_id: Mapped[str | None] = mapped_column(
        String(128),
        nullable=True,
    )

    status: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
        default="pending",
        server_default="pending",
    )

    token_hash: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
        unique=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
        server_default=func.now(),
    )

    approved_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    consumed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )
