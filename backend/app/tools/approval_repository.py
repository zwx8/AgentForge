from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker

from backend.app.models.tool_approval import (
    ToolApprovalRequestModel,
)
from backend.app.models.tool_approval_audit import (
    ToolApprovalAuditChainStateModel,
    ToolApprovalAuditLogModel,
)
from backend.app.tools.audit_chain import calculate_audit_hash


def _ensure_utc(value: datetime) -> datetime:
    """Normalize database datetimes to UTC-aware values."""

    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)

    return value.astimezone(UTC)


class PostgreSQLApprovalRepository:
    """PostgreSQL persistence with atomic audit logging."""

    def __init__(self, session_factory: sessionmaker):
        self._session_factory = session_factory

    @staticmethod
    def _write_audit(
        session: Any,
        *,
        record: ToolApprovalRequestModel,
        event_type: str,
        actor_id: str,
        outcome: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Append one audit event to the globally serialized hash chain."""

        # Lock the singleton chain state row.
        # All audit writers must acquire this lock in the same transaction.
        chain_state = session.scalar(
            select(ToolApprovalAuditChainStateModel)
            .where(ToolApprovalAuditChainStateModel.id == 1)
            .with_for_update()
        )

        if chain_state is None:
            raise RuntimeError("Approval audit chain state is not initialized.")

        event_details = details or {}
        created_at = datetime.now(UTC)
        sequence = chain_state.last_sequence + 1
        previous_hash = chain_state.last_hash

        event_id = uuid4().hex

        entry_hash = calculate_audit_hash(
            sequence=sequence,
            previous_hash=previous_hash,
            event_id=event_id,
            request_id=record.id,
            event_type=event_type,
            actor_id=actor_id,
            tool_name=record.tool_name,
            outcome=outcome,
            details=event_details,
            created_at=created_at,
        )

        audit_record = ToolApprovalAuditLogModel(
            id=event_id,
            request_id=record.id,
            event_type=event_type,
            actor_id=actor_id,
            tool_name=record.tool_name,
            outcome=outcome,
            details=event_details,
            chain_sequence=sequence,
            previous_hash=previous_hash,
            entry_hash=entry_hash,
            created_at=created_at,
        )

        session.add(audit_record)

        chain_state.last_sequence = sequence
        chain_state.last_hash = entry_hash
        chain_state.updated_at = created_at

        # Flush both changes inside the existing transaction.
        session.flush()

    def create(
        self,
        *,
        request_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        arguments_hash: str,
        requester_id: str,
        expires_at: datetime,
    ) -> ToolApprovalRequestModel:
        """Create an approval request and its audit event atomically."""

        with self._session_factory.begin() as session:
            record = ToolApprovalRequestModel(
                id=request_id,
                tool_name=tool_name,
                arguments=arguments,
                arguments_hash=arguments_hash,
                requester_id=requester_id,
                status="pending",
                expires_at=expires_at,
            )

            session.add(record)
            session.flush()

            self._write_audit(
                session,
                record=record,
                event_type="approval_created",
                actor_id=requester_id,
                outcome="success",
            )

            session.flush()
            session.refresh(record)
            session.expunge(record)

            return record

    def get(
        self,
        request_id: str,
    ) -> ToolApprovalRequestModel | None:
        """Retrieve one approval request."""

        with self._session_factory() as session:
            record = session.get(
                ToolApprovalRequestModel,
                request_id,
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
        tool_name: str | None = None,
        requester_id: str | None = None,
    ) -> tuple[list[ToolApprovalRequestModel], int]:
        """Return filtered approval requests and their total count."""

        conditions = []

        if status is not None:
            conditions.append(ToolApprovalRequestModel.status == status)

        if tool_name is not None:
            conditions.append(ToolApprovalRequestModel.tool_name == tool_name)

        if requester_id is not None:
            conditions.append(ToolApprovalRequestModel.requester_id == requester_id)

        count_statement = (
            select(func.count()).select_from(ToolApprovalRequestModel).where(*conditions)
        )

        list_statement = (
            select(ToolApprovalRequestModel)
            .where(*conditions)
            .order_by(
                ToolApprovalRequestModel.created_at.desc(),
                ToolApprovalRequestModel.id.asc(),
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

    def approve(
        self,
        request_id: str,
        *,
        approver_id: str,
        token_hash: str,
    ) -> str:
        """Approve a pending request and record the audit event."""

        now = datetime.now(UTC)

        with self._session_factory.begin() as session:
            record = session.scalar(
                select(ToolApprovalRequestModel)
                .where(ToolApprovalRequestModel.id == request_id)
                .with_for_update()
            )

            if record is None:
                return "not_found"

            if record.status != "pending":
                return "invalid_state"

            if now >= _ensure_utc(record.expires_at):
                record.status = "expired"

                self._write_audit(
                    session,
                    record=record,
                    event_type="approval_expired",
                    actor_id=approver_id,
                    outcome="expired",
                    details={"trigger": "approve"},
                )

                return "expired"

            record.status = "approved"
            record.approver_id = approver_id
            record.token_hash = token_hash
            record.approved_at = now

            self._write_audit(
                session,
                record=record,
                event_type="approval_approved",
                actor_id=approver_id,
                outcome="success",
            )

            return "approved"

    def reject(
        self,
        request_id: str,
        *,
        approver_id: str,
    ) -> str:
        """Reject a pending request and record the audit event."""

        now = datetime.now(UTC)

        with self._session_factory.begin() as session:
            record = session.scalar(
                select(ToolApprovalRequestModel)
                .where(ToolApprovalRequestModel.id == request_id)
                .with_for_update()
            )

            if record is None:
                return "not_found"

            if record.status != "pending":
                return "invalid_state"

            if now >= _ensure_utc(record.expires_at):
                record.status = "expired"

                self._write_audit(
                    session,
                    record=record,
                    event_type="approval_expired",
                    actor_id=approver_id,
                    outcome="expired",
                    details={"trigger": "reject"},
                )

                return "expired"

            record.status = "rejected"
            record.approver_id = approver_id

            self._write_audit(
                session,
                record=record,
                event_type="approval_rejected",
                actor_id=approver_id,
                outcome="success",
            )

            return "rejected"

    def list_audit_logs(
        self,
        *,
        offset: int = 0,
        limit: int = 20,
        request_id: str | None = None,
        event_type: str | None = None,
        actor_id: str | None = None,
    ) -> tuple[list[ToolApprovalAuditLogModel], int]:
        """List audit events with filtering and pagination."""

        conditions = []

        if request_id is not None:
            conditions.append(ToolApprovalAuditLogModel.request_id == request_id)

        if event_type is not None:
            conditions.append(ToolApprovalAuditLogModel.event_type == event_type)

        if actor_id is not None:
            conditions.append(ToolApprovalAuditLogModel.actor_id == actor_id)

        count_statement = (
            select(func.count()).select_from(ToolApprovalAuditLogModel).where(*conditions)
        )

        list_statement = (
            select(ToolApprovalAuditLogModel)
            .where(*conditions)
            .order_by(
                ToolApprovalAuditLogModel.created_at.desc(),
                ToolApprovalAuditLogModel.id.desc(),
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

    def consume(
        self,
        token_hash: str,
        *,
        tool_name: str,
        arguments_hash: str,
    ) -> str:
        """Consume an approved token exactly once."""

        now = datetime.now(UTC)

        with self._session_factory.begin() as session:
            record = session.scalar(
                select(ToolApprovalRequestModel)
                .where(ToolApprovalRequestModel.token_hash == token_hash)
                .with_for_update()
            )

            if record is None:
                return "not_found"

            if record.status != "approved":
                return "invalid_state"

            if now >= _ensure_utc(record.expires_at):
                record.status = "expired"

                self._write_audit(
                    session,
                    record=record,
                    event_type="approval_expired",
                    actor_id="tool-executor",
                    outcome="expired",
                    details={"trigger": "consume"},
                )

                return "expired"

            if record.tool_name != tool_name:
                self._write_audit(
                    session,
                    record=record,
                    event_type="approval_consume_denied",
                    actor_id="tool-executor",
                    outcome="tool_mismatch",
                )

                return "tool_mismatch"

            if record.arguments_hash != arguments_hash:
                self._write_audit(
                    session,
                    record=record,
                    event_type="approval_consume_denied",
                    actor_id="tool-executor",
                    outcome="arguments_mismatch",
                )

                return "arguments_mismatch"

            record.status = "consumed"
            record.consumed_at = now

            self._write_audit(
                session,
                record=record,
                event_type="approval_consumed",
                actor_id="tool-executor",
                outcome="success",
            )

            return "consumed"
