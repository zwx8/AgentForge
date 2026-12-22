from __future__ import annotations

import secrets
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy.orm import sessionmaker

from backend.app.tools.approval import (
    ApprovalNotFoundError,
    ApprovalPermissionError,
    ApprovalRequest,
    ApprovalStateError,
    ApprovalTokenError,
    _hash_arguments,
    _hash_token,
)
from backend.app.tools.approval_repository import (
    PostgreSQLApprovalRepository,
)


def _ensure_utc(value: datetime) -> datetime:
    """Normalize database datetimes to UTC-aware values."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


class PostgreSQLApprovalService:
    """Persistent approval service backed by PostgreSQL."""

    def __init__(
        self,
        *,
        session_factory: sessionmaker,
        authorize_approver: Callable[[str, str], bool],
        default_ttl_seconds: int = 300,
    ) -> None:
        if default_ttl_seconds < 1:
            raise ValueError("default_ttl_seconds must be positive.")

        self._authorize_approver = authorize_approver
        self._default_ttl_seconds = default_ttl_seconds

        self._repository = PostgreSQLApprovalRepository(session_factory)

    @staticmethod
    def _to_request(record: Any) -> ApprovalRequest:
        return ApprovalRequest(
            id=record.id,
            tool_name=record.tool_name,
            arguments_hash=record.arguments_hash,
            requester_id=record.requester_id,
            status=record.status,
            created_at=_ensure_utc(record.created_at),
            expires_at=_ensure_utc(record.expires_at),
        )

    def create_request(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        requester_id: str,
        ttl_seconds: int | None = None,
    ) -> ApprovalRequest:
        if not tool_name.strip():
            raise ValueError("tool_name cannot be empty.")

        if not requester_id.strip():
            raise ValueError("requester_id cannot be empty.")

        if not isinstance(arguments, dict):
            raise ValueError("arguments must be a dictionary.")

        ttl = self._default_ttl_seconds if ttl_seconds is None else ttl_seconds

        if isinstance(ttl, bool) or not isinstance(ttl, int) or ttl < 1:
            raise ValueError("ttl_seconds must be a positive integer.")

        now = datetime.now(UTC)

        request_id = secrets.token_urlsafe(24)
        arguments_hash = _hash_arguments(arguments)
        expires_at = now + timedelta(seconds=ttl)

        record = self._repository.create(
            request_id=request_id,
            tool_name=tool_name,
            arguments=arguments,
            arguments_hash=arguments_hash,
            requester_id=requester_id,
            expires_at=expires_at,
        )

        return self._to_request(record)

    def list_requests(
        self,
        *,
        offset: int = 0,
        limit: int = 20,
        status: str | None = None,
        tool_name: str | None = None,
        requester_id: str | None = None,
    ) -> tuple[list[ApprovalRequest], int]:
        """List approval requests with filters and pagination."""

        if isinstance(offset, bool) or offset < 0:
            raise ValueError("offset must be non-negative.")

        if isinstance(limit, bool) or not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100.")

        records, total = self._repository.list(
            offset=offset,
            limit=limit,
            status=status,
            tool_name=tool_name,
            requester_id=requester_id,
        )

        return [self._to_request(record) for record in records], total

    def approve(
        self,
        request_id: str,
        *,
        approver_id: str,
    ) -> str:
        if not approver_id.strip():
            raise ApprovalPermissionError("A valid approver identity is required.")

        request = self.get_request(request_id)

        if request.status != "pending":
            raise ApprovalStateError("Only pending requests can be approved.")

        if datetime.now(UTC) >= _ensure_utc(request.expires_at):
            self._repository.approve(
                request_id,
                approver_id=approver_id,
                token_hash=_hash_token(secrets.token_urlsafe(32)),
            )
            raise ApprovalStateError("Approval request has expired.")

        try:
            authorized = self._authorize_approver(
                approver_id,
                request.tool_name,
            )
        except Exception as exc:
            raise ApprovalPermissionError("Unable to verify approver permissions.") from exc

        if not authorized:
            raise ApprovalPermissionError("Approver is not authorized.")

        token = secrets.token_urlsafe(32)

        result = self._repository.approve(
            request_id,
            approver_id=approver_id,
            token_hash=_hash_token(token),
        )

        if result == "not_found":
            raise ApprovalNotFoundError("Approval request not found.")

        if result == "expired":
            raise ApprovalStateError("Approval request has expired.")

        if result != "approved":
            raise ApprovalStateError("Only pending requests can be approved.")

        return token

    def reject(
        self,
        request_id: str,
        *,
        approver_id: str,
    ) -> None:
        if not approver_id.strip():
            raise ApprovalPermissionError("A valid approver identity is required.")

        request = self.get_request(request_id)

        if request.status != "pending":
            raise ApprovalStateError("Only pending requests can be rejected.")

        try:
            authorized = self._authorize_approver(
                approver_id,
                request.tool_name,
            )
        except Exception as exc:
            raise ApprovalPermissionError("Unable to verify approver permissions.") from exc

        if not authorized:
            raise ApprovalPermissionError("Approver is not authorized.")

        result = self._repository.reject(
            request_id,
            approver_id=approver_id,
        )

        if result == "not_found":
            raise ApprovalNotFoundError("Approval request not found.")

        if result == "expired":
            raise ApprovalStateError("Approval request has expired.")

        if result != "rejected":
            raise ApprovalStateError("Only pending requests can be rejected.")

    def consume(
        self,
        token: str,
        *,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> None:
        if not token:
            raise ApprovalTokenError("Approval token is required.")

        result = self._repository.consume(
            _hash_token(token),
            tool_name=tool_name,
            arguments_hash=_hash_arguments(arguments),
        )

        errors = {
            "not_found": "Invalid approval token.",
            "invalid_state": ("Approval token has already been consumed or is no longer valid."),
            "expired": "Approval token has expired.",
            "tool_mismatch": ("Approval token does not match the tool."),
            "arguments_mismatch": ("Approval token does not match the arguments."),
        }

        if result != "consumed":
            raise ApprovalTokenError(
                errors.get(
                    result,
                    "Approval token validation failed.",
                )
            )

    def get_request(
        self,
        request_id: str,
    ) -> ApprovalRequest:
        record = self._repository.get(request_id)

        if record is None:
            raise ApprovalNotFoundError("Approval request not found.")

        return self._to_request(record)

    def list_audit_logs(
        self,
        *,
        offset: int = 0,
        limit: int = 20,
        request_id: str | None = None,
        event_type: str | None = None,
        actor_id: str | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """List persisted approval audit events."""

        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("offset must be a non-negative integer.")

        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100.")

        records, total = self._repository.list_audit_logs(
            offset=offset,
            limit=limit,
            request_id=request_id,
            event_type=event_type,
            actor_id=actor_id,
        )

        return [
            {
                "id": record.id,
                "request_id": record.request_id,
                "event_type": record.event_type,
                "actor_id": record.actor_id,
                "tool_name": record.tool_name,
                "outcome": record.outcome,
                "details": record.details,
                "created_at": _ensure_utc(record.created_at),
            }
            for record in records
        ], total
