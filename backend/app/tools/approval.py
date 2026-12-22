from __future__ import annotations

import hashlib
import json
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from threading import RLock
from typing import Any, Literal, Protocol

ApprovalStatus = Literal[
    "pending",
    "approved",
    "rejected",
    "consumed",
    "expired",
]


class ApprovalConsumer(Protocol):
    """Common interface for approval token consumers."""

    def consume(
        self,
        token: str,
        *,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> None:
        """Validate and atomically consume an approval token."""


class ApprovalError(Exception):
    """Base exception for approval errors."""


class ApprovalNotFoundError(ApprovalError):
    """Approval request does not exist."""


class ApprovalPermissionError(ApprovalError):
    """Approver is not authorized."""


class ApprovalStateError(ApprovalError):
    """Approval request is in an invalid state."""


class ApprovalTokenError(ApprovalError):
    """Approval token is invalid or unusable."""


@dataclass(frozen=True)
class ApprovalRequest:
    id: str
    tool_name: str
    arguments_hash: str
    requester_id: str
    status: ApprovalStatus
    created_at: datetime
    expires_at: datetime


@dataclass
class _ApprovalRecord:
    request: ApprovalRequest
    token_hash: str | None = None
    approver_id: str | None = None


def _hash_arguments(arguments: dict[str, Any]) -> str:
    """Create a deterministic digest of JSON-compatible arguments."""

    try:
        canonical = json.dumps(
            arguments,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ApprovalTokenError("Approval arguments must be valid JSON data.") from exc

    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class ApprovalService:
    """Thread-safe, one-time approval service.

    Authorization must be supplied by a trusted identity/permission
    provider. This service does not authenticate users itself.
    """

    def __init__(
        self,
        *,
        authorize_approver: Callable[[str, str], bool],
        default_ttl_seconds: int = 300,
    ) -> None:
        if default_ttl_seconds < 1:
            raise ValueError("default_ttl_seconds must be positive.")

        self._authorize_approver = authorize_approver
        self._default_ttl_seconds = default_ttl_seconds
        self._records: dict[str, _ApprovalRecord] = {}
        self._lock = RLock()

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

        if ttl < 1:
            raise ValueError("ttl_seconds must be positive.")

        now = datetime.now(UTC)

        request = ApprovalRequest(
            id=secrets.token_urlsafe(24),
            tool_name=tool_name,
            arguments_hash=_hash_arguments(arguments),
            requester_id=requester_id,
            status="pending",
            created_at=now,
            expires_at=now + timedelta(seconds=ttl),
        )

        with self._lock:
            self._records[request.id] = _ApprovalRecord(
                request=request,
            )

        return request

    def approve(
        self,
        request_id: str,
        *,
        approver_id: str,
    ) -> str:
        if not approver_id.strip():
            raise ApprovalPermissionError("A valid approver identity is required.")

        with self._lock:
            record = self._records.get(request_id)

            if record is None:
                raise ApprovalNotFoundError("Approval request not found.")

            request = record.request

            if request.status != "pending":
                raise ApprovalStateError("Only pending requests can be approved.")

            if datetime.now(UTC) >= request.expires_at:
                record.request = ApprovalRequest(
                    **{
                        **request.__dict__,
                        "status": "expired",
                    }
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

            record.token_hash = _hash_token(token)
            record.approver_id = approver_id

            record.request = ApprovalRequest(
                **{
                    **request.__dict__,
                    "status": "approved",
                }
            )

            return token

    def reject(
        self,
        request_id: str,
        *,
        approver_id: str,
    ) -> None:
        if not approver_id.strip():
            raise ApprovalPermissionError("A valid approver identity is required.")

        with self._lock:
            record = self._records.get(request_id)

            if record is None:
                raise ApprovalNotFoundError("Approval request not found.")

            request = record.request

            if request.status != "pending":
                raise ApprovalStateError("Only pending requests can be rejected.")

            if datetime.now(UTC) >= request.expires_at:
                record.request = ApprovalRequest(
                    **{
                        **request.__dict__,
                        "status": "expired",
                    }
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

            record.request = ApprovalRequest(
                **{
                    **request.__dict__,
                    "status": "rejected",
                }
            )

    def consume(
        self,
        token: str,
        *,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> None:
        """Validate and atomically consume an approval token."""

        if not token:
            raise ApprovalTokenError("Approval token is required.")

        supplied_hash = _hash_token(token)
        arguments_hash = _hash_arguments(arguments)

        with self._lock:
            record = next(
                (item for item in self._records.values() if item.token_hash == supplied_hash),
                None,
            )

            if record is None:
                raise ApprovalTokenError("Invalid approval token.")

            request = record.request

            if request.status != "approved":
                raise ApprovalTokenError(
                    "Approval token has already been consumed or is no longer valid."
                )

            if datetime.now(UTC) >= request.expires_at:
                record.request = ApprovalRequest(
                    **{
                        **request.__dict__,
                        "status": "expired",
                    }
                )
                raise ApprovalTokenError("Approval token has expired.")

            if request.tool_name != tool_name:
                raise ApprovalTokenError("Approval token does not match the tool.")

            if request.arguments_hash != arguments_hash:
                raise ApprovalTokenError("Approval token does not match the arguments.")

            record.request = ApprovalRequest(
                **{
                    **request.__dict__,
                    "status": "consumed",
                }
            )

    def get_request(
        self,
        request_id: str,
    ) -> ApprovalRequest:
        with self._lock:
            record = self._records.get(request_id)

            if record is None:
                raise ApprovalNotFoundError("Approval request not found.")

            return record.request
