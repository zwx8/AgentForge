import hashlib
import json
from datetime import UTC, datetime
from typing import Any

GENESIS_HASH = "0" * 64


def canonical_timestamp(value: datetime) -> str:
    """Convert timestamps into a stable UTC representation."""

    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    else:
        value = value.astimezone(UTC)

    return value.isoformat(timespec="microseconds")


def calculate_audit_hash(
    *,
    sequence: int,
    previous_hash: str,
    event_id: str,
    request_id: str,
    event_type: str,
    actor_id: str,
    tool_name: str,
    outcome: str,
    details: dict[str, Any],
    created_at: datetime,
) -> str:
    """Calculate a deterministic SHA-256 audit event hash."""

    payload = {
        "sequence": sequence,
        "previous_hash": previous_hash,
        "id": event_id,
        "request_id": request_id,
        "event_type": event_type,
        "actor_id": actor_id,
        "tool_name": tool_name,
        "outcome": outcome,
        "details": details,
        "created_at": canonical_timestamp(created_at),
    }

    canonical_json = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )

    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
