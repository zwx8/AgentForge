from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import get_settings
from backend.app.main import create_app
from backend.app.models.audit_verification import AuditVerificationModel
from backend.app.models.tool_approval_audit import (
    ToolApprovalAuditChainStateModel,
)

TEST_AGENT_API_KEY = "test-agent-api-key"
TEST_ADMIN_API_KEY = "test-admin-api-key"
TEST_ADMIN_ID = "test-admin"

API_PREFIX = get_settings().api_v1_prefix.rstrip("/")
APPROVAL_URL = f"{API_PREFIX}/approvals"
AUDIT_VERIFY_URL = f"{APPROVAL_URL}/audit/verify"
AUDIT_HISTORY_URL = f"{APPROVAL_URL}/audit/verifications"


@pytest.fixture
def audit_history_client(
    session_factory: sessionmaker[Session],
) -> Generator[TestClient, None, None]:
    """Create an isolated application for audit history API tests."""

    app = create_app(
        session_factory=session_factory,
        api_key=TEST_AGENT_API_KEY,
        approval_admin_api_key=TEST_ADMIN_API_KEY,
    )

    app.state.approval_admin_id = TEST_ADMIN_ID

    with TestClient(
        app,
        headers={
            "X-AgentForge-API-Key": TEST_AGENT_API_KEY,
        },
    ) as test_client:
        yield test_client


def admin_headers() -> dict[str, str]:
    """Return administrator authentication headers."""

    return {
        "X-AgentForge-Admin-Key": TEST_ADMIN_API_KEY,
    }


def run_verification(client: TestClient) -> dict:
    """Execute one audit verification as administrator."""

    response = client.post(
        AUDIT_VERIFY_URL,
        headers=admin_headers(),
    )

    assert response.status_code == 200

    return response.json()


def test_admin_can_run_verification_and_persist_history(
    audit_history_client: TestClient,
    session_factory: sessionmaker[Session],
) -> None:
    """A verification run is persisted in the history table."""

    data = run_verification(audit_history_client)

    assert data["history_id"]
    assert data["valid"] is True
    assert data["checked_records"] >= 0
    assert data["last_sequence"] >= 0
    assert len(data["last_hash"]) == 64
    assert data["duration_ms"] >= 0
    assert data["started_at"]
    assert data["completed_at"]

    with session_factory() as session:
        record = session.get(
            AuditVerificationModel,
            data["history_id"],
        )

        assert record is not None
        assert record.status == "valid"
        assert record.triggered_by == TEST_ADMIN_ID
        assert record.checked_records == data["checked_records"]


def test_admin_can_list_verification_history(
    audit_history_client: TestClient,
) -> None:
    """An administrator can retrieve verification history."""

    first = run_verification(audit_history_client)
    second = run_verification(audit_history_client)

    response = audit_history_client.get(
        AUDIT_HISTORY_URL,
        headers=admin_headers(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 2
    assert len(data["items"]) == 2
    assert data["offset"] == 0
    assert data["limit"] == 20

    history_ids = {item["id"] for item in data["items"]}

    assert first["history_id"] in history_ids
    assert second["history_id"] in history_ids


def test_admin_can_filter_history_by_status(
    audit_history_client: TestClient,
    session_factory: sessionmaker[Session],
) -> None:
    """Verification history can be filtered by valid or invalid status."""

    valid_run = run_verification(audit_history_client)

    # Simulate audit chain state tampering.
    with session_factory.begin() as session:
        chain_state = session.get(
            ToolApprovalAuditChainStateModel,
            1,
        )

        assert chain_state is not None

        chain_state.last_hash = "f" * 64

    invalid_run = run_verification(audit_history_client)

    assert valid_run["valid"] is True
    assert invalid_run["valid"] is False

    valid_response = audit_history_client.get(
        AUDIT_HISTORY_URL,
        params={"status": "valid"},
        headers=admin_headers(),
    )

    invalid_response = audit_history_client.get(
        AUDIT_HISTORY_URL,
        params={"status": "invalid"},
        headers=admin_headers(),
    )

    assert valid_response.status_code == 200
    assert invalid_response.status_code == 200

    valid_data = valid_response.json()
    invalid_data = invalid_response.json()

    assert valid_data["total"] == 1
    assert valid_data["items"][0]["status"] == "valid"

    assert invalid_data["total"] == 1
    assert invalid_data["items"][0]["status"] == "invalid"


def test_admin_can_filter_history_by_triggered_by(
    audit_history_client: TestClient,
) -> None:
    """Verification history can be filtered by administrator identity."""

    run_verification(audit_history_client)

    response = audit_history_client.get(
        AUDIT_HISTORY_URL,
        params={"triggered_by": TEST_ADMIN_ID},
        headers=admin_headers(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 1
    assert data["items"][0]["triggered_by"] == TEST_ADMIN_ID

    empty_response = audit_history_client.get(
        AUDIT_HISTORY_URL,
        params={"triggered_by": "unknown-admin"},
        headers=admin_headers(),
    )

    assert empty_response.status_code == 200
    assert empty_response.json()["total"] == 0


def test_admin_can_filter_history_by_multiple_conditions(
    audit_history_client: TestClient,
) -> None:
    """Multiple history filters can be combined."""

    run_verification(audit_history_client)

    response = audit_history_client.get(
        AUDIT_HISTORY_URL,
        params={
            "status": "valid",
            "triggered_by": TEST_ADMIN_ID,
        },
        headers=admin_headers(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 1
    assert data["items"][0]["status"] == "valid"
    assert data["items"][0]["triggered_by"] == TEST_ADMIN_ID


def test_admin_can_paginate_verification_history(
    audit_history_client: TestClient,
) -> None:
    """Verification history supports offset and limit pagination."""

    for _ in range(3):
        run_verification(audit_history_client)

    first_page = audit_history_client.get(
        AUDIT_HISTORY_URL,
        params={
            "offset": 0,
            "limit": 2,
        },
        headers=admin_headers(),
    )

    second_page = audit_history_client.get(
        AUDIT_HISTORY_URL,
        params={
            "offset": 2,
            "limit": 2,
        },
        headers=admin_headers(),
    )

    assert first_page.status_code == 200
    assert second_page.status_code == 200

    first_data = first_page.json()
    second_data = second_page.json()

    assert first_data["total"] == 3
    assert len(first_data["items"]) == 2
    assert first_data["offset"] == 0
    assert first_data["limit"] == 2

    assert second_data["total"] == 3
    assert len(second_data["items"]) == 1
    assert second_data["offset"] == 2

    first_ids = {item["id"] for item in first_data["items"]}

    second_ids = {item["id"] for item in second_data["items"]}

    assert first_ids.isdisjoint(second_ids)


def test_admin_can_get_verification_history_detail(
    audit_history_client: TestClient,
) -> None:
    """An administrator can retrieve one verification history record."""

    run = run_verification(audit_history_client)

    response = audit_history_client.get(
        f"{AUDIT_HISTORY_URL}/{run['history_id']}",
        headers=admin_headers(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == run["history_id"]
    assert data["status"] == "valid"
    assert data["triggered_by"] == TEST_ADMIN_ID
    assert data["last_hash"] == run["last_hash"]
    assert data["created_at"]


def test_admin_get_unknown_verification_returns_404(
    audit_history_client: TestClient,
) -> None:
    """Unknown verification history identifiers return HTTP 404."""

    response = audit_history_client.get(
        f"{AUDIT_HISTORY_URL}/nonexistent-verification",
        headers=admin_headers(),
    )

    assert response.status_code == 404


def test_unauthenticated_user_cannot_list_verification_history(
    audit_history_client: TestClient,
) -> None:
    """Unauthenticated users cannot retrieve verification history."""

    with TestClient(audit_history_client.app) as anonymous_client:
        response = anonymous_client.get(AUDIT_HISTORY_URL)

    assert response.status_code == 401


def test_agent_cannot_list_verification_history(
    audit_history_client: TestClient,
) -> None:
    """An Agent API key cannot access administrator history."""

    response = audit_history_client.get(
        AUDIT_HISTORY_URL,
    )

    assert response.status_code == 401


def test_unauthenticated_user_cannot_run_verification(
    audit_history_client: TestClient,
) -> None:
    """Unauthenticated users cannot execute audit verification."""

    with TestClient(audit_history_client.app) as anonymous_client:
        response = anonymous_client.post(AUDIT_VERIFY_URL)

    assert response.status_code == 401


def test_agent_cannot_run_verification(
    audit_history_client: TestClient,
) -> None:
    """An Agent API key cannot execute administrator verification."""

    response = audit_history_client.post(
        AUDIT_VERIFY_URL,
    )

    assert response.status_code == 401


def test_history_api_rejects_invalid_pagination(
    audit_history_client: TestClient,
) -> None:
    """Invalid pagination parameters return HTTP 422."""

    invalid_requests = [
        {"offset": -1},
        {"limit": 0},
        {"limit": 101},
    ]

    for params in invalid_requests:
        response = audit_history_client.get(
            AUDIT_HISTORY_URL,
            params=params,
            headers=admin_headers(),
        )

        assert response.status_code == 422


def test_history_api_rejects_invalid_status(
    audit_history_client: TestClient,
) -> None:
    """Unsupported verification status filters return HTTP 422."""

    response = audit_history_client.get(
        AUDIT_HISTORY_URL,
        params={"status": "pending"},
        headers=admin_headers(),
    )

    assert response.status_code == 422
