from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import get_settings
from backend.app.main import create_app

TEST_AGENT_API_KEY = "test-agent-api-key"
TEST_ADMIN_API_KEY = "test-admin-api-key"
TEST_ADMIN_ID = "test-admin"

API_PREFIX = get_settings().api_v1_prefix.rstrip("/")
APPROVAL_URL = f"{API_PREFIX}/approvals"
AUDIT_LOG_URL = f"{APPROVAL_URL}/audit-logs"


@pytest.fixture
def audit_api_client(
    session_factory: sessionmaker[Session],
) -> Generator[TestClient, None, None]:
    """Create an isolated application for audit API tests."""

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


def create_test_approval(
    client: TestClient,
) -> dict:
    """Create an approval request through the API."""

    response = client.post(
        APPROVAL_URL,
        json={
            "tool_name": "order_query",
            "arguments": {
                "order_id": "ORDER-001",
            },
        },
    )

    assert response.status_code == 201

    return response.json()


def approve_test_request(
    client: TestClient,
    request_id: str,
) -> None:
    """Approve a request to generate an audit event."""

    response = client.post(
        f"{APPROVAL_URL}/{request_id}/approve",
        headers=admin_headers(),
    )

    assert response.status_code == 200


def create_test_audit_events(
    client: TestClient,
    count: int = 2,
) -> list[dict]:
    """Create multiple approval requests and audit events."""

    requests = []

    for _ in range(count):
        approval = create_test_approval(client)
        approve_test_request(client, approval["id"])
        requests.append(approval)

    return requests


def get_audit_logs(
    client: TestClient,
    **params: str | int,
):
    """Query audit logs as an administrator."""

    return client.get(
        AUDIT_LOG_URL,
        headers=admin_headers(),
        params=params,
    )


def test_admin_can_list_approval_audit_logs(
    audit_api_client: TestClient,
) -> None:
    """An administrator can retrieve approval audit logs."""

    create_test_audit_events(audit_api_client)

    response = get_audit_logs(audit_api_client)

    assert response.status_code == 200

    data = response.json()

    assert "items" in data
    assert "total" in data
    assert "offset" in data
    assert "limit" in data

    assert len(data["items"]) > 0
    assert data["total"] > 0

    log = data["items"][0]

    assert log["id"]
    assert log["request_id"]
    assert log["event_type"]
    assert log["actor_id"]
    assert log["tool_name"]
    assert log["outcome"]
    assert isinstance(log["details"], dict)
    assert log["created_at"]


def test_unauthenticated_user_cannot_list_audit_logs(
    audit_api_client: TestClient,
) -> None:
    """Unauthenticated users cannot access audit logs."""

    with TestClient(audit_api_client.app) as anonymous_client:
        response = anonymous_client.get(AUDIT_LOG_URL)

    assert response.status_code == 401


def test_agent_cannot_list_audit_logs(
    audit_api_client: TestClient,
) -> None:
    """An Agent API key cannot access administrator audit logs."""

    response = audit_api_client.get(AUDIT_LOG_URL)

    assert response.status_code == 401


def test_admin_can_filter_audit_logs_by_request_id(
    audit_api_client: TestClient,
) -> None:
    """Audit logs can be filtered by approval request ID."""

    requests = create_test_audit_events(audit_api_client)

    target_id = requests[0]["id"]

    response = get_audit_logs(
        audit_api_client,
        request_id=target_id,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] > 0

    for log in data["items"]:
        assert log["request_id"] == target_id


def test_admin_can_filter_audit_logs_by_event_type(
    audit_api_client: TestClient,
) -> None:
    """Audit logs can be filtered by event type."""

    create_test_audit_events(audit_api_client)

    initial_response = get_audit_logs(audit_api_client)

    assert initial_response.status_code == 200

    initial_logs = initial_response.json()["items"]

    assert initial_logs

    target_event_type = initial_logs[0]["event_type"]

    response = get_audit_logs(
        audit_api_client,
        event_type=target_event_type,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] > 0

    for log in data["items"]:
        assert log["event_type"] == target_event_type


def test_admin_can_filter_audit_logs_by_actor_id(
    audit_api_client: TestClient,
) -> None:
    """Audit logs can be filtered by administrator identity."""

    create_test_audit_events(audit_api_client)

    response = get_audit_logs(
        audit_api_client,
        actor_id=TEST_ADMIN_ID,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] > 0

    for log in data["items"]:
        assert log["actor_id"] == TEST_ADMIN_ID


def test_admin_can_paginate_audit_logs(
    audit_api_client: TestClient,
) -> None:
    """Audit log pagination returns consistent metadata."""

    create_test_audit_events(audit_api_client, count=3)

    first_response = get_audit_logs(
        audit_api_client,
        offset=0,
        limit=1,
    )

    assert first_response.status_code == 200

    first_data = first_response.json()

    assert len(first_data["items"]) == 1
    assert first_data["offset"] == 0
    assert first_data["limit"] == 1
    assert first_data["total"] >= 2

    second_response = get_audit_logs(
        audit_api_client,
        offset=1,
        limit=1,
    )

    assert second_response.status_code == 200

    second_data = second_response.json()

    assert len(second_data["items"]) == 1
    assert second_data["offset"] == 1
    assert second_data["limit"] == 1

    assert first_data["items"][0]["id"] != second_data["items"][0]["id"]


def test_admin_get_empty_audit_logs(
    audit_api_client: TestClient,
) -> None:
    """An unmatched filter returns an empty result."""

    response = get_audit_logs(
        audit_api_client,
        actor_id="nonexistent-actor",
    )

    assert response.status_code == 200

    data = response.json()

    assert data["items"] == []
    assert data["total"] == 0


def test_audit_log_pagination_rejects_invalid_parameters(
    audit_api_client: TestClient,
) -> None:
    """Invalid pagination parameters are rejected."""

    invalid_limit_response = get_audit_logs(
        audit_api_client,
        limit=101,
    )

    assert invalid_limit_response.status_code == 422

    invalid_offset_response = get_audit_logs(
        audit_api_client,
        offset=-1,
    )

    assert invalid_offset_response.status_code == 422
