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


@pytest.fixture
def approval_api_client(
    session_factory: sessionmaker[Session],
) -> Generator[TestClient, None, None]:
    """Create an isolated application with test authentication."""

    app = create_app(
        session_factory=session_factory,
        api_key=TEST_AGENT_API_KEY,
        approval_admin_api_key=TEST_ADMIN_API_KEY,
    )

    # Override the configured administrator identity for this test.
    app.state.approval_admin_id = TEST_ADMIN_ID

    with TestClient(
        app,
        headers={
            "X-AgentForge-API-Key": TEST_AGENT_API_KEY,
        },
    ) as test_client:
        yield test_client


def create_test_approval(
    client: TestClient,
) -> dict:
    """Create an approval request through the public API."""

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


def admin_headers() -> dict[str, str]:
    """Return test administrator authentication headers."""

    return {
        "X-AgentForge-Admin-Key": TEST_ADMIN_API_KEY,
    }


def test_agent_can_create_approval_request(
    approval_api_client: TestClient,
) -> None:
    """An authenticated Agent can create an approval request."""

    data = create_test_approval(approval_api_client)

    assert data["tool_name"] == "order_query"
    assert data["requester_id"] == "agent-service"
    assert data["status"] == "pending"
    assert data["id"]
    assert data["created_at"]
    assert data["expires_at"]


def test_unauthenticated_agent_cannot_create_approval(
    approval_api_client: TestClient,
) -> None:
    """Requests without an Agent API key must be rejected."""

    with TestClient(approval_api_client.app) as anonymous_client:
        response = anonymous_client.post(
            APPROVAL_URL,
            json={
                "tool_name": "order_query",
                "arguments": {
                    "order_id": "ORDER-001",
                },
            },
        )

    assert response.status_code == 401


def test_admin_can_get_approval_request(
    approval_api_client: TestClient,
) -> None:
    """An authenticated administrator can inspect a request."""

    data = create_test_approval(approval_api_client)

    response = approval_api_client.get(
        f"{APPROVAL_URL}/{data['id']}",
        headers=admin_headers(),
    )

    assert response.status_code == 200
    assert response.json()["id"] == data["id"]
    assert response.json()["status"] == "pending"


def test_admin_can_approve_request_and_receive_token(
    approval_api_client: TestClient,
) -> None:
    """An administrator can approve a request and receive a token."""

    data = create_test_approval(approval_api_client)

    response = approval_api_client.post(
        f"{APPROVAL_URL}/{data['id']}/approve",
        headers=admin_headers(),
    )

    assert response.status_code == 200

    result = response.json()

    assert result["request_id"] == data["id"]
    assert result["status"] == "approved"
    assert isinstance(result["approval_token"], str)
    assert result["approval_token"]


def test_admin_can_reject_request(
    approval_api_client: TestClient,
) -> None:
    """An administrator can reject a pending request."""

    data = create_test_approval(approval_api_client)

    response = approval_api_client.post(
        f"{APPROVAL_URL}/{data['id']}/reject",
        headers=admin_headers(),
    )

    assert response.status_code == 204

    detail_response = approval_api_client.get(
        f"{APPROVAL_URL}/{data['id']}",
        headers=admin_headers(),
    )

    assert detail_response.status_code == 200
    assert detail_response.json()["status"] == "rejected"


def test_agent_cannot_approve_request(
    approval_api_client: TestClient,
) -> None:
    """An Agent API key cannot authorize administrator operations."""

    data = create_test_approval(approval_api_client)

    response = approval_api_client.post(
        f"{APPROVAL_URL}/{data['id']}/approve",
    )

    assert response.status_code == 401


def test_admin_get_unknown_request_returns_404(
    approval_api_client: TestClient,
) -> None:
    """Unknown approval requests return HTTP 404."""

    response = approval_api_client.get(
        f"{APPROVAL_URL}/nonexistent-request",
        headers=admin_headers(),
    )

    assert response.status_code == 404


def test_approved_request_cannot_be_approved_twice(
    approval_api_client: TestClient,
) -> None:
    """An approved request cannot be approved a second time."""

    data = create_test_approval(approval_api_client)

    first_response = approval_api_client.post(
        f"{APPROVAL_URL}/{data['id']}/approve",
        headers=admin_headers(),
    )

    assert first_response.status_code == 200

    second_response = approval_api_client.post(
        f"{APPROVAL_URL}/{data['id']}/approve",
        headers=admin_headers(),
    )

    assert second_response.status_code == 409
