from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import get_settings
from backend.app.main import create_app
from backend.app.models.tool_approval_audit import (
    ToolApprovalAuditChainStateModel,
)

TEST_AGENT_API_KEY = "test-agent-api-key"
TEST_ADMIN_API_KEY = "test-admin-api-key"
TEST_ADMIN_ID = "test-admin"

API_PREFIX = get_settings().api_v1_prefix.rstrip("/")
APPROVAL_URL = f"{API_PREFIX}/approvals"
AUDIT_VERIFY_URL = f"{APPROVAL_URL}/audit/verify"


@pytest.fixture
def audit_verify_client(
    session_factory: sessionmaker[Session],
) -> Generator[TestClient, None, None]:
    """Create an isolated application for audit verification tests."""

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
    """Create an approval request."""

    response = client.post(
        APPROVAL_URL,
        json={
            "tool_name": "order_query",
            "arguments": {
                "order_id": "ORDER-VERIFY-001",
            },
        },
    )

    assert response.status_code == 201

    return response.json()


def create_test_audit_events(
    client: TestClient,
) -> None:
    """Create audit records for verification."""

    approval = create_test_approval(client)

    response = client.post(
        f"{APPROVAL_URL}/{approval['id']}/approve",
        headers=admin_headers(),
    )

    assert response.status_code == 200


def test_admin_can_verify_valid_audit_chain(
    audit_verify_client: TestClient,
) -> None:
    """An administrator can verify a valid audit hash chain."""

    create_test_audit_events(audit_verify_client)

    response = audit_verify_client.get(
        AUDIT_VERIFY_URL,
        headers=admin_headers(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["valid"] is True
    assert data["checked_records"] >= 2
    assert data["last_sequence"] == data["checked_records"]
    assert len(data["last_hash"]) == 64
    assert data["error_code"] is None
    assert data["error_message"] is None


def test_unauthenticated_user_cannot_verify_audit_chain(
    audit_verify_client: TestClient,
) -> None:
    """Unauthenticated users cannot verify the audit chain."""

    with TestClient(audit_verify_client.app) as anonymous_client:
        response = anonymous_client.get(
            AUDIT_VERIFY_URL,
        )

    assert response.status_code == 401


def test_agent_cannot_verify_audit_chain(
    audit_verify_client: TestClient,
) -> None:
    """An Agent API key cannot access administrator verification."""

    response = audit_verify_client.get(
        AUDIT_VERIFY_URL,
    )

    assert response.status_code == 401


def test_admin_verification_detects_chain_state_tampering(
    audit_verify_client: TestClient,
    session_factory: sessionmaker[Session],
) -> None:
    """The verifier detects a modified stored chain hash."""

    create_test_audit_events(audit_verify_client)

    with session_factory.begin() as session:
        chain_state = session.get(
            ToolApprovalAuditChainStateModel,
            1,
        )

        assert chain_state is not None

        chain_state.last_hash = "f" * 64

    response = audit_verify_client.get(
        AUDIT_VERIFY_URL,
        headers=admin_headers(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["valid"] is False
    assert data["error_code"] == "chain_hash_state_mismatch"
    assert data["error_message"]
