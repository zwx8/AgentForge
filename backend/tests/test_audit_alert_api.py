from collections.abc import Generator
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import get_settings
from backend.app.main import create_app
from backend.app.tools.audit_alert_repository import AuditAlertRepository

TEST_AGENT_API_KEY = "test-agent-api-key"
TEST_ADMIN_API_KEY = "test-admin-api-key"
TEST_ADMIN_ID = "test-admin"

API_PREFIX = get_settings().api_v1_prefix.rstrip("/")
APPROVAL_URL = f"{API_PREFIX}/approvals"
AUDIT_ALERT_URL = f"{APPROVAL_URL}/audit/alerts"


@pytest.fixture
def audit_alert_client(
    session_factory: sessionmaker[Session],
) -> Generator[TestClient, None, None]:
    """Create an isolated application for audit alert API tests."""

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


def create_test_alert(
    session_factory: sessionmaker[Session],
    *,
    fingerprint: str = "a" * 64,
    severity: str = "warning",
    error_code: str = "AUDIT_TEST_ERROR",
    message: str = "Audit verification failed.",
):
    """Create a persisted audit alert for API tests."""

    repository = AuditAlertRepository(session_factory)
    now = datetime.now(UTC)

    return repository.create(
        fingerprint=fingerprint,
        severity=severity,
        error_code=error_code,
        message=message,
        first_seen_at=now,
        last_seen_at=now,
    )


def test_admin_can_list_audit_alerts(
    audit_alert_client: TestClient,
    session_factory: sessionmaker[Session],
) -> None:
    """An administrator can list audit alerts."""

    create_test_alert(session_factory)

    response = audit_alert_client.get(
        AUDIT_ALERT_URL,
        headers=admin_headers(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 1
    assert len(data["items"]) == 1
    assert data["items"][0]["error_code"] == "AUDIT_TEST_ERROR"
    assert data["items"][0]["status"] == "open"
    assert data["items"][0]["severity"] == "warning"


def test_admin_can_filter_alerts_by_status(
    audit_alert_client: TestClient,
    session_factory: sessionmaker[Session],
) -> None:
    """An administrator can filter alerts by status."""

    repository = AuditAlertRepository(session_factory)

    alert = create_test_alert(session_factory)

    repository.acknowledge(
        alert.id,
        acknowledged_by=TEST_ADMIN_ID,
    )

    response = audit_alert_client.get(
        AUDIT_ALERT_URL,
        params={"status": "acknowledged"},
        headers=admin_headers(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 1
    assert data["items"][0]["status"] == "acknowledged"


def test_admin_can_filter_alerts_by_severity(
    audit_alert_client: TestClient,
    session_factory: sessionmaker[Session],
) -> None:
    """An administrator can filter alerts by severity."""

    create_test_alert(
        session_factory,
        fingerprint="a" * 64,
        severity="warning",
    )

    create_test_alert(
        session_factory,
        fingerprint="b" * 64,
        severity="critical",
    )

    response = audit_alert_client.get(
        AUDIT_ALERT_URL,
        params={"severity": "critical"},
        headers=admin_headers(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 1
    assert data["items"][0]["severity"] == "critical"


def test_admin_can_filter_alerts_by_multiple_conditions(
    audit_alert_client: TestClient,
    session_factory: sessionmaker[Session],
) -> None:
    """An administrator can combine status and severity filters."""

    repository = AuditAlertRepository(session_factory)

    warning_alert = create_test_alert(
        session_factory,
        fingerprint="a" * 64,
        severity="warning",
    )

    create_test_alert(
        session_factory,
        fingerprint="b" * 64,
        severity="critical",
    )

    repository.acknowledge(
        warning_alert.id,
        acknowledged_by=TEST_ADMIN_ID,
    )

    response = audit_alert_client.get(
        AUDIT_ALERT_URL,
        params={
            "status": "acknowledged",
            "severity": "warning",
        },
        headers=admin_headers(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 1
    assert data["items"][0]["status"] == "acknowledged"
    assert data["items"][0]["severity"] == "warning"


def test_admin_can_paginate_audit_alerts(
    audit_alert_client: TestClient,
    session_factory: sessionmaker[Session],
) -> None:
    """An administrator can paginate audit alerts."""

    for index in range(3):
        create_test_alert(
            session_factory,
            fingerprint=str(index + 1) * 64,
        )

    response = audit_alert_client.get(
        AUDIT_ALERT_URL,
        params={
            "offset": 1,
            "limit": 1,
        },
        headers=admin_headers(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 3
    assert len(data["items"]) == 1
    assert data["offset"] == 1
    assert data["limit"] == 1


def test_admin_can_get_audit_alert_details(
    audit_alert_client: TestClient,
    session_factory: sessionmaker[Session],
) -> None:
    """An administrator can retrieve alert details."""

    alert = create_test_alert(session_factory)

    response = audit_alert_client.get(
        f"{AUDIT_ALERT_URL}/{alert.id}",
        headers=admin_headers(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == alert.id
    assert data["fingerprint"] == alert.fingerprint
    assert data["error_code"] == alert.error_code
    assert data["occurrence_count"] == 1
    assert data["status"] == "open"


def test_admin_get_unknown_alert_returns_404(
    audit_alert_client: TestClient,
) -> None:
    """Retrieving an unknown alert returns 404."""

    response = audit_alert_client.get(
        f"{AUDIT_ALERT_URL}/unknown-alert",
        headers=admin_headers(),
    )

    assert response.status_code == 404


def test_admin_can_acknowledge_audit_alert(
    audit_alert_client: TestClient,
    session_factory: sessionmaker[Session],
) -> None:
    """An administrator can acknowledge an open alert."""

    alert = create_test_alert(session_factory)

    response = audit_alert_client.post(
        f"{AUDIT_ALERT_URL}/{alert.id}/acknowledge",
        headers=admin_headers(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == alert.id
    assert data["status"] == "acknowledged"
    assert data["acknowledged_by"] == TEST_ADMIN_ID
    assert data["acknowledged_at"] is not None


def test_admin_cannot_acknowledge_alert_twice(
    audit_alert_client: TestClient,
    session_factory: sessionmaker[Session],
) -> None:
    """Acknowledging an already acknowledged alert returns 409."""

    alert = create_test_alert(session_factory)

    first_response = audit_alert_client.post(
        f"{AUDIT_ALERT_URL}/{alert.id}/acknowledge",
        headers=admin_headers(),
    )

    assert first_response.status_code == 200

    second_response = audit_alert_client.post(
        f"{AUDIT_ALERT_URL}/{alert.id}/acknowledge",
        headers=admin_headers(),
    )

    assert second_response.status_code == 409


def test_admin_can_resolve_open_audit_alert(
    audit_alert_client: TestClient,
    session_factory: sessionmaker[Session],
) -> None:
    """An administrator can resolve an open alert."""

    alert = create_test_alert(session_factory)

    response = audit_alert_client.post(
        f"{AUDIT_ALERT_URL}/{alert.id}/resolve",
        headers=admin_headers(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == alert.id
    assert data["status"] == "resolved"
    assert data["resolved_by"] == TEST_ADMIN_ID
    assert data["resolved_at"] is not None


def test_admin_can_resolve_acknowledged_audit_alert(
    audit_alert_client: TestClient,
    session_factory: sessionmaker[Session],
) -> None:
    """An administrator can resolve an acknowledged alert."""

    alert = create_test_alert(session_factory)

    acknowledge_response = audit_alert_client.post(
        f"{AUDIT_ALERT_URL}/{alert.id}/acknowledge",
        headers=admin_headers(),
    )

    assert acknowledge_response.status_code == 200

    resolve_response = audit_alert_client.post(
        f"{AUDIT_ALERT_URL}/{alert.id}/resolve",
        headers=admin_headers(),
    )

    assert resolve_response.status_code == 200
    assert resolve_response.json()["status"] == "resolved"


def test_admin_cannot_resolve_alert_twice(
    audit_alert_client: TestClient,
    session_factory: sessionmaker[Session],
) -> None:
    """Resolving an already resolved alert returns 409."""

    alert = create_test_alert(session_factory)

    first_response = audit_alert_client.post(
        f"{AUDIT_ALERT_URL}/{alert.id}/resolve",
        headers=admin_headers(),
    )

    assert first_response.status_code == 200

    second_response = audit_alert_client.post(
        f"{AUDIT_ALERT_URL}/{alert.id}/resolve",
        headers=admin_headers(),
    )

    assert second_response.status_code == 409


@pytest.mark.parametrize("action", ["acknowledge", "resolve"])
def test_admin_action_on_unknown_alert_returns_404(
    audit_alert_client: TestClient,
    action: str,
) -> None:
    """Actions on an unknown alert return 404."""

    response = audit_alert_client.post(
        f"{AUDIT_ALERT_URL}/unknown-alert/{action}",
        headers=admin_headers(),
    )

    assert response.status_code == 404


def test_unauthenticated_user_cannot_list_audit_alerts(
    audit_alert_client: TestClient,
) -> None:
    """Unauthenticated users cannot list audit alerts."""

    with TestClient(audit_alert_client.app) as anonymous_client:
        response = anonymous_client.get(AUDIT_ALERT_URL)

    assert response.status_code == 401


def test_agent_cannot_list_audit_alerts(
    audit_alert_client: TestClient,
) -> None:
    """An Agent API key cannot access administrator alert APIs."""

    response = audit_alert_client.get(AUDIT_ALERT_URL)

    assert response.status_code == 401


def test_agent_cannot_acknowledge_audit_alert(
    audit_alert_client: TestClient,
    session_factory: sessionmaker[Session],
) -> None:
    """An Agent cannot acknowledge an audit alert."""

    alert = create_test_alert(session_factory)

    response = audit_alert_client.post(
        f"{AUDIT_ALERT_URL}/{alert.id}/acknowledge",
    )

    assert response.status_code == 401


def test_agent_cannot_resolve_audit_alert(
    audit_alert_client: TestClient,
    session_factory: sessionmaker[Session],
) -> None:
    """An Agent cannot resolve an audit alert."""

    alert = create_test_alert(session_factory)

    response = audit_alert_client.post(
        f"{AUDIT_ALERT_URL}/{alert.id}/resolve",
    )

    assert response.status_code == 401


@pytest.mark.parametrize(
    "params",
    [
        {"offset": -1},
        {"limit": 0},
        {"limit": 101},
    ],
)
def test_alert_api_rejects_invalid_pagination(
    audit_alert_client: TestClient,
    params: dict[str, int],
) -> None:
    """Invalid pagination parameters return 422."""

    response = audit_alert_client.get(
        AUDIT_ALERT_URL,
        params=params,
        headers=admin_headers(),
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "params",
    [
        {"status": "invalid"},
        {"severity": "unknown"},
    ],
)
def test_alert_api_rejects_invalid_filters(
    audit_alert_client: TestClient,
    params: dict[str, str],
) -> None:
    """Invalid alert filters return 422."""

    response = audit_alert_client.get(
        AUDIT_ALERT_URL,
        params=params,
        headers=admin_headers(),
    )

    assert response.status_code == 422
