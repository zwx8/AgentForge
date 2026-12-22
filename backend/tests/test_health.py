from fastapi.testclient import TestClient

from backend.app.main import create_app


def test_health_endpoint_returns_ok(session_factory) -> None:
    client = TestClient(create_app(session_factory=session_factory))

    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "AgentForge API"
