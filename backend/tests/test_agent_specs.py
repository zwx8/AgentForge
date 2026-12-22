from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.tests.conftest import TEST_API_KEY

VALID_SPEC = {
    "schema_version": "1.0",
    "name": "enterprise_knowledge_agent",
    "goal": "Answer employee questions using approved enterprise documents.",
    "model": {
        "provider": "openai_compatible",
        "model": "configured-model",
        "temperature": 0.2,
        "max_output_tokens": 2048,
    },
    "tools": [
        {
            "name": "search_knowledge",
            "description": "Search approved enterprise knowledge sources.",
            "input_schema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        }
    ],
    "retrieval": {"enabled": True, "top_k": 5, "rerank": True},
    "memory": {"conversation_memory": True, "long_term_memory": False},
    "runtime": {
        "max_steps": 8,
        "max_tool_calls": 8,
        "timeout_seconds": 120,
        "require_approval_for_side_effects": True,
    },
}


def create_spec(client: TestClient) -> dict:
    response = client.post("/api/v1/agent-specs", json=VALID_SPEC)
    assert response.status_code == 201
    return response.json()


def test_create_and_get_agent_spec(client: TestClient) -> None:
    created = create_spec(client)
    assert created["spec"]["name"] == "enterprise_knowledge_agent"
    assert created["current_version"] == 1

    response = client.get(f"/api/v1/agent-specs/{created['id']}")

    assert response.status_code == 200
    assert response.json()["id"] == created["id"]


def test_list_agent_specs(client: TestClient) -> None:
    create_spec(client)
    response = client.get("/api/v1/agent-specs")

    assert response.status_code == 200
    assert len(response.json()) == 1


def test_invalid_temperature_is_rejected(client: TestClient) -> None:
    invalid_spec = {
        **VALID_SPEC,
        "model": {**VALID_SPEC["model"], "temperature": 3.0},
    }
    response = client.post("/api/v1/agent-specs", json=invalid_spec)
    assert response.status_code == 422


def test_duplicate_tool_names_are_rejected(client: TestClient) -> None:
    duplicate_tool = {
        "name": "search_knowledge",
        "description": "A second tool with a duplicate name.",
    }
    invalid_spec = {
        **VALID_SPEC,
        "tools": [VALID_SPEC["tools"][0], duplicate_tool],
    }
    response = client.post("/api/v1/agent-specs", json=invalid_spec)
    assert response.status_code == 422


def test_unknown_fields_are_rejected(client: TestClient) -> None:
    invalid_spec = {**VALID_SPEC, "unexpected_field": "should fail"}
    response = client.post("/api/v1/agent-specs", json=invalid_spec)
    assert response.status_code == 422


def test_missing_agent_spec_returns_404(client: TestClient) -> None:
    response = client.get("/api/v1/agent-specs/00000000-0000-0000-0000-000000000001")
    assert response.status_code == 404


def test_update_creates_new_version_and_history(client: TestClient) -> None:
    created = create_spec(client)
    updated_spec = {
        **VALID_SPEC,
        "retrieval": {"enabled": True, "top_k": 10, "rerank": True},
    }

    response = client.put(
        f"/api/v1/agent-specs/{created['id']}",
        json={
            "expected_version": 1,
            "change_summary": "Increase retrieval top-k",
            "spec": updated_spec,
        },
    )

    assert response.status_code == 200
    assert response.json()["current_version"] == 2
    assert response.json()["spec"]["retrieval"]["top_k"] == 10

    history = client.get(f"/api/v1/agent-specs/{created['id']}/versions")
    assert history.status_code == 200
    assert [item["version"] for item in history.json()] == [1, 2]
    assert history.json()[1]["change_summary"] == "Increase retrieval top-k"


def test_stale_update_returns_409(client: TestClient) -> None:
    created = create_spec(client)
    update_body = {
        "expected_version": 1,
        "change_summary": "First update",
        "spec": {**VALID_SPEC, "goal": "Answer questions using approved enterprise documents."},
    }
    first = client.put(f"/api/v1/agent-specs/{created['id']}", json=update_body)
    assert first.status_code == 200

    stale = client.put(f"/api/v1/agent-specs/{created['id']}", json=update_body)
    assert stale.status_code == 409


def test_get_specific_version(client: TestClient) -> None:
    created = create_spec(client)
    response = client.get(f"/api/v1/agent-specs/{created['id']}/versions/1")

    assert response.status_code == 200
    assert response.json()["version"] == 1
    assert response.json()["spec"]["name"] == VALID_SPEC["name"]


def test_rollback_creates_new_version_without_deleting_history(client: TestClient) -> None:
    created = create_spec(client)
    changed_spec = {
        **VALID_SPEC,
        "retrieval": {"enabled": True, "top_k": 15, "rerank": True},
    }
    updated = client.put(
        f"/api/v1/agent-specs/{created['id']}",
        json={
            "expected_version": 1,
            "change_summary": "Try a larger top-k",
            "spec": changed_spec,
        },
    )
    assert updated.status_code == 200

    rollback = client.post(
        f"/api/v1/agent-specs/{created['id']}/rollback",
        json={"expected_version": 2, "target_version": 1},
    )

    assert rollback.status_code == 200
    assert rollback.json()["current_version"] == 3
    assert rollback.json()["spec"]["retrieval"]["top_k"] == 5

    history = client.get(f"/api/v1/agent-specs/{created['id']}/versions")
    assert [item["version"] for item in history.json()] == [1, 2, 3]
    assert history.json()[2]["change_summary"] == "Rollback to version 1"


def test_duplicate_agent_name_returns_409(client: TestClient) -> None:
    create_spec(client)
    response = client.post("/api/v1/agent-specs", json=VALID_SPEC)
    assert response.status_code == 409


def test_agent_spec_survives_application_restart(session_factory) -> None:
    first_app = create_app(session_factory=session_factory, api_key=TEST_API_KEY)
    first_client = TestClient(first_app, headers={"X-AgentForge-API-Key": TEST_API_KEY})
    created = create_spec(first_client)
    first_client.close()

    second_app = create_app(session_factory=session_factory, api_key=TEST_API_KEY)
    second_client = TestClient(second_app, headers={"X-AgentForge-API-Key": TEST_API_KEY})
    response = second_client.get(f"/api/v1/agent-specs/{created['id']}")
    second_client.close()

    assert response.status_code == 200
    assert response.json()["id"] == created["id"]


def test_agent_spec_api_rejects_missing_api_key(session_factory) -> None:
    app = create_app(session_factory=session_factory, api_key=TEST_API_KEY)
    with TestClient(app) as unauthenticated_client:
        response = unauthenticated_client.get("/api/v1/agent-specs")
    assert response.status_code == 401


def test_agent_spec_api_rejects_invalid_api_key(session_factory) -> None:
    app = create_app(session_factory=session_factory, api_key=TEST_API_KEY)
    with TestClient(app, headers={"X-AgentForge-API-Key": "wrong-key"}) as bad_client:
        response = bad_client.get("/api/v1/agent-specs")
    assert response.status_code == 401


def test_health_endpoint_remains_public(session_factory) -> None:
    app = create_app(session_factory=session_factory, api_key=TEST_API_KEY)
    with TestClient(app) as unauthenticated_client:
        response = unauthenticated_client.get("/health")
    assert response.status_code == 200


def test_rollback_name_conflict_returns_409(client: TestClient) -> None:
    original = create_spec(client)
    renamed_spec = {**VALID_SPEC, "name": "renamed_knowledge_agent"}
    updated = client.put(
        f"/api/v1/agent-specs/{original['id']}",
        json={
            "expected_version": 1,
            "change_summary": "Rename AgentSpec",
            "spec": renamed_spec,
        },
    )
    assert updated.status_code == 200

    conflicting_spec = {**VALID_SPEC, "goal": "A separate agent with the original name."}
    created_conflict = client.post("/api/v1/agent-specs", json=conflicting_spec)
    assert created_conflict.status_code == 201

    rollback = client.post(
        f"/api/v1/agent-specs/{original['id']}/rollback",
        json={"expected_version": 2, "target_version": 1},
    )
    assert rollback.status_code == 409
