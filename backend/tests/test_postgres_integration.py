import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from backend.app.main import create_app
from backend.app.models.agent_spec import AgentSpecModel, AgentSpecVersionModel
from backend.app.repositories.agent_spec_repository import (
    SQLAlchemyAgentSpecRepository,
    VersionConflictError,
)
from backend.app.schemas.agent_spec import AgentSpecDefinition
from backend.tests.conftest import TEST_API_KEY

pytestmark = pytest.mark.postgres


def load_spec() -> dict:
    data = json.loads(
        (Path(__file__).parents[2] / "examples" / "knowledge_agent.json").read_text(
            encoding="utf-8"
        )
    )

    data["name"] = f"pg_hardening_{uuid4().hex[:16]}"
    return data


# ---------------------------------------------------------
# Test 1: PostgreSQL JSONB round trip and authenticated API
# ---------------------------------------------------------


def test_postgres_jsonb_round_trip_and_api_auth(
    postgres_session_factory,
) -> None:
    app = create_app(
        session_factory=postgres_session_factory,
        api_key=TEST_API_KEY,
    )

    with TestClient(
        app,
        headers={"X-AgentForge-API-Key": TEST_API_KEY},
    ) as client:
        created_response = client.post(
            "/api/v1/agent-specs",
            json=load_spec(),
        )

        assert created_response.status_code == 201

        created = created_response.json()

        version_response = client.get(f"/api/v1/agent-specs/{created['id']}/versions/1")

        assert version_response.status_code == 200
        assert version_response.json()["spec"]["retrieval"]["top_k"] == 5


# ---------------------------------------------------------
# Test 2: PostgreSQL unique AgentSpec version constraint
# ---------------------------------------------------------


def test_postgres_unique_agent_version_constraint(
    postgres_session_factory,
) -> None:
    spec = AgentSpecDefinition.model_validate(load_spec())

    with postgres_session_factory() as session:
        created = SQLAlchemyAgentSpecRepository(session).create(spec)

        duplicate = AgentSpecVersionModel(
            agent_spec_id=created.id,
            version=1,
            spec=spec.model_dump(mode="json"),
            change_summary="This duplicate must be rejected",
        )

        session.add(duplicate)

        with pytest.raises(IntegrityError):
            session.commit()

        session.rollback()

    with postgres_session_factory() as session:
        count = session.scalar(
            select(func.count())
            .select_from(AgentSpecVersionModel)
            .where(AgentSpecVersionModel.agent_spec_id == created.id)
        )

        assert count == 1


# ---------------------------------------------------------
# Test 3: Repository-level concurrent update
# ---------------------------------------------------------


def test_postgres_two_concurrent_updates_only_one_wins(
    postgres_session_factory: sessionmaker,
) -> None:
    original_data = load_spec()
    original = AgentSpecDefinition.model_validate(original_data)

    with postgres_session_factory() as session:
        created = SQLAlchemyAgentSpecRepository(session).create(original)

    barrier = Barrier(2)

    candidate_specs = [
        AgentSpecDefinition.model_validate(
            {
                **original_data,
                "goal": "Answer enterprise questions with updated prompt A.",
            }
        ),
        AgentSpecDefinition.model_validate(
            {
                **original_data,
                "goal": "Answer enterprise questions with updated prompt B.",
            }
        ),
    ]

    def submit_update(
        candidate: AgentSpecDefinition,
        summary: str,
    ) -> str:
        barrier.wait(timeout=10)

        with postgres_session_factory() as session:
            repository = SQLAlchemyAgentSpecRepository(session)

            try:
                result = repository.update(
                    created.id,
                    expected_version=1,
                    spec=candidate,
                    change_summary=summary,
                )

                return "success" if result is not None else "not_found"

            except VersionConflictError:
                return "conflict"

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(
                submit_update,
                candidate_specs[0],
                "Concurrent update A",
            ),
            executor.submit(
                submit_update,
                candidate_specs[1],
                "Concurrent update B",
            ),
        ]

        outcomes = [future.result(timeout=20) for future in futures]

    assert outcomes.count("success") == 1
    assert outcomes.count("conflict") == 1

    with postgres_session_factory() as session:
        agent = session.get(AgentSpecModel, created.id)

        assert agent is not None
        assert agent.current_version == 2

        version_count = session.scalar(
            select(func.count())
            .select_from(AgentSpecVersionModel)
            .where(AgentSpecVersionModel.agent_spec_id == created.id)
        )

        assert version_count == 2


# ---------------------------------------------------------
# Test 4: HTTP-level concurrent update
# ---------------------------------------------------------


def test_postgres_http_two_concurrent_updates_only_one_wins(
    postgres_session_factory: sessionmaker,
) -> None:
    original_data = load_spec()
    original = AgentSpecDefinition.model_validate(original_data)

    with postgres_session_factory() as session:
        created = SQLAlchemyAgentSpecRepository(session).create(original)

    app_a = create_app(
        session_factory=postgres_session_factory,
        api_key=TEST_API_KEY,
    )

    app_b = create_app(
        session_factory=postgres_session_factory,
        api_key=TEST_API_KEY,
    )

    headers = {"X-AgentForge-API-Key": TEST_API_KEY}
    barrier = Barrier(2)

    candidate_a = {
        **original_data,
        "goal": "HTTP concurrent request A updates enterprise knowledge.",
    }

    candidate_b = {
        **original_data,
        "goal": "HTTP concurrent request B updates enterprise knowledge.",
    }

    def send_update(
        client: TestClient,
        candidate: dict,
        summary: str,
    ) -> tuple[int, dict]:
        barrier.wait(timeout=10)

        response = client.put(
            f"/api/v1/agent-specs/{created.id}",
            json={
                "expected_version": 1,
                "change_summary": summary,
                "spec": candidate,
            },
        )

        return response.status_code, response.json()

    with (
        TestClient(app_a, headers=headers) as client_a,
        TestClient(app_b, headers=headers) as client_b,
    ):
        with ThreadPoolExecutor(max_workers=2) as executor:
            future_a = executor.submit(
                send_update,
                client_a,
                candidate_a,
                "HTTP concurrent update A",
            )

            future_b = executor.submit(
                send_update,
                client_b,
                candidate_b,
                "HTTP concurrent update B",
            )

            results = [
                future_a.result(timeout=20),
                future_b.result(timeout=20),
            ]

    statuses = [status for status, _ in results]

    assert statuses.count(200) == 1
    assert statuses.count(409) == 1

    success_body = next(body for status, body in results if status == 200)

    conflict_body = next(body for status, body in results if status == 409)

    assert success_body["current_version"] == 2
    assert "Expected version 1" in conflict_body["detail"]

    # Verify the real PostgreSQL database state.
    with postgres_session_factory() as session:
        agent = session.get(AgentSpecModel, created.id)

        assert agent is not None
        assert agent.current_version == 2

        versions = session.scalars(
            select(AgentSpecVersionModel)
            .where(AgentSpecVersionModel.agent_spec_id == created.id)
            .order_by(AgentSpecVersionModel.version.asc())
        ).all()

        assert [item.version for item in versions] == [1, 2]


# ---------------------------------------------------------
# Test 5: Database transaction atomicity
# ---------------------------------------------------------


def test_postgres_update_transaction_rolls_back_on_version_insert_failure(
    postgres_session_factory,
    postgres_engine,
) -> None:
    original_data = load_spec()
    original = AgentSpecDefinition.model_validate(original_data)

    with postgres_session_factory() as session:
        created = SQLAlchemyAgentSpecRepository(session).create(original)

    # Generate unique PostgreSQL function and trigger identifiers.
    token = uuid4().hex
    function_name = f"af_fail_insert_{token}"
    trigger_name = f"af_fail_insert_{token}"

    try:
        # Install a test-only PostgreSQL trigger.
        # It fails only when version 2 is inserted for this AgentSpec.
        with postgres_engine.begin() as connection:
            connection.exec_driver_sql(
                f"""
                CREATE FUNCTION {function_name}()
                RETURNS trigger
                LANGUAGE plpgsql
                AS $function$
                BEGIN
                    RAISE EXCEPTION
                        'simulated version insert failure'
                        USING ERRCODE = '23514';
                END;
                $function$;
                """
            )

            connection.exec_driver_sql(
                f"""
                CREATE TRIGGER {trigger_name}
                BEFORE INSERT ON agent_spec_versions
                FOR EACH ROW
                WHEN (
                    NEW.agent_spec_id = '{created.id}'::uuid
                    AND NEW.version = 2
                )
                EXECUTE FUNCTION {function_name}();
                """
            )

        candidate_data = {
            **original_data,
            "goal": "This update must fail and roll back completely.",
        }

        candidate = AgentSpecDefinition.model_validate(candidate_data)

        # The repository must propagate the real database error.
        with postgres_session_factory() as session:
            repository = SQLAlchemyAgentSpecRepository(session)

            with pytest.raises(IntegrityError):
                repository.update(
                    spec_id=created.id,
                    expected_version=1,
                    spec=candidate,
                    change_summary="This update must fail",
                )

    finally:
        # Always remove test-only database objects.
        with postgres_engine.begin() as connection:
            connection.exec_driver_sql(
                f"""
                DROP TRIGGER IF EXISTS {trigger_name}
                ON agent_spec_versions;
                """
            )

            connection.exec_driver_sql(
                f"""
                DROP FUNCTION IF EXISTS {function_name}();
                """
            )

    # Verify rollback using a fresh database session.
    with postgres_session_factory() as session:
        agent = session.get(AgentSpecModel, created.id)

        assert agent is not None
        assert agent.current_version == 1
        assert agent.name == original_data["name"]

        versions = session.scalars(
            select(AgentSpecVersionModel)
            .where(AgentSpecVersionModel.agent_spec_id == created.id)
            .order_by(AgentSpecVersionModel.version.asc())
        ).all()

        assert len(versions) == 1
        assert versions[0].version == 1

        assert versions[0].spec == original.model_dump(mode="json")


# ---------------------------------------------------------
# Test 6: API Key authentication
# ---------------------------------------------------------


@pytest.mark.parametrize(
    ("headers", "expected_status"),
    [
        pytest.param(
            {},
            401,
            id="missing-api-key",
        ),
        pytest.param(
            {"X-AgentForge-API-Key": "invalid-agentforge-key"},
            401,
            id="invalid-api-key",
        ),
        pytest.param(
            {"X-AgentForge-API-Key": TEST_API_KEY},
            200,
            id="valid-api-key",
        ),
    ],
)
def test_postgres_api_key_authentication(
    postgres_session_factory,
    headers: dict,
    expected_status: int,
) -> None:
    app = create_app(
        session_factory=postgres_session_factory,
        api_key=TEST_API_KEY,
    )

    with TestClient(app) as client:
        response = client.get(
            "/api/v1/agent-specs",
            headers=headers,
        )

    assert response.status_code == expected_status
