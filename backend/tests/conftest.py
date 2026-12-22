import os
from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from backend.app.db.base import Base
from backend.app.main import create_app

TEST_API_KEY = "test-only-agentforge-key"


@pytest.fixture
def session_factory(tmp_path) -> Generator[sessionmaker[Session], None, None]:
    database_path = tmp_path / "agentforge_test.db"
    engine = create_engine(
        f"sqlite+pysqlite:///{database_path}",
        connect_args={"check_same_thread": False},
    )

    Base.metadata.create_all(engine)

    # Initialize the approval audit hash chain.
    with engine.begin() as connection:
        connection.execute(
            text(
                """
                INSERT INTO tool_approval_audit_chain_state
                    (id, last_sequence, last_hash)
                VALUES
                    (1, 0, :genesis_hash)
                """
            ),
            {"genesis_hash": "0" * 64},
        )

    factory = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    yield factory
    engine.dispose()


@pytest.fixture
def client(session_factory: sessionmaker[Session]) -> Generator[TestClient, None, None]:
    app = create_app(session_factory=session_factory, api_key=TEST_API_KEY)
    with TestClient(
        app,
        headers={"X-AgentForge-API-Key": TEST_API_KEY},
    ) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def postgres_engine():
    """Connect only to the explicitly named disposable agentforge_test database."""
    database_url = os.getenv("AGENTFORGE_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("Set AGENTFORGE_TEST_DATABASE_URL to run PostgreSQL integration tests.")

    parsed_url = make_url(database_url)
    if parsed_url.database != "agentforge_test":
        pytest.fail(
            "Safety check: AGENTFORGE_TEST_DATABASE_URL must target database 'agentforge_test'."
        )

    engine = create_engine(database_url, pool_pre_ping=True)
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
            migration_version = connection.execute(
                text("SELECT version_num FROM alembic_version")
            ).scalar_one_or_none()
            if migration_version != "81b11e7d410c":
                pytest.fail(
                    "The test database must be migrated to "
                    "81b11e7d410c before running tests. "
                    f"Current version: {migration_version}"
                )
    except Exception:
        engine.dispose()
        raise

    yield engine
    engine.dispose()


@pytest.fixture
def postgres_session_factory(postgres_engine):
    """Give each integration test a clean set of rows in the isolated test DB."""
    from sqlalchemy import text

    with postgres_engine.begin() as connection:
        connection.execute(
            text(
                """
                TRUNCATE TABLE
                    audit_verification_history,
                    tool_approval_audit_logs,
                    tool_approval_requests,
                    agent_spec_versions,
                    agent_specs
                    RESTART IDENTITY CASCADE
                """
            )
        )
    # Reset the audit hash chain state for test isolation.
    with postgres_engine.begin() as connection:
        connection.execute(
            text(
                """
                UPDATE tool_approval_audit_chain_state
                SET
                    last_sequence = 0,
                    last_hash = :genesis_hash,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = 1
                """
            ),
            {"genesis_hash": "0" * 64},
        )
    return sessionmaker(bind=postgres_engine, autoflush=False, expire_on_commit=False)
