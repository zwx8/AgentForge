# AgentForge Phase 2.5 — Engineering Hardening Patch

This patch adds:
- Shared API-key protection for all `/api/v1/agent-specs` routes.
- Missing/invalid API-key tests.
- Optional real-PostgreSQL integration tests.
- A concurrency test proving that two updates based on V1 cannot both create V2.
- A database uniqueness-constraint test and JSONB round-trip test.
- A rollback-name collision regression test returning HTTP 409 instead of an unhandled database error.

## Apply

1. Back up your current AgentForge directory.
2. Extract this patch into the existing `AgentForge` root, preserving relative paths and replacing the listed files.
3. Add `AGENTFORGE_API_KEY=<your-secret>` to your local `.env`. Generate a value with:

   ```powershell
   uv run python -c "import secrets; print(secrets.token_urlsafe(32))"
   ```

   Do not paste the generated secret into chat or commit `.env`.
4. Restart Uvicorn after changing `.env`.

## API calls after enabling authentication

Every `/api/v1/agent-specs` request must include:

```text
X-AgentForge-API-Key: <your-local-secret>
```

Health checks remain public. This shared API key is a development/service-level gate,
not a production multi-user identity system. Production should use OIDC/JWT, RBAC,
tenant isolation, TLS, rate limiting, and managed secrets.

## Run ordinary tests

```powershell
uv run pytest -q
uv run ruff check .
```

PostgreSQL tests will be skipped unless `AGENTFORGE_TEST_DATABASE_URL` is set.

## Create and migrate the isolated test database

Ensure the `agentforge-postgres` container is healthy, then run:

```powershell
.\scripts\setup_postgres_test_db.ps1
$env:AGENTFORGE_DATABASE_URL = "postgresql+psycopg://agentforge:agentforge_dev_password@localhost:5432/agentforge_test"
uv run alembic upgrade head
Remove-Item Env:AGENTFORGE_DATABASE_URL
$env:AGENTFORGE_TEST_DATABASE_URL = "postgresql+psycopg://agentforge:agentforge_dev_password@localhost:5432/agentforge_test"
uv run pytest -q -m postgres
```

The test fixture checks that the database name is exactly `agentforge_test` and that
Alembic is at revision `20261205_0001`. It truncates test tables between integration
tests. Never point this variable at your development or production database.

## Expected tests

- Ordinary SQLite suite: 17 passed (including API-key and rollback-name collision tests).
- PostgreSQL integration suite: 3 passed when the isolated test DB is configured.

The PostgreSQL concurrency test uses two independent SQLAlchemy sessions and a
barrier to submit updates with `expected_version=1` concurrently. Exactly one must
succeed; the other must receive `VersionConflictError`; only V1 and V2 may exist.
