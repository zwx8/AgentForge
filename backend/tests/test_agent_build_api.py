from io import BytesIO
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.agents.generator.exporter import create_project_zip
from backend.app.api.routes.agent_builds import router
from backend.app.api.security import require_api_key
from backend.app.services.agent_build_service import (
    AgentBuildError,
    AgentBuildResult,
)

BUILD_URL = "/api/v1/agent-builds"


@pytest.fixture
def build_service():
    service = Mock()

    service.build.return_value = AgentBuildResult(
        filename="agent-project.zip",
        zip_content=create_project_zip(
            {
                "README.md": "# Generated Agent",
                "main.py": "print('Agent ready')\n",
            }
        ),
        file_count=2,
    )

    return service


@pytest.fixture
def app(build_service):
    application = FastAPI()

    application.state.agent_build_service = build_service
    application.state.api_key = "test-api-key"

    application.dependency_overrides[require_api_key] = lambda: None

    application.include_router(
        router,
        prefix=BUILD_URL,
    )

    return application


@pytest.fixture
def client(app):
    with TestClient(app) as test_client:
        yield test_client


def test_build_api_returns_zip(client, build_service):
    response = client.post(
        BUILD_URL,
        json={"request": "Build a research Agent."},
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    assert response.headers["content-disposition"] == ('attachment; filename="agent-project.zip"')
    assert response.headers["x-agent-file-count"] == "2"

    with ZipFile(BytesIO(response.content)) as archive:
        assert "README.md" in archive.namelist()
        assert "main.py" in archive.namelist()

    build_service.build.assert_called_once_with("Build a research Agent.")


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"request": ""},
        {"request": "   "},
        {"request": 123},
        {"request": None},
        {"request": "x" * 20001},
        {"request": "Build an Agent.", "unexpected": True},
    ],
)
def test_build_api_rejects_invalid_request(
    client,
    build_service,
    payload,
):
    response = client.post(
        BUILD_URL,
        json=payload,
    )

    assert response.status_code == 422
    build_service.build.assert_not_called()


def test_build_api_handles_build_failure(
    client,
    build_service,
):
    build_service.build.side_effect = AgentBuildError(
        "Internal error containing sensitive details."
    )

    response = client.post(
        BUILD_URL,
        json={"request": "Build an Agent."},
    )

    assert response.status_code == 422
    assert response.json() == {"detail": "Agent project could not be built."}

    assert "sensitive details" not in response.text


def test_build_api_handles_unavailable_service(
    app,
    client,
):
    app.state.agent_build_service = None

    response = client.post(
        BUILD_URL,
        json={"request": "Build an Agent."},
    )

    assert response.status_code == 503


def test_build_api_requires_authentication(
    app,
    client,
    build_service,
):
    app.dependency_overrides.pop(require_api_key)

    response = client.post(
        BUILD_URL,
        json={"request": "Build an Agent."},
    )

    assert response.status_code in (401, 403)
    build_service.build.assert_not_called()
