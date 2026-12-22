from io import BytesIO
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from backend.app.schemas.agent_spec import ModelConfig
from backend.app.services import agent_build_service
from backend.app.services.agent_build_service import (
    AgentBuildError,
    AgentBuildService,
)


@pytest.fixture
def target_model():
    return ModelConfig(
        provider="ollama",
        model="qwen3:4b-instruct",
        temperature=0.2,
        max_output_tokens=1024,
    )


@pytest.fixture
def generated_files():
    return {
        "README.md": "# Generated Agent",
        "agent_spec.json": "{}",
        "main.py": "print('Agent ready')\n",
    }


@pytest.fixture
def graph(monkeypatch, generated_files):
    instance = Mock()

    instance.invoke.return_value = {
        "review_passed": True,
        "status": "completed",
        "generated_files": generated_files,
    }

    factory = Mock(return_value=instance)

    monkeypatch.setattr(
        agent_build_service,
        "build_agent_graph",
        factory,
    )

    return instance, factory


@pytest.fixture
def service(graph, target_model):
    return AgentBuildService(
        llm_client=Mock(),
        target_model=target_model,
    )


def test_build_service_creates_valid_zip(
    service,
    generated_files,
):
    result = service.build("Build a knowledge base Agent.")

    assert result.filename.endswith(".zip")
    assert result.file_count == len(generated_files)

    with ZipFile(BytesIO(result.zip_content)) as archive:
        assert set(archive.namelist()) == set(generated_files)

        for path, content in generated_files.items():
            assert archive.read(path).decode("utf-8") == content


def test_build_service_uses_llm_for_planner_and_architect(
    graph,
    target_model,
):
    _, factory = graph
    llm_client = Mock()

    AgentBuildService(
        llm_client=llm_client,
        target_model=target_model,
    )

    factory.assert_called_once_with(
        llm_client=llm_client,
        architect_llm_client=llm_client,
        target_model=target_model,
    )


def test_build_service_passes_request_to_graph(
    service,
    graph,
):
    instance, _ = graph

    service.build("  Build a research Agent.  ")

    instance.invoke.assert_called_once_with(
        {
            "request": "Build a research Agent.",
            "revision_count": 0,
            "max_revisions": 2,
        },
        config={"recursion_limit": 32},
    )


def test_build_service_rejects_empty_request(
    service,
    graph,
):
    instance, _ = graph

    with pytest.raises(AgentBuildError, match="empty"):
        service.build("   ")

    instance.invoke.assert_not_called()


def test_build_service_rejects_failed_review(
    service,
    graph,
):
    instance, _ = graph
    instance.invoke.return_value["review_passed"] = False

    with pytest.raises(AgentBuildError, match="review"):
        service.build("Build an Agent.")


def test_build_service_rejects_failed_workflow(
    service,
    graph,
):
    instance, _ = graph
    instance.invoke.return_value["status"] = "failed"

    with pytest.raises(AgentBuildError, match="complete"):
        service.build("Build an Agent.")


def test_build_service_rejects_missing_project_files(
    service,
    graph,
):
    instance, _ = graph
    instance.invoke.return_value["generated_files"] = {}

    with pytest.raises(AgentBuildError, match="no project files"):
        service.build("Build an Agent.")


def test_build_service_handles_workflow_exception(
    service,
    graph,
):
    instance, _ = graph

    instance.invoke.side_effect = RuntimeError("Internal provider error.")

    with pytest.raises(
        AgentBuildError,
        match="development workflow failed",
    ):
        service.build("Build an Agent.")


def test_build_service_rejects_unsafe_generated_path(
    service,
    graph,
):
    instance, _ = graph

    instance.invoke.return_value["generated_files"] = {
        "../unsafe.py": "print('unsafe')",
    }

    with pytest.raises(
        AgentBuildError,
        match="could not be exported",
    ):
        service.build("Build an Agent.")


def test_build_service_requires_llm_client(target_model):
    with pytest.raises(ValueError, match="LLM client"):
        AgentBuildService(
            llm_client=None,
            target_model=target_model,
        )
