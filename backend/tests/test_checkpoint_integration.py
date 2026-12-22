import json
from unittest.mock import Mock

import pytest

from backend.app.agents.generator.checkpoint import (
    BuildCheckpoint,
    CheckpointStore,
    current_checkpoint,
)
from backend.app.agents.generator.project_code_generator import (
    ProjectCodeGenerator,
    ProjectGenerationError,
)
from backend.app.llm.telemetry import BuildMetrics, current_metrics
from backend.tests.test_project_code_generator import SOURCES
from backend.tests.test_project_code_generator import (
    generation_kwargs as generation_kwargs,
)
from backend.tests.test_project_code_generator import (
    project_plan as project_plan,
)
from backend.tests.test_project_planning_service import (
    agent_spec as agent_spec,
)
from backend.tests.test_project_planning_service import (
    development_plan as development_plan,
)
from backend.tests.test_project_planning_service import (
    model_project_plan as model_project_plan,
)

KEY = "a" * 32


class MockGenerationClient:
    def __init__(self, fail_at=None):
        self.fail_at = fail_at
        self.calls = []

    def chat_json(self, messages, **kwargs):
        payload = json.loads(messages[-1]["content"])
        path = payload["target_file"]["path"]
        self.calls.append(path)

        if path == self.fail_at:
            raise RuntimeError("Simulated model interruption.")

        return {
            "path": path,
            "content": SOURCES[path],
        }


def generate_with_checkpoint(
    client,
    checkpoint,
    generation_kwargs,
    *,
    workers=1,
):
    metrics = BuildMetrics()
    checkpoint_token = current_checkpoint.set(checkpoint)
    metrics_token = current_metrics.set(metrics)

    try:
        result = ProjectCodeGenerator(
            client,
            max_parallel_files=workers,
        ).generate(**generation_kwargs)

        return result, metrics.snapshot()

    finally:
        current_metrics.reset(metrics_token)
        current_checkpoint.reset(checkpoint_token)


@pytest.mark.parametrize("workers", [1, 2, 3])
def test_resume_after_model_interruption(
    tmp_path,
    generation_kwargs,
    workers,
):
    store = CheckpointStore(tmp_path)
    checkpoint = BuildCheckpoint(
        store,
        KEY,
        {"request": generation_kwargs["request"]},
    )

    interrupted_client = MockGenerationClient(
        fail_at="main.py",
    )

    with pytest.raises(ProjectGenerationError):
        generate_with_checkpoint(
            interrupted_client,
            checkpoint,
            generation_kwargs,
            workers=workers,
        )

    # Simulate a new process reading the checkpoint.
    restarted_store = CheckpointStore(tmp_path)
    saved = restarted_store.load(KEY)
    saved_paths = set(saved["files"])

    assert saved_paths
    assert "main.py" not in saved_paths

    resumed_checkpoint = BuildCheckpoint(
        restarted_store,
        KEY,
        saved,
    )
    resumed_client = MockGenerationClient()

    result, progress = generate_with_checkpoint(
        resumed_client,
        resumed_checkpoint,
        generation_kwargs,
        workers=workers,
    )

    assert result.is_complete
    assert result.files == SOURCES
    assert saved_paths.isdisjoint(resumed_client.calls)
    assert set(resumed_client.calls) == set(SOURCES) - saved_paths

    for path in saved_paths:
        assert progress["files"][path]["resumed"] is True
        assert progress["files"][path]["attempts"] == 0

    assert progress["completed_files"] == len(SOURCES)


def test_changed_request_invalidates_checkpoint(
    tmp_path,
    generation_kwargs,
):
    store = CheckpointStore(tmp_path)
    checkpoint = BuildCheckpoint(
        store,
        KEY,
        {"request": generation_kwargs["request"]},
    )

    generate_with_checkpoint(
        MockGenerationClient(),
        checkpoint,
        generation_kwargs,
    )

    changed_kwargs = {
        **generation_kwargs,
        "request": generation_kwargs["request"] + " Updated requirement.",
    }

    client = MockGenerationClient()

    result, progress = generate_with_checkpoint(
        client,
        checkpoint,
        changed_kwargs,
    )

    assert result.is_complete
    assert set(client.calls) == set(SOURCES)
    assert not any(file.get("resumed") for file in progress["files"].values())


def test_invalid_saved_source_is_regenerated(
    tmp_path,
    generation_kwargs,
):
    store = CheckpointStore(tmp_path)
    checkpoint = BuildCheckpoint(
        store,
        KEY,
        {"request": generation_kwargs["request"]},
    )

    generate_with_checkpoint(
        MockGenerationClient(),
        checkpoint,
        generation_kwargs,
    )

    saved = store.load(KEY)
    saved["files"]["custom_logic.py"] = "def broken("
    store.save(KEY, saved)

    client = MockGenerationClient()

    result, _ = generate_with_checkpoint(
        client,
        BuildCheckpoint(store, KEY, store.load(KEY)),
        generation_kwargs,
    )

    assert result.is_complete
    assert result.files == SOURCES
    assert "custom_logic.py" in client.calls


def test_resume_service_after_restart(
    tmp_path,
    monkeypatch,
):
    from backend.app.services import agent_build_v2_service as module

    payload = {
        "request": "Create a standalone agent.",
        "files": {},
    }

    CheckpointStore(tmp_path).save(KEY, payload)

    run = Mock()
    monkeypatch.setattr(module.AgentBuildV2Service, "_run", run)

    service = module.AgentBuildV2Service(
        checkpoint_dir=tmp_path,
    )

    try:
        resumed = service.resume(KEY)

        assert resumed["build_id"] != KEY
        assert resumed["status"] == "queued"

    finally:
        service.close()

    run.assert_called_once_with(
        resumed["build_id"],
        payload["request"],
        payload,
    )


def test_completed_checkpoint_cannot_resume(tmp_path):
    from backend.app.services.agent_build_v2_service import (
        AgentBuildV2Service,
    )

    CheckpointStore(tmp_path).save(
        KEY,
        {
            "request": "Create a standalone agent.",
            "completed": True,
        },
    )

    service = AgentBuildV2Service(
        checkpoint_dir=tmp_path,
    )

    try:
        with pytest.raises(ValueError):
            service.resume(KEY)
    finally:
        service.close()
