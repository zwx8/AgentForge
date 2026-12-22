from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from openai import APITimeoutError

from backend.app.agents.generator.project_code_generator import (
    ProjectCodeGenerator,
)
from backend.app.llm.base import LLMResponseError
from backend.app.llm.config import LLMSettings
from backend.app.llm.openai_compatible import OpenAICompatibleLLM
from backend.app.llm.telemetry import BuildMetrics, current_metrics
from backend.tests.test_project_code_generator import (
    generation_kwargs as generation_kwargs,
)
from backend.tests.test_project_code_generator import (
    ordered_responses,
)
from backend.tests.test_project_code_generator import (
    project_plan as project_plan,
)
from backend.tests.test_project_planning_service import (
    FakeLLMClient,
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

MESSAGES = [{"role": "user", "content": "Generate JSON."}]


@pytest.fixture
def metrics():
    instance = BuildMetrics()
    token = current_metrics.set(instance)

    try:
        yield instance
    finally:
        current_metrics.reset(token)


def make_response(
    *,
    content='{"ok": true}',
    finish_reason="stop",
    usage=True,
):
    return SimpleNamespace(
        model="mock-model",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ],
        usage=(
            SimpleNamespace(
                prompt_tokens=100,
                completion_tokens=50,
                total_tokens=150,
                prompt_tokens_details=SimpleNamespace(
                    cached_tokens=40,
                ),
            )
            if usage
            else None
        ),
    )


def make_client(*responses):
    sdk = Mock()
    sdk.chat.completions.create.side_effect = responses

    client = OpenAICompatibleLLM(
        LLMSettings(
            max_retries=1,
            retry_delay_seconds=0,
        ),
        client=sdk,
    )

    return client, sdk


def test_initial_metrics(metrics):
    snapshot = metrics.snapshot()

    assert snapshot["generation_round"] == 0
    assert snapshot["total_files"] == 0
    assert snapshot["completed_files"] == 0
    assert snapshot["model"]["calls"] == 0
    assert snapshot["model"]["total_tokens"] == 0


def test_successful_model_request(metrics):
    client, sdk = make_client(make_response())

    assert client.chat_json(MESSAGES) == {"ok": True}

    model = metrics.snapshot()["model"]

    assert sdk.chat.completions.create.call_count == 1
    assert model["calls"] == 1
    assert model["successes"] == 1
    assert model["failures"] == 0
    assert model["in_flight"] == 0
    assert model["prompt_tokens"] == 100
    assert model["completion_tokens"] == 50
    assert model["total_tokens"] == 150
    assert model["cached_tokens"] == 40
    assert model["unknown_usage"] == 0
    assert model["unknown_cache"] == 0


def test_multiple_model_requests(metrics):
    client, _ = make_client(
        make_response(),
        make_response(),
        make_response(),
    )

    for _ in range(3):
        client.chat_json(MESSAGES)

    model = metrics.snapshot()["model"]

    assert model["calls"] == 3
    assert model["successes"] == 3
    assert model["prompt_tokens"] == 300
    assert model["completion_tokens"] == 150
    assert model["total_tokens"] == 450
    assert model["cached_tokens"] == 120


def test_timeout_retry_statistics(metrics):
    timeout = APITimeoutError(
        request=httpx.Request(
            "POST",
            "http://localhost:11434/v1/chat/completions",
        )
    )

    client, sdk = make_client(
        timeout,
        make_response(),
    )

    client.chat_json(MESSAGES)

    model = metrics.snapshot()["model"]

    assert sdk.chat.completions.create.call_count == 2
    assert model["calls"] == 2
    assert model["successes"] == 1
    assert model["failures"] == 1
    assert model["retries"] == 1
    assert model["in_flight"] == 0
    assert model["total_tokens"] == 150
    assert model["unknown_usage"] == 1


def test_missing_usage(metrics):
    client, _ = make_client(
        make_response(usage=False),
    )

    client.chat_json(MESSAGES)

    model = metrics.snapshot()["model"]

    assert model["calls"] == 1
    assert model["successes"] == 1
    assert model["unknown_usage"] == 1
    assert model["unknown_cache"] == 1
    assert model["total_tokens"] == 0


def test_truncated_response_usage_preserved(metrics):
    client, _ = make_client(
        make_response(
            content='{"unfinished":',
            finish_reason="length",
        )
    )

    with pytest.raises(LLMResponseError):
        client.chat_json(MESSAGES)

    model = metrics.snapshot()["model"]

    assert model["calls"] == 1
    assert model["failures"] == 1
    assert model["successes"] == 0
    assert model["total_tokens"] == 150
    assert model["in_flight"] == 0


def test_invalid_json_still_records_usage(metrics):
    client, _ = make_client(
        make_response(content="invalid JSON"),
    )

    with pytest.raises(LLMResponseError):
        client.chat_json(MESSAGES)

    model = metrics.snapshot()["model"]

    assert model["calls"] == 1
    assert model["total_tokens"] == 150
    assert model["in_flight"] == 0


def test_file_progress(metrics):
    metrics.begin_round(
        ["config.py", "main.py"],
    )

    metrics.file("config.py", "generating")

    snapshot = metrics.snapshot()

    assert snapshot["total_files"] == 2
    assert snapshot["completed_files"] == 0
    assert snapshot["files"]["config.py"]["status"] == "generating"

    metrics.file(
        "config.py",
        "completed",
        attempts=2,
        elapsed_seconds=1.5,
        recovery_count=0,
    )

    snapshot = metrics.snapshot()

    assert snapshot["completed_files"] == 1
    assert snapshot["files"]["config.py"]["attempts"] == 2
    assert snapshot["files"]["main.py"]["status"] == "pending"


def test_generation_round_reset(metrics):
    metrics.begin_round(["old.py"])
    metrics.file("old.py", "completed")

    metrics.begin_call(False)
    metrics.end_call(make_response(), True, 0.1)

    metrics.begin_round(["new.py", "main.py"])

    snapshot = metrics.snapshot()

    assert snapshot["generation_round"] == 2
    assert snapshot["completed_files"] == 0
    assert snapshot["total_files"] == 2
    assert "old.py" not in snapshot["files"]
    assert snapshot["model"]["total_tokens"] == 150


def test_snapshot_isolation(metrics):
    metrics.begin_round(["main.py"])

    snapshot = metrics.snapshot()

    snapshot["files"]["main.py"]["status"] = "completed"
    snapshot["model"]["calls"] = 999

    actual = metrics.snapshot()

    assert actual["completed_files"] == 0
    assert actual["model"]["calls"] == 0


def test_terminal_elapsed_time_frozen(metrics):
    metrics.transition("design")
    metrics.transition("code_generation")
    metrics.transition("completed", terminal=True)

    first = metrics.snapshot()
    second = metrics.snapshot()

    assert first["elapsed_seconds"] == second["elapsed_seconds"]
    assert first["stage_seconds"] == second["stage_seconds"]
    assert "design" in first["stage_seconds"]
    assert "code_generation" in first["stage_seconds"]


def test_thread_safe_accumulation(metrics):
    def record():
        for _ in range(100):
            metrics.begin_call(False)
            metrics.end_call(
                make_response(),
                True,
                0.01,
            )

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(record) for _ in range(4)]

        for future in futures:
            future.result()

    model = metrics.snapshot()["model"]

    assert model["calls"] == 400
    assert model["successes"] == 400
    assert model["in_flight"] == 0
    assert model["total_tokens"] == 60000
    assert model["cached_tokens"] == 16000


def test_concurrent_build_isolation():
    def run_build(count):
        instance = BuildMetrics()
        token = current_metrics.set(instance)

        try:
            client, _ = make_client(*[make_response() for _ in range(count)])

            for _ in range(count):
                client.chat_json(MESSAGES)

            return instance.snapshot()
        finally:
            current_metrics.reset(token)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(run_build, 3)
        second = pool.submit(run_build, 5)

        a = first.result()["model"]
        b = second.result()["model"]

    assert a["calls"] == 3
    assert a["total_tokens"] == 450
    assert b["calls"] == 5
    assert b["total_tokens"] == 750


def test_real_generator_progress(
    metrics,
    project_plan,
    generation_kwargs,
):
    snapshots = []

    class ObservedClient(FakeLLMClient):
        def chat_json(self, *args, **kwargs):
            snapshots.append(metrics.snapshot())
            return super().chat_json(*args, **kwargs)

    client = ObservedClient(
        ordered_responses(project_plan),
    )

    generator = ProjectCodeGenerator(client)
    result = generator.generate(**generation_kwargs)

    assert result.is_complete

    for index, snapshot in enumerate(snapshots):
        assert snapshot["completed_files"] == index

        generating = [
            path for path, state in snapshot["files"].items() if state["status"] == "generating"
        ]

        assert len(generating) == 1

    final = metrics.snapshot()

    assert final["generation_round"] == 1
    assert final["total_files"] == result.file_count
    assert final["completed_files"] == result.file_count

    for record in result.records:
        state = final["files"][record.path]

        assert state["status"] == "completed"
        assert state["attempts"] == record.attempts
        assert state["elapsed_seconds"] >= 0
