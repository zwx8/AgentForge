import json

import pytest

from backend.app.agents.generator.context_optimization import compact_context, optimize_messages
from backend.app.llm.telemetry import BuildMetrics, current_metrics


@pytest.fixture
def messages():
    target = dict(path="main.py", kind="source", depends_on=["dep.py"])
    files = [target, dict(path="dep.py", depends_on=[]), dict(path="other.py", depends_on=[])]
    for file in files:
        file.update(interfaces=[{"name": "run"}], implementation_requirements=["detail " * 200])
    payload = dict(
        user_request="原始需求",
        target_file=target,
        project_plan=dict(files=files, acceptance_criteria=["all tests pass"]),
        dependency_files={"dep.py": "def run(): return 1"},
    )
    return [
        {"role": "system", "content": "contract"},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


@pytest.fixture
def enabled():
    token = compact_context.set(True)
    try:
        yield
    finally:
        compact_context.reset(token)


def test_disabled(messages):
    assert optimize_messages(messages) is messages


def test_retry_full(messages, enabled):
    assert optimize_messages(messages, retry=True) is messages


def test_preserves_contracts(messages, enabled):
    before = json.loads(messages[-1]["content"])
    result = optimize_messages(messages)
    after = json.loads(result[-1]["content"])
    assert len(result[-1]["content"].encode()) < len(messages[-1]["content"].encode())
    for key in ("user_request", "target_file", "dependency_files"):
        assert before[key] == after[key]
    assert (
        before["project_plan"]["acceptance_criteria"]
        == after["project_plan"]["acceptance_criteria"]
    )
    assert before["project_plan"]["files"][:2] == after["project_plan"]["files"][:2]
    assert after["project_plan"]["files"][2]["interfaces"] == [{"name": "run"}]
    assert "implementation_requirements" not in after["project_plan"]["files"][2]
    assert result[0] == messages[0]


def test_metrics(messages, enabled):
    metrics = BuildMetrics()
    token = current_metrics.set(metrics)
    try:
        optimize_messages(messages)
        optimize_messages(messages, retry=True)
        stats = metrics.snapshot()["context"]
        assert stats["requests"] == 2
        assert stats["optimized_requests"] == 1
        assert stats["sent_bytes"] < stats["original_bytes"]
    finally:
        current_metrics.reset(token)


def test_non_source_full(messages, enabled):
    payload = json.loads(messages[-1]["content"])
    payload["target_file"]["kind"] = "test"
    messages[-1]["content"] = json.dumps(payload)
    assert optimize_messages(messages) is messages
