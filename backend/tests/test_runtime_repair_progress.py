from unittest.mock import Mock

import pytest

from backend.app.agents.generator.checkpoint import BuildCheckpoint, CheckpointStore
from backend.app.agents.generator.runtime_repair_controller import RuntimeRepairController
from backend.app.llm.base import LLMConnectionError
from backend.app.sandbox.test_runner import ProjectTestReport, ProjectTestStatus


def report(status):
    return ProjectTestReport(status, (), None, None, 0.1)


def controller(statuses, repairs):
    obj = RuntimeRepairController(Mock())
    obj._runner = Mock()
    obj._runner.run.side_effect = [report(status) for status in statuses]
    obj._service = Mock()
    obj._service.repair.side_effect = repairs
    return obj


def test_repair_progress_contains_initial_failure_and_retest():
    original = {"main.py": "print(1)"}
    fixed = {"main.py": "print(2)"}
    obj = controller([ProjectTestStatus.FAILED, ProjectTestStatus.PASSED], [(fixed, "fix")])
    progress = []
    result = obj.run(Mock(), original, on_progress=progress.append)
    assert [p.report.status for p in progress] == [ProjectTestStatus.FAILED, ProjectTestStatus.PASSED]
    assert result.files == fixed and result.report.passed
    assert progress[0].files == original and not progress[0].history
    assert progress[1].history[0]["changed_files"] == ["main.py"]
    assert obj._runner.run.call_count == 2
    assert obj._service.repair.call_count == 1


def test_nonrepairable_report_never_calls_model():
    obj = controller([ProjectTestStatus.INFRASTRUCTURE_FAILED], [])
    progress = []
    result = obj.run(Mock(), {"main.py": "print(1)"}, on_progress=progress.append)
    obj._service.repair.assert_not_called()
    assert len(progress) == 1 and not result.report.repairable


def test_model_failure_preserves_last_retested_files(tmp_path):
    original = {"main.py": "print(1)"}
    fixed = {"main.py": "print(2)"}
    obj = controller([ProjectTestStatus.FAILED, ProjectTestStatus.FAILED], [(fixed, "first fix"), LLMConnectionError("simulated provider outage")])
    store = CheckpointStore(tmp_path)
    key = "a" * 32
    cp = BuildCheckpoint(store, key, {"request": "test"})
    def persist(progress):
        cp.accept_runtime(progress.files, progress.report.to_payload(), progress.history)
    with pytest.raises(LLMConnectionError):
        obj.run(Mock(), original, on_progress=persist)
    saved = store.load(key)
    assert saved["files"] == fixed
    assert saved["runtime_test_report"]["status"] == "failed"
    assert len(saved["runtime_repair_history"]) == 1


def test_rejected_repair_publishes_history_then_retries():
    fixed = {"main.py": "print(2)"}
    obj = controller([ProjectTestStatus.FAILED, ProjectTestStatus.PASSED], [ValueError("rejected"), (fixed, "fix")])
    progress = []
    result = obj.run(Mock(), {"main.py": "print(1)"}, on_progress=progress.append)
    assert result.report.passed
    assert len(progress) == 3
    assert progress[1].history == ({"attempt": 1, "rejected": "rejected"},)
    assert len(progress[2].history) == 2
