from unittest.mock import Mock

import pytest

from backend.app.sandbox import preflight
from backend.app.sandbox.executor import SandboxExecutionError, SandboxExecutionResult


def test_probe_uses_existing_executor_and_workspace(monkeypatch):
    def execute(workspace, command):
        assert (workspace.project_dir / "probe.txt").read_text() == "agentforge-preflight-ok"
        assert command[:3] == ["python", "-I", "-c"]
        return SandboxExecutionResult(tuple(command), "probe", 0, "agentforge-preflight-ok\n", "", 0.1)

    monkeypatch.setattr(preflight.DockerSandboxExecutor, "execute", lambda self, *a: execute(*a))
    assert preflight.check_sandbox_ready() == {
        "passed": True,
        "elapsed_seconds": 0.1,
        "image": "python:3.12-slim",
    }


@pytest.mark.parametrize("exit_code,stdout", [(1, ""), (0, "wrong"), (124, "")])
def test_probe_rejects_bad_result(monkeypatch, exit_code, stdout):
    result = SandboxExecutionResult((), "probe", exit_code, stdout, "", 0.1)
    monkeypatch.setattr(preflight.DockerSandboxExecutor, "execute", Mock(return_value=result))
    with pytest.raises(SandboxExecutionError):
        preflight.check_sandbox_ready()


def test_probe_propagates_docker_failure(monkeypatch):
    monkeypatch.setattr(preflight.DockerSandboxExecutor, "execute", Mock(side_effect=SandboxExecutionError("Docker unavailable")))
    with pytest.raises(SandboxExecutionError, match="Docker unavailable"):
        preflight.check_sandbox_ready()
