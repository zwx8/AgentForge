from __future__ import annotations

import io

import pytest

from backend.app.sandbox.executor import (
    MAX_COMMAND_ARGUMENTS,
    MAX_COMMAND_BYTES,
    DockerSandboxExecutor,
    SandboxExecutionConfig,
    SandboxExecutionError,
    SandboxExecutionResult,
    _BoundedOutput,
)
from backend.app.sandbox.workspace import SandboxWorkspaceManager


@pytest.fixture
def executor():
    return DockerSandboxExecutor()


@pytest.fixture
def workspace(tmp_path):
    manager = SandboxWorkspaceManager(tmp_path / "sandboxes")

    with manager.managed({"main.py": "print('Hello Sandbox')\n"}) as workspace:
        yield workspace


def test_default_config():
    config = SandboxExecutionConfig()

    assert config.image == "python:3.12-slim"
    assert config.memory_mb == 512
    assert config.cpus == 1.0
    assert config.timeout_seconds == 60


@pytest.mark.parametrize(
    "kwargs",
    [
        {"image": ""},
        {"image": "--privileged"},
        {"timeout_seconds": 0},
        {"timeout_seconds": 601},
        {"memory_mb": 64},
        {"memory_mb": 8192},
        {"cpus": 0},
        {"cpus": 8},
        {"pids_limit": 0},
        {"pids_limit": 1024},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        SandboxExecutionConfig(**kwargs)


def test_validate_command(executor):
    result = executor._validate_command(["python", "main.py"])

    assert result == ("python", "main.py")


@pytest.mark.parametrize(
    "command",
    [
        [],
        [""],
        ["python", "\x00"],
        ["python"] * (MAX_COMMAND_ARGUMENTS + 1),
        ["python", "x" * MAX_COMMAND_BYTES],
    ],
)
def test_invalid_command(executor, command):
    with pytest.raises(ValueError):
        executor._validate_command(command)


def test_command_must_not_be_string(executor):
    with pytest.raises(TypeError):
        executor._validate_command("python main.py")


def test_command_arguments_must_be_strings(executor):
    with pytest.raises(TypeError):
        executor._validate_command(["python", 123])


def test_docker_security_options(executor, workspace):
    command = executor._build_docker_command(
        workspace=workspace,
        command=("python", "main.py"),
        container_name="test-sandbox",
    )

    assert command[:2] == ["docker", "run"]
    assert "--rm" in command
    assert "--read-only" in command

    assert command[command.index("--network") + 1] == "none"
    assert command[command.index("--pull") + 1] == "never"
    assert command[command.index("--user") + 1] == "65534:65534"
    assert command[command.index("--cap-drop") + 1] == "ALL"

    assert "no-new-privileges=true" in command
    assert "--privileged" not in command
    assert "--env-file" not in command
    assert "/var/run/docker.sock" not in " ".join(command)


def test_resource_limits(executor, workspace):
    command = executor._build_docker_command(
        workspace=workspace,
        command=("python", "main.py"),
        container_name="test-sandbox",
    )

    assert command[command.index("--memory") + 1] == "512m"
    assert command[command.index("--memory-swap") + 1] == "512m"
    assert command[command.index("--cpus") + 1] == "1.0"
    assert command[command.index("--pids-limit") + 1] == "128"


def test_workspace_readonly_mount(executor, workspace):
    command = executor._build_docker_command(
        workspace=workspace,
        command=("python", "main.py"),
        container_name="test-sandbox",
    )

    mount = command[command.index("--mount") + 1]

    assert str(workspace.project_dir.resolve()) in mount
    assert "target=/workspace,readonly" in mount


def test_command_isolated_from_docker_options(executor, workspace):
    command = executor._build_docker_command(
        workspace=workspace,
        command=("python", "--privileged"),
        container_name="test-sandbox",
    )

    assert command[-2:] == [
        "python:3.12-slim",
        "--privileged",
    ]

    assert "--privileged" not in command[:-2]


def test_missing_workspace(executor, workspace):
    workspace.project_dir.rename(workspace.root / "removed")

    with pytest.raises(
        SandboxExecutionError,
        match="does not exist",
    ):
        executor.execute(
            workspace,
            ["python", "main.py"],
        )


def test_bounded_output():
    output = _BoundedOutput(8)

    output.read_stream(io.BytesIO(b"abcdefghijkl"))

    assert output.get_text() == "abcdefgh"
    assert output.truncated


def test_normal_output():
    output = _BoundedOutput(100)

    output.read_stream(io.BytesIO(b"hello"))

    assert output.get_text() == "hello"
    assert not output.truncated


def test_invalid_utf8_output():
    output = _BoundedOutput(100)

    output.read_stream(io.BytesIO(b"\xff"))

    assert output.get_text() == "\ufffd"


def test_success_result():
    result = SandboxExecutionResult(
        command=("python", "main.py"),
        container_name="test",
        exit_code=0,
        stdout="success",
        stderr="",
        elapsed_seconds=0.5,
    )

    assert result.succeeded
    assert not result.failed
    assert result.to_payload()["succeeded"] is True


def test_failed_result():
    result = SandboxExecutionResult(
        command=("python", "main.py"),
        container_name="test",
        exit_code=1,
        stdout="",
        stderr="RuntimeError",
        elapsed_seconds=0.5,
    )

    assert result.failed
    assert not result.succeeded


def test_timeout_result():
    result = SandboxExecutionResult(
        command=("python", "main.py"),
        container_name="test",
        exit_code=124,
        stdout="",
        stderr="",
        elapsed_seconds=1.0,
        timed_out=True,
    )

    assert result.failed
    assert result.timed_out
