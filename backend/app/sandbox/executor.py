from __future__ import annotations

import subprocess
import threading
import tempfile
import time
from dataclasses import dataclass
from uuid import uuid4

from backend.app.sandbox.workspace import SandboxWorkspace

DEFAULT_IMAGE = "python:3.12-slim"
DEFAULT_TIMEOUT_SECONDS = 60
MAX_OUTPUT_BYTES = 256 * 1024
MAX_COMMAND_ARGUMENTS = 128
MAX_COMMAND_BYTES = 32 * 1024


class SandboxExecutionError(RuntimeError):
    """Raised when sandbox infrastructure fails."""


@dataclass(frozen=True, slots=True)
class SandboxExecutionConfig:
    image: str = DEFAULT_IMAGE
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS
    memory_mb: int = 512
    cpus: float = 1.0
    pids_limit: int = 128

    def __post_init__(self) -> None:
        if not isinstance(self.image, str) or not self.image.strip():
            raise ValueError("Docker image cannot be empty.")

        if self.image.startswith("-") or any(char.isspace() for char in self.image):
            raise ValueError("Invalid Docker image.")

        if not 1 <= self.timeout_seconds <= 600:
            raise ValueError("Timeout must be between 1 and 600 seconds.")

        if not 128 <= self.memory_mb <= 4096:
            raise ValueError("Memory must be between 128 and 4096 MiB.")

        if not 0.25 <= self.cpus <= 4:
            raise ValueError("CPU limit must be between 0.25 and 4.")

        if not 16 <= self.pids_limit <= 512:
            raise ValueError("PID limit must be between 16 and 512.")


@dataclass(frozen=True, slots=True)
class SandboxExecutionResult:
    command: tuple[str, ...]
    container_name: str
    exit_code: int
    stdout: str
    stderr: str
    elapsed_seconds: float
    timed_out: bool = False
    stdout_truncated: bool = False
    stderr_truncated: bool = False

    @property
    def succeeded(self) -> bool:
        return not self.timed_out and self.exit_code == 0

    @property
    def failed(self) -> bool:
        return not self.succeeded

    def to_payload(self) -> dict:
        return {
            "command": list(self.command),
            "container_name": self.container_name,
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "elapsed_seconds": self.elapsed_seconds,
            "timed_out": self.timed_out,
            "stdout_truncated": self.stdout_truncated,
            "stderr_truncated": self.stderr_truncated,
            "succeeded": self.succeeded,
        }


class _BoundedOutput:
    """Drain a process stream while retaining bounded output."""

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._buffer = bytearray()
        self.truncated = False

    def read_stream(self, stream) -> None:
        try:
            while True:
                chunk = stream.read(8192)

                if not chunk:
                    break

                remaining = self._limit - len(self._buffer)

                if remaining > 0:
                    self._buffer.extend(chunk[:remaining])

                if len(chunk) > remaining:
                    self.truncated = True
        finally:
            stream.close()

    def get_text(self) -> str:
        return bytes(self._buffer).decode(
            "utf-8",
            errors="replace",
        )


class DockerSandboxExecutor:
    """Execute generated project commands inside Docker.

    Configuration must be supplied by trusted platform code.
    Generated projects cannot modify Docker runtime options.
    """

    def __init__(
        self,
        config: SandboxExecutionConfig | None = None,
    ) -> None:
        self._config = config or SandboxExecutionConfig()

    @property
    def config(self) -> SandboxExecutionConfig:
        return self._config

    @staticmethod
    def _validate_command(
        command: list[str] | tuple[str, ...],
    ) -> tuple[str, ...]:
        if not isinstance(command, (list, tuple)):
            raise TypeError("Command must be a list or tuple.")

        if not command:
            raise ValueError("Command cannot be empty.")

        if len(command) > MAX_COMMAND_ARGUMENTS:
            raise ValueError("Too many command arguments.")

        total_bytes = 0

        for argument in command:
            if not isinstance(argument, str):
                raise TypeError("Command arguments must be strings.")

            if "\x00" in argument:
                raise ValueError("Command contains a null byte.")

            total_bytes += len(argument.encode("utf-8"))

        if not command[0].strip():
            raise ValueError("Executable cannot be empty.")

        if total_bytes > MAX_COMMAND_BYTES:
            raise ValueError("Command exceeds size limit.")

        return tuple(command)

    @staticmethod
    def _validate_workspace(
        workspace: SandboxWorkspace,
    ) -> None:
        if not isinstance(workspace, SandboxWorkspace):
            raise TypeError("Expected a SandboxWorkspace.")

        if not workspace.exists:
            raise SandboxExecutionError("Workspace does not exist.")

        if workspace.root.is_symlink():
            raise SandboxExecutionError("Invalid workspace root.")

        if workspace.project_dir.is_symlink():
            raise SandboxExecutionError("Invalid project directory.")

        root = workspace.root.resolve()
        project = workspace.project_dir.resolve()

        if project.parent != root:
            raise SandboxExecutionError("Project directory escapes workspace.")

        if project.name != "project":
            raise SandboxExecutionError("Invalid project directory name.")

        if root.name != workspace.workspace_id:
            raise SandboxExecutionError("Workspace identity mismatch.")

    def _build_docker_command(
        self,
        *,
        workspace: SandboxWorkspace,
        command: tuple[str, ...],
        container_name: str,
    ) -> list[str]:
        project_dir = str(workspace.project_dir.resolve())

        if "," in project_dir or '"' in project_dir:
            raise SandboxExecutionError("Workspace path contains unsupported mount characters.")

        return [
            "docker",
            "run",
            "--rm",
            "--pull",
            "never",
            "--name",
            container_name,
            "--network",
            "none",
            "--read-only",
            "--user",
            "65534:65534",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges=true",
            "--memory",
            f"{self._config.memory_mb}m",
            "--memory-swap",
            f"{self._config.memory_mb}m",
            "--cpus",
            str(self._config.cpus),
            "--pids-limit",
            str(self._config.pids_limit),
            "--ulimit",
            "nofile=256:256",
            "--ulimit",
            "core=0:0",
            "--log-driver",
            "none",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,nodev,size=128m,mode=1777",
            "--mount",
            (f"type=bind,source={project_dir},target=/workspace,readonly"),
            "--workdir",
            "/workspace",
            "--env",
            "HOME=/tmp",
            "--env",
            "PYTHONUNBUFFERED=1",
            "--env",
            "PYTHONDONTWRITEBYTECODE=1",
            "--env",
            "PYTHONUTF8=1",
            "--env",
            "PYTHONPATH=/workspace:/workspace/src",
            "--entrypoint",
            command[0],
            self._config.image,
            *command[1:],
        ]

    @staticmethod
    def _remove_container(
        container_name: str,
    ) -> None:
        try:
            result = subprocess.run(
                ["docker", "rm", "-f", container_name],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                check=False,
                shell=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SandboxExecutionError("Unable to clean up sandbox container.") from exc

        if result.returncode != 0:
            message = result.stderr.lower()

            if "no such container" not in message:
                raise SandboxExecutionError("Docker container cleanup failed.")

    def _execution_started(self, container_name):
        pass

    def _execution_finished(self):
        pass

    def execute(
        self,
        workspace: SandboxWorkspace,
        command: list[str] | tuple[str, ...],
        *,
        stdin: str = "",
    ) -> SandboxExecutionResult:
        if not isinstance(stdin, str) or len(stdin.encode("utf-8")) > 65536:
            raise ValueError("Invalid or oversized stdin.")
        self._validate_workspace(workspace)

        validated_command = self._validate_command(command)

        container_name = f"agentforge-sandbox-{uuid4().hex}"

        docker_command = self._build_docker_command(
            workspace=workspace,
            command=validated_command,
            container_name=container_name,
        )

        started = time.perf_counter()
        if stdin:
            docker_command.insert(2, "-i")

        try:
            with tempfile.TemporaryFile() as input_file:
                input_file.write(stdin.encode("utf-8"))
                input_file.seek(0)
                process = subprocess.Popen(
                    docker_command,
                    stdin=input_file if stdin else subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    shell=False,
                )
        except OSError as exc:
            raise SandboxExecutionError("Unable to start Docker sandbox.") from exc

        stdout = _BoundedOutput(MAX_OUTPUT_BYTES)
        stderr = _BoundedOutput(MAX_OUTPUT_BYTES)

        stdout_thread = threading.Thread(
            target=stdout.read_stream,
            args=(process.stdout,),
            daemon=True,
        )

        stderr_thread = threading.Thread(
            target=stderr.read_stream,
            args=(process.stderr,),
            daemon=True,
        )

        timed_out = False

        try:
            stdout_thread.start()
            stderr_thread.start()
            self._execution_started(container_name)

            try:
                process.wait(
                    timeout=self._config.timeout_seconds,
                )
            except subprocess.TimeoutExpired:
                timed_out = True

        finally:
            try:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=10)
            finally:
                try:
                    self._remove_container(container_name)
                finally:
                    try:
                        self._execution_finished()
                    finally:
                        stdout_thread.join(timeout=10)
                        stderr_thread.join(timeout=10)

        if stdout_thread.is_alive() or stderr_thread.is_alive():
            raise SandboxExecutionError("Unable to finish collecting sandbox output.")

        exit_code = 124 if timed_out else process.returncode

        if not timed_out and exit_code == 125:
            raise SandboxExecutionError("Docker runtime failed: " + stderr.get_text()[:2000])

        return SandboxExecutionResult(
            command=validated_command,
            container_name=container_name,
            exit_code=exit_code,
            stdout=stdout.get_text(),
            stderr=stderr.get_text(),
            elapsed_seconds=time.perf_counter() - started,
            timed_out=timed_out,
            stdout_truncated=stdout.truncated,
            stderr_truncated=stderr.truncated,
        )
