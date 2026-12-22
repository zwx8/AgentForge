"""Probe the actual offline sandbox before any paid build work."""

from __future__ import annotations

import subprocess

from backend.app.sandbox.executor import (
    DEFAULT_IMAGE,
    DockerSandboxExecutor,
    SandboxExecutionConfig,
    SandboxExecutionError,
)
from backend.app.sandbox.workspace import SandboxWorkspaceManager


def _docker_available() -> None:
    try:
        result = subprocess.run(
            ["docker", "version", "--format", "{{.Server.Version}}"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SandboxExecutionError(
            "Docker is unavailable. Start Docker Desktop/engine before running V2 builds."
        ) from exc
    if result.returncode != 0 or not result.stdout.strip():
        detail = (result.stderr or result.stdout or "").strip()[:400]
        raise SandboxExecutionError(
            "Docker engine is not reachable. "
            + (detail or "Verify Docker is running and the current user can call docker.")
        )


def _image_present(image: str) -> None:
    try:
        result = subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SandboxExecutionError(
            f"Unable to inspect required sandbox image {image!r}."
        ) from exc
    if result.returncode != 0:
        raise SandboxExecutionError(
            f"Sandbox image {image!r} is not present locally. "
            f"Run `docker pull {image}` once before building "
            "(preflight uses --pull never and will not download images)."
        )


def check_sandbox_ready(*, image: str = DEFAULT_IMAGE) -> dict:
    """Exercise the local image, engine and read-only workspace mount.

    No image pull, generated source execution, dependency download or LLM call.
    This is a point-in-time check, not a guarantee of later availability.
    """
    _docker_available()
    _image_present(image)
    marker = "agentforge-preflight-ok"
    with SandboxWorkspaceManager().managed({"probe.txt": marker}) as workspace:
        result = DockerSandboxExecutor(
            SandboxExecutionConfig(image=image, timeout_seconds=30)
        ).execute(
            workspace,
            [
                "python",
                "-I",
                "-c",
                "from pathlib import Path; print(Path('/workspace/probe.txt').read_text())",
            ],
        )
    if not result.succeeded or result.stdout.strip() != marker:
        raise SandboxExecutionError(
            "Sandbox preflight failed: Python probe did not succeed inside "
            f"{image}. Check Docker resources and image integrity."
        )
    return {
        "passed": True,
        "elapsed_seconds": result.elapsed_seconds,
        "image": image,
    }
