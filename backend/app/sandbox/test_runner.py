from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from backend.app.sandbox.dependency_installer import (
    DependencyInstallationError,
    DependencyInstaller,
    DependencyResolutionError,
    DependencyResolver,
)
from backend.app.sandbox.executor import (
    DockerSandboxExecutor,
    SandboxExecutionConfig,
    SandboxExecutionError,
    SandboxExecutionResult,
)
from backend.app.sandbox.workspace import (
    SandboxWorkspace,
    SandboxWorkspaceError,
    SandboxWorkspaceManager,
)


class ProjectTestStatus(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    DEPENDENCY_FAILED = "dependency_failed"
    TIMEOUT = "timeout"
    INFRASTRUCTURE_FAILED = "infrastructure_failed"
    NO_TESTS = "no_tests"


@dataclass(frozen=True, slots=True)
class ProjectTestReport:
    status: ProjectTestStatus
    requirements: tuple[str, ...]
    download_result: SandboxExecutionResult | None
    test_result: SandboxExecutionResult | None
    elapsed_seconds: float
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.status == ProjectTestStatus.PASSED

    @property
    def repairable(self) -> bool:
        return self.status in {
            ProjectTestStatus.FAILED,
            ProjectTestStatus.NO_TESTS,
        }

    def to_payload(self) -> dict:
        return {
            "status": self.status.value,
            "passed": self.passed,
            "repairable": self.repairable,
            "requirements": list(self.requirements),
            "download_result": (
                self.download_result.to_payload() if self.download_result is not None else None
            ),
            "test_result": (
                self.test_result.to_payload() if self.test_result is not None else None
            ),
            "elapsed_seconds": self.elapsed_seconds,
            "error": self.error,
        }


# Trusted platform bootstrap code.
# Dependencies are installed offline before project imports.
_TEST_BOOTSTRAP = """
import os
import subprocess
import sys

requirements = sys.argv[1:]

if requirements:
    command = [
        sys.executable,
        "-I",
        "-m",
        "pip",
        "--isolated",
        "--disable-pip-version-check",
        "--no-cache-dir",
        "install",
        "--no-index",
        "--find-links=/wheelhouse",
        "--prefer-binary",
        "--target=/dependencies",
        "--",
        *requirements,
    ]

    result = subprocess.run(command, check=False)

    if result.returncode != 0:
        sys.exit(90)

env = os.environ.copy()

env["PYTHONPATH"] = (
    "/dependencies:/workspace:/workspace/src"
)
env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
env["PYTHONDONTWRITEBYTECODE"] = "1"

os.execve(
    sys.executable,
    [
        sys.executable,
        "-P",
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "--tb=short",
    ],
    env,
)
"""


class _OfflineTestExecutor(DockerSandboxExecutor):
    """Run dependency installation and tests without network access."""

    def __init__(
        self,
        wheelhouse: Path,
        config: SandboxExecutionConfig,
    ) -> None:
        super().__init__(config)
        self._wheelhouse = wheelhouse.resolve()

    def _build_docker_command(
        self,
        *,
        workspace: SandboxWorkspace,
        command: tuple[str, ...],
        container_name: str,
    ) -> list[str]:
        arguments = super()._build_docker_command(
            workspace=workspace,
            command=command,
            container_name=container_name,
        )

        source = str(self._wheelhouse)

        if "," in source or '"' in source:
            raise SandboxExecutionError("Unsupported wheelhouse path.")

        index = arguments.index("--entrypoint")

        arguments[index:index] = [
            "--mount",
            (f"type=bind,source={source},target=/wheelhouse,readonly"),
            "--tmpfs",
            ("/dependencies:rw,exec,nosuid,nodev,size=512m,mode=1777"),
        ]

        return arguments


class ProjectTestRunner:
    """Execute generated project tests in isolated containers."""

    def __init__(
        self,
        *,
        image: str = "python:3.12-slim",
        dependency_timeout_seconds: int = 300,
        test_timeout_seconds: int = 120,
        memory_mb: int = 1024,
        workspace_manager: SandboxWorkspaceManager | None = None,
    ) -> None:
        self._workspace_manager = workspace_manager or SandboxWorkspaceManager()

        self._installer = DependencyInstaller(
            image=image,
            timeout_seconds=dependency_timeout_seconds,
        )

        self._test_config = SandboxExecutionConfig(
            image=image,
            timeout_seconds=test_timeout_seconds,
            memory_mb=memory_mb,
        )

    @staticmethod
    def _classify(
        result: SandboxExecutionResult,
    ) -> ProjectTestStatus:
        if result.timed_out:
            return ProjectTestStatus.TIMEOUT

        if result.exit_code == 90:
            return ProjectTestStatus.DEPENDENCY_FAILED

        if result.exit_code == 5:
            return ProjectTestStatus.NO_TESTS

        if result.succeeded:
            return ProjectTestStatus.PASSED

        return ProjectTestStatus.FAILED

    def run(
        self,
        files: Mapping[str, str],
    ) -> ProjectTestReport:
        started = time.perf_counter()

        requirements: tuple[str, ...] = ()
        download_result = None
        test_result = None

        def report(
            status: ProjectTestStatus,
            error: str | None = None,
        ) -> ProjectTestReport:
            return ProjectTestReport(
                status=status,
                requirements=requirements,
                download_result=download_result,
                test_result=test_result,
                elapsed_seconds=time.perf_counter() - started,
                error=error,
            )

        try:
            # Validate and snapshot project files before downloading.
            with self._workspace_manager.managed(files) as workspace:
                manifest = DependencyResolver.resolve(files)

                requirements = manifest.requirements

                with self._installer.prepare(manifest) as prepared:
                    download_result = prepared.download_result

                    executor = _OfflineTestExecutor(
                        prepared.wheelhouse,
                        self._test_config,
                    )

                    test_result = executor.execute(
                        workspace,
                        [
                            "python",
                            "-I",
                            "-c",
                            _TEST_BOOTSTRAP,
                            *requirements,
                        ],
                    )

            status = self._classify(test_result)

            return report(status)

        except DependencyResolutionError as exc:
            return report(
                ProjectTestStatus.DEPENDENCY_FAILED,
                str(exc),
            )

        except DependencyInstallationError as exc:
            download_result = exc.result

            return report(
                ProjectTestStatus.DEPENDENCY_FAILED,
                str(exc),
            )

        except (
            SandboxExecutionError,
            SandboxWorkspaceError,
            OSError,
        ) as exc:
            return report(
                ProjectTestStatus.INFRASTRUCTURE_FAILED,
                str(exc),
            )
