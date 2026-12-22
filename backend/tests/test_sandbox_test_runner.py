from __future__ import annotations

import pytest

from backend.app.sandbox.executor import (
    SandboxExecutionResult,
)
from backend.app.sandbox.test_runner import (
    ProjectTestReport,
    ProjectTestRunner,
    ProjectTestStatus,
)


def make_result(
    exit_code: int,
    *,
    timed_out: bool = False,
) -> SandboxExecutionResult:
    return SandboxExecutionResult(
        command=("python", "-m", "pytest"),
        container_name="test",
        exit_code=exit_code,
        stdout="test output",
        stderr="",
        elapsed_seconds=0.1,
        timed_out=timed_out,
    )


@pytest.mark.parametrize(
    ("exit_code", "timed_out", "expected"),
    [
        (0, False, ProjectTestStatus.PASSED),
        (1, False, ProjectTestStatus.FAILED),
        (2, False, ProjectTestStatus.FAILED),
        (5, False, ProjectTestStatus.NO_TESTS),
        (90, False, ProjectTestStatus.DEPENDENCY_FAILED),
        (124, True, ProjectTestStatus.TIMEOUT),
    ],
)
def test_result_classification(
    exit_code,
    timed_out,
    expected,
):
    result = make_result(
        exit_code,
        timed_out=timed_out,
    )

    assert ProjectTestRunner._classify(result) == expected


def test_success_report():
    report = ProjectTestReport(
        status=ProjectTestStatus.PASSED,
        requirements=("pytest>=8.0",),
        download_result=make_result(0),
        test_result=make_result(0),
        elapsed_seconds=1.0,
    )

    assert report.passed
    assert not report.repairable
    assert report.to_payload()["status"] == "passed"


def test_failed_report():
    report = ProjectTestReport(
        status=ProjectTestStatus.FAILED,
        requirements=("pytest>=8.0",),
        download_result=make_result(0),
        test_result=make_result(1),
        elapsed_seconds=1.0,
    )

    assert not report.passed
    assert report.repairable


def test_infrastructure_failure_not_repairable():
    report = ProjectTestReport(
        status=ProjectTestStatus.INFRASTRUCTURE_FAILED,
        requirements=(),
        download_result=None,
        test_result=None,
        elapsed_seconds=0.1,
        error="Docker unavailable",
    )

    assert not report.passed
    assert not report.repairable


def test_invalid_dependency_report(tmp_path):
    from backend.app.sandbox.workspace import (
        SandboxWorkspaceManager,
    )

    manager = SandboxWorkspaceManager(tmp_path / "sandboxes")

    runner = ProjectTestRunner(
        workspace_manager=manager,
    )

    report = runner.run(
        {
            "main.py": "print('test')\n",
            "requirements.txt": "-e .",
        }
    )

    assert report.status == ProjectTestStatus.DEPENDENCY_FAILED
    assert report.download_result is None
    assert report.test_result is None
    assert manager.active_count == 0
