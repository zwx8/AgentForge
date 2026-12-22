from __future__ import annotations

import pytest

from backend.app.schemas.acceptance_plan import (
    AcceptanceAssertion,
    AcceptanceStep,
)
from backend.app.schemas.acceptance_report import (
    AcceptanceCaseResult,
    AcceptanceReport,
    AcceptanceStatus,
    AcceptanceStepResult,
    aggregate_status,
)
from backend.app.sandbox.assertion_evaluator import (
    AssertionEvaluator,
    resolve_json_pointer,
)
from backend.app.sandbox.executor import (
    SandboxExecutionResult,
)


P = AcceptanceStatus.PASSED
F = AcceptanceStatus.FAILED
I = AcceptanceStatus.INCONCLUSIVE
B = AcceptanceStatus.BLOCKED


def execution(
    stdout="",
    stderr="",
    exit_code=0,
    timed_out=False,
    stdout_truncated=False,
    stderr_truncated=False,
):
    return SandboxExecutionResult(
        command=("python", "main.py"),
        container_name="test-container",
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        elapsed_seconds=0.1,
        timed_out=timed_out,
        stdout_truncated=stdout_truncated,
        stderr_truncated=stderr_truncated,
    )


def assertion(
    kind,
    expected=None,
    pointer=None,
    tolerance=None,
):
    return AcceptanceAssertion(
        kind=kind,
        basis="Independent verification.",
        expected=expected,
        pointer=pointer,
        tolerance=tolerance,
    )


def test_load_success_oracle_accepts_equivalent_spellings():
    """4165b87: index_status: success oracle passes Status: success / Ingested chunks."""
    for stdout in (
        "Status: success\nIngested chunks: 1\n",
        "index_status: success\nchunk_count: 2\n",
        "ingestion_status: success\n",
        "indexed_chunks_count: 3\n",
        "Indexing complete\n",
        # JSON CLIs (06b9): {"status": "success"} must match canonical text oracle.
        '{\n  "loaded_files_count": 1,\n  "total_chunks": 1,\n  "status": "success"\n}\n',
        '{"status":"success","total_chunks":1}',
        '{"index_status": "success"}',
    ):
        result = AssertionEvaluator().evaluate(
            assertion("stdout_contains", "index_status: success"),
            execution(stdout, "", 0),
        )
        assert result.status == P, stdout


@pytest.mark.parametrize(
    "kind,expected,stdout,stderr,code,status",
    [
        ("exit_code", "0", "", "", 0, P),
        ("exit_code", "0", "", "", 1, F),
        ("exit_code", "2", "", "", 2, P),
        ("stdout_contains", "hello", "hello", "", 0, P),
        ("stdout_contains", "hello", "world", "", 0, F),
        ("stdout_not_contains", "error", "ok", "", 0, P),
        ("stdout_not_contains", "error", "error", "", 0, F),
        ("stderr_contains", "error", "", "error", 1, P),
        ("stderr_contains", "error", "", "", 1, F),
        ("stderr_not_contains", "secret", "", "ok", 0, P),
        ("stderr_not_contains", "secret", "", "secret", 0, F),
    ],
)
def test_basic_assertions(
    kind,
    expected,
    stdout,
    stderr,
    code,
    status,
):
    result = AssertionEvaluator().evaluate(
        assertion(kind, expected),
        execution(stdout, stderr, code),
    )

    assert result.status == status


@pytest.mark.parametrize(
    "document,expected,status",
    [
        ('{"value":75.67}', "75.67", P),
        ('{"value":85.2}', "75.67", F),
        ('{"value":"75.67"}', "75.67", F),
        ('{"value":true}', "1", F),
        ('{"value":1}', "true", F),
        ('{"value":1.0}', "1", P),
        ('{"value":null}', "null", P),
        ('{"value":[true]}', "[1]", F),
        ('{"value":{"x":true}}', '{"x":1}', F),
        ('{"value":1,"value":2}', "2", F),
        ('{"value":NaN}', "0", F),
        ('{"value":Infinity}', "0", F),
        ('{"value":1e999}', "0", F),
        ('{"value":1} extra', "1", F),
        ('{"other":1}', "1", F),
    ],
)
def test_json_equals(document, expected, status):
    result = AssertionEvaluator().evaluate(
        assertion(
            "json_equals",
            expected,
            "/value",
        ),
        execution(document),
    )

    assert result.status == status


@pytest.mark.parametrize(
    "document,status",
    [
        ('{"mean":75.67}', P),
        ('{"mean":75.68}', P),
        ('{"mean":75.69}', F),
        ('{"mean":85.2}', F),
        ('{"mean":"75.67"}', F),
        ('{"mean":true}', F),
        ('{"mean":null}', F),
    ],
)
def test_numeric_tolerance(document, status):
    result = AssertionEvaluator().evaluate(
        assertion(
            "json_number_close",
            "75.67",
            "/mean",
            0.01,
        ),
        execution(document),
    )

    assert result.status == status


def test_json_pointer_escaping():
    document = {"a/b": {"~key": [10, 20]}}

    assert resolve_json_pointer(
        document,
        "/a~1b/~0key/1",
    ) == 20


def test_json_pointer_root():
    document = {"value": 1}

    assert resolve_json_pointer(document, "") == document


@pytest.mark.parametrize(
    "pointer",
    ["/items/01", "/items/-1", "/items/3"],
)
def test_invalid_array_index(pointer):
    result = AssertionEvaluator().evaluate(
        assertion("json_exists", pointer=pointer),
        execution('{"items":[1,2]}'),
    )

    assert result.status == F


def test_json_null_exists():
    result = AssertionEvaluator().evaluate(
        assertion("json_exists", pointer="/value"),
        execution('{"value":null}'),
    )

    assert result.status == P


def test_truncated_stdout():
    result = AssertionEvaluator().evaluate(
        assertion("stdout_not_contains", "error"),
        execution(
            stdout="ok",
            stdout_truncated=True,
        ),
    )

    assert result.status == I


def test_truncated_stderr():
    result = AssertionEvaluator().evaluate(
        assertion("stderr_not_contains", "secret"),
        execution(stderr_truncated=True),
    )

    assert result.status == I


def test_truncated_json():
    result = AssertionEvaluator().evaluate(
        assertion("json_equals", "1", "/value"),
        execution(
            stdout='{"value":1}',
            stdout_truncated=True,
        ),
    )

    assert result.status == I


def test_timeout_never_passes():
    result = AssertionEvaluator().evaluate(
        assertion("exit_code", "124"),
        execution(
            exit_code=124,
            timed_out=True,
        ),
    )

    assert result.status == F


@pytest.mark.parametrize(
    "statuses,expected",
    [
        ((), I),
        ((P,), P),
        ((P, P), P),
        ((P, I), I),
        ((P, B), B),
        ((P, F), F),
        ((B, F, I), F),
    ],
)
def test_aggregate_status(statuses, expected):
    assert aggregate_status(statuses) == expected


def passing_step():
    step = AcceptanceStep(
        argv=("--help",),
        assertions=(
            assertion("exit_code", "0"),
            assertion("stdout_contains", "usage"),
        ),
    )

    return AssertionEvaluator().evaluate_step(
        step_index=1,
        step=step,
        execution=execution(stdout="usage: agent"),
    )


def test_step_passes():
    result = passing_step()

    assert result.status == P
    assert len(result.assertions) == 2


def test_empty_step_never_passes():
    result = AcceptanceStepResult(
        step_index=1,
        assertions=(),
    )

    assert result.status == I


def test_incomplete_case_never_passes():
    case = AcceptanceCaseResult(
        case_id="startup",
        title="Startup",
        steps=(passing_step(),),
        expected_step_count=2,
    )

    assert case.status == I


def test_blocked_case():
    case = AcceptanceCaseResult(
        case_id="model_case",
        title="Model behavior",
        steps=(),
        expected_step_count=1,
        blocked_reason="Model gateway unavailable.",
    )

    assert case.status == B


def test_report_passes():
    case = AcceptanceCaseResult(
        case_id="startup",
        title="Startup",
        steps=(passing_step(),),
        expected_step_count=1,
    )

    report = AcceptanceReport(
        project_name="demo_agent",
        acceptance_plan_digest="a" * 64,
        project_digest="b" * 64,
        expected_case_ids=("startup",),
        cases=(case,),
    )

    assert report.passed
    assert report.summary["passed"] == 1
    assert report.to_payload()["status"] == "passed"


def test_missing_case_prevents_report_pass():
    case = AcceptanceCaseResult(
        case_id="startup",
        title="Startup",
        steps=(passing_step(),),
        expected_step_count=1,
    )

    report = AcceptanceReport(
        project_name="demo_agent",
        acceptance_plan_digest="a" * 64,
        project_digest="b" * 64,
        expected_case_ids=("startup", "behavior"),
        cases=(case,),
    )

    assert not report.passed
    assert report.status == I
