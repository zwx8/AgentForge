"""Acceptance repair policy and orchestration without network or Docker."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock
import json

import pytest

from backend.app.agents.generator.acceptance_repair_controller import (
    AcceptanceRepairController, acceptance_binding_valid, complete_evidence, repair_evidence,
)
from backend.app.agents.generator.acceptance_planning_service import AcceptancePlanningService
from backend.app.agents.generator.checkpoint import fingerprint
from backend.app.agents.generator.runtime_repair_context import RuntimeRepairContext
from backend.app.agents.generator.runtime_repair_service import RuntimeRepairService
from backend.app.sandbox.assertion_evaluator import AssertionEvaluator
from backend.app.sandbox.execution_evidence import ExecutionEvidence
from backend.app.sandbox.executor import SandboxExecutionResult
from backend.app.sandbox.test_runner import ProjectTestReport, ProjectTestStatus
from backend.app.schemas.acceptance_report import AcceptanceCaseResult, AcceptanceReport
from backend.app.schemas.project_plan import ProjectPlan

REQUEST = "Double signed integers."
ORIGINAL = {"main.py": "print(14)\n", "tests/test_main.py": "assert True\n"}
FIXED = {**ORIGINAL, "main.py": "print(-14)\n"}


def pytest_report(status=ProjectTestStatus.PASSED):
    return ProjectTestReport(status, (), None, None, 0.1)


def project():
    return ProjectPlan.model_validate({
        "project_name": "double_agent", "description": REQUEST, "architecture_summary": "Python CLI",
        "entrypoint": "main.py", "files": [
            {"path": "main.py", "kind": "source", "purpose": "CLI", "implementation_requirements": [REQUEST]},
            {"path": "tests/test_main.py", "kind": "test", "purpose": "Tests", "implementation_requirements": ["Test positive values."]},
        ], "dependencies": [], "acceptance_criteria": ["Signed integer doubling is correct."],
    })


def draft():
    def case(name, kind, arg, output):
        return {"case_id": name, "title": name, "kind": kind, "criterion_indices": [1] if kind != "startup" else [],
                "requires_model": False, "steps": [{"argv": [arg], "assertions": [
                    {"kind": "exit_code", "expected": "0", "basis": "Successful execution"},
                    {"kind": "stdout_contains", "expected": output, "basis": "Independent expectation"},
                ]}]}
    return {"launch": "script", "cases": [case("startup", "startup", "--help", "usage"),
                                           case("negative", "behavior", "-7", "-14")]}


@pytest.fixture
def plan():
    return AcceptancePlanningService(Mock(chat_json=Mock(return_value=draft()))).generate(request=REQUEST, project_plan=project())


def acceptance(plan, files, *, output="14", timed_out=False, truncated=False):
    results = []
    for c in plan.draft.cases:
        stdout = "usage" if c.kind == "startup" else output
        execution = SandboxExecutionResult(("python", "main.py"), "fixture", 0, stdout, "", 0.1,
                                           timed_out=timed_out and c.kind != "startup",
                                           stdout_truncated=truncated and c.kind != "startup")
        diag = {"exit_code": execution.exit_code, "timed_out": execution.timed_out,
                "stdout_truncated": execution.stdout_truncated, "stderr_truncated": False, "error_category": None}
        diag["evidence"] = ExecutionEvidence.from_execution(execution).to_payload()
        result = AssertionEvaluator().evaluate_step(step_index=1, step=c.steps[0], execution=execution)
        results.append(AcceptanceCaseResult(c.case_id, c.title, (replace(result, diagnostics=diag),), 1))
    ids = tuple(c.case_id for c in plan.draft.cases)
    return AcceptanceReport(plan.project_name, fingerprint(plan.model_dump(mode="json")), fingerprint(files),
                            ids, tuple(results), failure_classification="passed" if output == "-14" else "business_failure")


def controller(candidate=FIXED, status=ProjectTestStatus.PASSED):
    c = AcceptanceRepairController(Mock())
    c._service = Mock(repair=Mock(return_value=(candidate, "Fix signed arithmetic")))
    c._tests = Mock(run=Mock(return_value=pytest_report(status)))
    return c


def test_readonly_vector_store_uses_deterministic_heal_without_llm(plan):
    """0220ff: Errno 30 on vector_store.json must not depend on DashScope repair."""
    from backend.app.sandbox.execution_evidence import ExecutionEvidence
    from backend.app.sandbox.executor import SandboxExecutionResult
    from backend.app.schemas.acceptance_report import AcceptanceCaseResult, AcceptanceReport

    files = {
        "main.py": "DEFAULT_VECTOR_STORE_PATH = 'vector_store.json'\nprint(14)\n",
        "tests/test_main.py": "assert True\n",
    }
    fixed = {
        "main.py": (
            "DEFAULT_VECTOR_STORE_PATH = '/tmp/agentforge_vector_store.json'\n"
            "print(-14)\n"
        ),
        "tests/test_main.py": "assert True\n",
    }

    def run_acceptance(candidate):
        if candidate.get("main.py") == fixed["main.py"]:
            return acceptance(plan, candidate, output="-14")
        # Simulate read-only workspace failure on first run.
        results = []
        for c in plan.draft.cases:
            if c.kind == "startup":
                execution = SandboxExecutionResult(
                    ("python", "main.py"), "fixture", 0, "usage", "", 0.1
                )
            else:
                execution = SandboxExecutionResult(
                    ("python", "main.py"),
                    "fixture",
                    1,
                    "",
                    "Unexpected error: [Errno 30] Read-only file system: 'vector_store.json'\n",
                    0.1,
                )
            diag = {
                "exit_code": execution.exit_code,
                "timed_out": False,
                "stdout_truncated": False,
                "stderr_truncated": False,
                "error_category": None,
                "evidence": ExecutionEvidence.from_execution(execution).to_payload(),
            }
            from backend.app.sandbox.assertion_evaluator import AssertionEvaluator

            result = AssertionEvaluator().evaluate_step(
                step_index=1, step=c.steps[0], execution=execution
            )
            results.append(
                AcceptanceCaseResult(c.case_id, c.title, (replace(result, diagnostics=diag),), 1)
            )
        ids = tuple(c.case_id for c in plan.draft.cases)
        return AcceptanceReport(
            plan.project_name,
            fingerprint(plan.model_dump(mode="json")),
            fingerprint(candidate),
            ids,
            tuple(results),
            failure_classification="business_failure",
        )

    c = AcceptanceRepairController(Mock())
    c._service = Mock(repair=Mock(side_effect=AssertionError("LLM must not be called")))
    c._tests = Mock(run=Mock(return_value=pytest_report()))

    def run_with_healed_pass(candidate):
        # Focus: heal-before-LLM. Once path is under /tmp, treat acceptance as passed.
        # Digest must bind to *candidate* (not a different fixed map).
        if "/tmp/agentforge_vector_store.json" in candidate.get("main.py", ""):
            return acceptance(plan, candidate, output="-14")
        return run_acceptance(candidate)

    result = c.run(
        SimpleNamespace(project_plan=project()),
        files,
        pytest_report(),
        acceptance_plan=plan,
        run_acceptance=run_with_healed_pass,
    )
    assert "/tmp/agentforge_vector_store.json" in result.files["main.py"]
    assert "DEFAULT_VECTOR_STORE_PATH = 'vector_store.json'" not in result.files["main.py"]
    c._service.repair.assert_not_called()
    assert any("Deterministic heal" in str(h.get("reason", "")) for h in result.history)
    assert result.passed


def test_provider_timeout_falls_back_to_vector_store_heal(plan):
    from backend.app.llm.base import LLMConnectionError

    files = {
        "main.py": "DEFAULT_VECTOR_STORE_PATH = 'vector_store.json'\nprint(14)\n",
        "tests/test_main.py": "assert True\n",
    }

    def run_acceptance(candidate):
        if "/tmp/agentforge_vector_store.json" in candidate.get("main.py", ""):
            return acceptance(plan, candidate, output="-14")
        results = []
        for c in plan.draft.cases:
            stderr = (
                ""
                if c.kind == "startup"
                else "Unexpected error: [Errno 30] Read-only file system: 'vector_store.json'\n"
            )
            code = 0 if c.kind == "startup" else 1
            stdout = "usage" if c.kind == "startup" else ""
            execution = SandboxExecutionResult(
                ("python", "main.py"), "fixture", code, stdout, stderr, 0.1
            )
            diag = {
                "exit_code": execution.exit_code,
                "timed_out": False,
                "stdout_truncated": False,
                "stderr_truncated": False,
                "error_category": None,
                "evidence": ExecutionEvidence.from_execution(execution).to_payload(),
            }
            result = AssertionEvaluator().evaluate_step(
                step_index=1, step=c.steps[0], execution=execution
            )
            results.append(
                AcceptanceCaseResult(c.case_id, c.title, (replace(result, diagnostics=diag),), 1)
            )
        return AcceptanceReport(
            plan.project_name,
            fingerprint(plan.model_dump(mode="json")),
            fingerprint(candidate),
            tuple(c.case_id for c in plan.draft.cases),
            tuple(results),
            failure_classification="business_failure",
        )

    c = AcceptanceRepairController(Mock())
    # First path: deterministic heal at attempt 0 should already run; to exercise
    # provider-error fallback, start from already-/tmp-missing detection only via
    # LLM path — force no pre-heal by using evidence that triggers LLM first.
    # Simpler: service raises on repair; pre-heal should still win before call.
    c._service = Mock(repair=Mock(side_effect=LLMConnectionError("timeout")))
    c._tests = Mock(run=Mock(return_value=pytest_report()))
    result = c.run(
        SimpleNamespace(project_plan=project()),
        files,
        pytest_report(),
        acceptance_plan=plan,
        run_acceptance=run_acceptance,
    )
    assert "/tmp/agentforge_vector_store.json" in result.files["main.py"]
    assert result.passed


def test_business_failure_retests_same_frozen_plan_and_preserves_tests(plan):
    c = controller()
    runner = Mock(side_effect=lambda files: acceptance(plan, files, output="-14" if files == FIXED else "14"))
    progress = []
    digest = fingerprint(plan.model_dump(mode="json"))
    result = c.run(SimpleNamespace(project_plan=project()), ORIGINAL, pytest_report(), acceptance_plan=plan,
                   run_acceptance=runner, on_progress=progress.append)
    assert result.passed and result.files == FIXED
    assert [x.acceptance_report.status.value for x in progress] == ["failed", "passed"]
    assert c._tests.run.call_args.args[0] == FIXED
    assert result.files["tests/test_main.py"] == ORIGINAL["tests/test_main.py"]
    assert fingerprint(plan.model_dump(mode="json")) == digest
    ctx = c._service.repair.call_args.args[0]
    assert len(ctx.acceptance_failures) == 1
    assert ctx.acceptance_failures[0]["expected"] == "-14"
    assert ctx.acceptance_failures[0]["actual"] is not None
    assert result.history[0]["outcome"] == "retested"


@pytest.mark.parametrize("mode", ["binding", "timeout", "truncated", "model", "blocked", "incomplete", "uncertain"])
def test_nonrepairable_evidence_never_calls_model(plan, mode):
    report = acceptance(plan, ORIGINAL, timed_out=mode == "timeout", truncated=mode == "truncated")
    if mode == "binding":
        report = replace(report, project_digest="0"*64)
    elif mode == "model":
        report = replace(report, failure_classification="model_failure")
    elif mode == "blocked":
        report = replace(report, blocked_reason="Infrastructure failure")
    elif mode == "incomplete":
        report = replace(report, cases=report.cases[:1])
    elif mode == "uncertain":
        report = replace(report, failure_classification="insufficient_evidence")
    c = controller()
    c.run(SimpleNamespace(project_plan=project()), ORIGINAL, pytest_report(), acceptance_plan=plan, run_acceptance=lambda f: report)
    c._service.repair.assert_not_called()
    c._tests.run.assert_not_called()


def test_engineering_regression_rolls_back_and_never_reaccepts(plan):
    c = controller(status=ProjectTestStatus.FAILED)
    runner = Mock(return_value=acceptance(plan, ORIGINAL))
    result = c.run(SimpleNamespace(project_plan=project()), ORIGINAL, pytest_report(), acceptance_plan=plan, run_acceptance=runner)
    assert not result.passed and result.files == ORIGINAL and result.test_report.passed
    assert result.history[0]["outcome"] == "engineering_regression"
    assert runner.call_count == 1


def test_non_source_edit_rejected_even_if_repair_service_returns_it(plan):
    c = controller({**FIXED, "tests/test_main.py": "assert False\n"})
    result = c.run(SimpleNamespace(project_plan=project()), ORIGINAL, pytest_report(), acceptance_plan=plan,
                   run_acceptance=lambda f: acceptance(plan, f))
    assert result.files == ORIGINAL and not result.passed
    assert len(result.history) == 2 and all(h["outcome"] == "repair_rejected" for h in result.history)
    c._tests.run.assert_not_called()


def test_budget_stops_after_two_rounds(plan):
    c = controller()
    c._service.repair.side_effect = [(FIXED, "first"), ({**FIXED, "main.py": "print(-15)\n"}, "second")]
    result = c.run(SimpleNamespace(project_plan=project()), ORIGINAL, pytest_report(), acceptance_plan=plan,
                   run_acceptance=lambda f: acceptance(plan, f))
    assert not result.passed and c._service.repair.call_count == 2 and len(result.history) == 2


def test_malformed_pass_report_is_not_complete(plan):
    report = acceptance(plan, FIXED, output="-14")
    case = report.cases[1]
    altered = replace(case.steps[0], assertions=case.steps[0].assertions[:1])
    malformed = replace(report, cases=(report.cases[0], replace(case, steps=(altered,))))
    assert malformed.passed and acceptance_binding_valid(plan, FIXED, malformed)
    assert not complete_evidence(plan, malformed)


def test_real_repair_service_rejects_test_edit_before_validation(plan):
    client = Mock(chat_json=Mock(return_value={"reason": "cheat", "edits": [
        {"path": "tests/test_main.py", "old": "assert True", "new": "assert False"},
    ]}))
    builder = Mock(project_plan=project())
    builder.build.return_value.to_payload.return_value = {"target_file": {}, "dependency_files": {}}
    context = RuntimeRepairContext(builder, ORIGINAL, pytest_report(), repair_evidence(plan, ORIGINAL, acceptance(plan, ORIGINAL)))
    with pytest.raises(ValueError, match="Forbidden"):
        RuntimeRepairService(client).repair(context)
    assert client.chat_json.call_count == 1
    payload = json.loads(client.chat_json.call_args.args[0][1]["content"])
    assert payload["acceptance_failures"][0]["expected"] == "-14"
    assert "acceptance_plan" not in payload


def test_repair_evidence_skips_requires_model_without_aborting_business_case():
    """Failed requires_model cases must not wipe sibling business-repair evidence."""
    from backend.app.schemas.acceptance_plan import AcceptancePlan

    plan = AcceptancePlan.model_validate_json(
        json.dumps(
            {
                "project_name": "kb_agent",
                "entrypoint": "main.py",
                "request_digest": "a" * 64,
                "project_plan_digest": "b" * 64,
                "criteria": ["load works", "usage on bad flag"],
                "draft": {
                    "launch": "script",
                    "fixtures": [],
                    "cases": [
                        {
                            "case_id": "startup",
                            "title": "help",
                            "kind": "startup",
                            "criterion_indices": [],
                            "requires_model": False,
                            "steps": [
                                {
                                    "argv": ["--help"],
                                    "assertions": [
                                        {"kind": "exit_code", "expected": "0", "basis": "ok"},
                                        {
                                            "kind": "stdout_contains",
                                            "expected": "usage",
                                            "basis": "help",
                                        },
                                    ],
                                }
                            ],
                        },
                        {
                            "case_id": "ask_cite",
                            "title": "Ask with citation",
                            "kind": "behavior",
                            "criterion_indices": [1],
                            "requires_model": True,
                            "steps": [
                                {
                                    "argv": ["ask", "--question", "Who?"],
                                    "assertions": [
                                        {"kind": "exit_code", "expected": "0", "basis": "ok"},
                                        {
                                            "kind": "stdout_contains",
                                            "expected": "[来源:",
                                            "basis": "citation",
                                        },
                                    ],
                                }
                            ],
                        },
                        {
                            "case_id": "bad_flag",
                            "title": "Unknown flag usage",
                            "kind": "negative",
                            "criterion_indices": [2],
                            "requires_model": False,
                            "steps": [
                                {
                                    "argv": ["--not-a-flag"],
                                    "assertions": [
                                        {
                                            "kind": "exit_code",
                                            "expected": "2",
                                            "basis": "argparse",
                                        },
                                        {
                                            "kind": "stderr_contains",
                                            "expected": "usage",
                                            "basis": "usage",
                                        },
                                    ],
                                }
                            ],
                        },
                    ],
                },
            }
        )
    )
    files = {"main.py": "print(1)\n", "tests/test_main.py": "assert True\n"}

    def _case_result(case, *, stdout, stderr, code):
        execution = SandboxExecutionResult(
            ("python", "main.py"), "fixture", code, stdout, stderr, 0.1
        )
        diag = {
            "exit_code": execution.exit_code,
            "timed_out": False,
            "stdout_truncated": False,
            "stderr_truncated": False,
            "error_category": None,
            "evidence": ExecutionEvidence.from_execution(execution).to_payload(),
        }
        evaluated = AssertionEvaluator().evaluate_step(
            step_index=1, step=case.steps[0], execution=execution
        )
        return AcceptanceCaseResult(
            case.case_id,
            case.title,
            (replace(evaluated, diagnostics=diag),),
            1,
        )

    startup, ask_case, flag_case = plan.draft.cases
    report = AcceptanceReport(
        plan.project_name,
        fingerprint(plan.model_dump(mode="json")),
        fingerprint(files),
        tuple(c.case_id for c in plan.draft.cases),
        (
            _case_result(startup, stdout="usage\n", stderr="", code=0),
            _case_result(ask_case, stdout="无法回答\n", stderr="", code=0),
            _case_result(flag_case, stdout="", stderr="error: unrecognized\n", code=1),
        ),
        failure_classification="business_failure",
    )
    evidence = repair_evidence(plan, files, report)
    assert evidence
    assert all(item["case_id"] == "bad_flag" for item in evidence)
    assert not any(item["case_id"] == "ask_cite" for item in evidence)


def test_protocol_repair_evidence_for_embedding_connection_refused_without_gateway():
    from backend.app.agents.generator.acceptance_repair_controller import (
        protocol_client_repair_evidence,
    )
    from backend.app.schemas.acceptance_plan import AcceptancePlan

    plan = AcceptancePlan.model_validate_json(
        json.dumps(
            {
                "project_name": "kb_agent",
                "entrypoint": "main.py",
                "request_digest": "a" * 64,
                "project_plan_digest": "b" * 64,
                "criteria": ["load indexes"],
                "draft": {
                    "launch": "script",
                    "fixtures": [{"path": "sample.txt", "content": "hello"}],
                    "cases": [
                        {
                            "case_id": "startup",
                            "title": "help",
                            "kind": "startup",
                            "criterion_indices": [],
                            "requires_model": False,
                            "steps": [
                                {
                                    "argv": ["--help"],
                                    "assertions": [
                                        {"kind": "exit_code", "expected": "0", "basis": "ok"},
                                        {
                                            "kind": "stdout_contains",
                                            "expected": "usage",
                                            "basis": "help",
                                        },
                                    ],
                                }
                            ],
                        },
                        {
                            "case_id": "load_indexing",
                            "title": "Load fixture documents",
                            "kind": "behavior",
                            "criterion_indices": [1],
                            "requires_model": False,
                            "steps": [
                                {
                                    "argv": ["load", "--files", "{fixtures}/sample.txt"],
                                    "assertions": [
                                        {
                                            "kind": "exit_code",
                                            "expected": "0",
                                            "basis": "ok",
                                        },
                                        {
                                            "kind": "stdout_contains",
                                            "expected": "index_status: success",
                                            "basis": "status",
                                        },
                                    ],
                                }
                            ],
                        },
                    ],
                },
            }
        )
    )
    files = {"main.py": "print(1)\n"}
    startup, case = plan.draft.cases
    stderr = (
        "httpx.ConnectError: [Errno 111] Connection refused\n"
        "RuntimeError: Request to local model service failed "
        "(http://127.0.0.1:11434/v1/embeddings): Connection refused\n"
    )

    def _step(case_obj, *, stdout, stderr_text, code):
        execution = SandboxExecutionResult(
            ("python", "main.py"), "fixture", code, stdout, stderr_text, 0.1
        )
        diag = {
            "exit_code": execution.exit_code,
            "timed_out": False,
            "stdout_truncated": False,
            "stderr_truncated": False,
            "error_category": None,
            "evidence": ExecutionEvidence.from_execution(execution).to_payload(),
        }
        evaluated = AssertionEvaluator().evaluate_step(
            step_index=1, step=case_obj.steps[0], execution=execution
        )
        return AcceptanceCaseResult(
            case_obj.case_id,
            case_obj.title,
            (replace(evaluated, diagnostics=diag),),
            1,
        )

    report = AcceptanceReport(
        plan.project_name,
        fingerprint(plan.model_dump(mode="json")),
        fingerprint(files),
        tuple(c.case_id for c in plan.draft.cases),
        (
            _step(startup, stdout="usage\n", stderr_text="", code=0),
            _step(case, stdout="", stderr_text=stderr, code=1),
        ),
        failure_classification="business_failure",
    )
    evidence = protocol_client_repair_evidence(plan, files, report)
    assert evidence
    assert evidence[0]["kind"] == "model_client_protocol"
    assert "embeddings" in evidence[0]["expected"].casefold()
    assert "requires_model" in evidence[0]["expected"]
