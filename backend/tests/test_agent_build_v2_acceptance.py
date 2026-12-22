"""Production V2 acceptance gate with a scripted LLM and isolated stage doubles."""
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile
from io import BytesIO

import pytest

from backend.app.agents.generator.checkpoint import fingerprint
from backend.app.schemas.acceptance_report import (
    AcceptanceCaseResult, AcceptanceReport, AcceptanceStatus,
    AcceptanceStepResult, AssertionResult,
)
from backend.app.schemas.project_plan import ProjectPlan
from backend.app.services import agent_build_v2_service as module

REQUEST = "Build a standalone CLI that doubles a number."
ORIGINAL = {"main.py": "print(0)\n"}
REPAIRED = {"main.py": "print(6)\n"}


def project():
    return ProjectPlan.model_validate({
        "project_name": "double_agent", "description": "Double a number",
        "architecture_summary": "Python CLI", "entrypoint": "main.py",
        "files": [{"path": "main.py", "kind": "source", "purpose": "CLI",
                   "implementation_requirements": ["Double a number."]}],
        "dependencies": [], "acceptance_criteria": ["3 produces 6."],
    })


def draft():
    def case(name, kind, indices, argv, expected):
        return {"case_id": name, "title": name, "kind": kind,
                "criterion_indices": indices, "requires_model": False,
                "steps": [{"argv": argv, "assertions": [
                    {"kind": "exit_code", "expected": "0", "basis": "CLI succeeds"},
                    {"kind": "stdout_contains", "expected": expected, "basis": "Expected output"},
                ]}]}
    return {"launch": "script", "cases": [
        case("startup", "startup", [], ["--help"], "usage"),
        case("double", "behavior", [1], ["3"], "6"),
    ]}


def run_build(monkeypatch, tmp_path, *, outcome="passed", changed=None, bad_binding=False, tests_pass=True, planning_error=False, business_repair=False, missing_assertion=False, review_outcome="pass", review_invalid=False, review_error=False, resume_fields=None, preflight_error=False):
    initial = ProjectPlan.model_validate(resume_fields["project_plan"]) if resume_fields and "project_plan" in resume_fields else project()
    final = ProjectPlan.model_validate({**initial.model_dump(mode="json"), **(changed or {})})
    events = []
    engineering_files = ORIGINAL if business_repair else REPAIRED
    client = Mock()
    def model(messages, **kwargs):
        if "separate acceptance oracle reviewer" in messages[0]["content"]:
            events.append("review")
            assert REQUEST in messages[1]["content"]
            if review_error:
                raise RuntimeError("provider unavailable")
            return {"request_coverage": review_outcome, "request_reason": "fixture review",
                    "criteria": [{"criterion_index": 1, "verdict": "pass", "reason": "3 doubled is 6"}],
                    "cases": [] if review_invalid else [
                        {"case_id": name, "verdict": "pass", "reason": "fixture case"}
                        for name in ("startup", "double")]} 
        events.append("plan")
        if planning_error:
            raise RuntimeError("scripted provider unavailable")
        assert REQUEST in messages[1]["content"]
        assert "print(0)" not in messages[1]["content"]
        return draft()
    client.chat_json.side_effect = model
    def preflight():
        if preflight_error:
            raise module.SandboxExecutionError("Docker unavailable")
        return {"passed": True}
    monkeypatch.setattr(module, "check_sandbox_ready", preflight)
    monkeypatch.setattr(module, "create_llm_client", lambda: client)
    monkeypatch.setattr(module, "configure_router", lambda c: c)
    # Reuse the existing design checkpoint path; the test targets V2 stages
    # starting at acceptance planning, not the upstream design algorithms.
    payload = {"request": REQUEST, "development_plan": {}, "agent_spec": {},
               "project_plan": initial.model_dump(mode="json"),
               "acceptance_report": {"passed": True, "stale": True}}
    if resume_fields:
        payload.update(resume_fields)
    def generate(**kwargs):
        events.append("generate")
        assert "acceptance_plan" not in kwargs
        assert kwargs["project_plan"] == initial
        checkpoint = module.current_checkpoint.get()
        assert checkpoint.payload["acceptance_plan"]["status"] == "draft"
        assert checkpoint.payload["acceptance_plan_review"]["status"] == "passed"
        assert "acceptance_report" not in checkpoint.payload
        assert "acceptance_gate" not in checkpoint.payload
        assert "runtime_test_report" not in checkpoint.payload
        return SimpleNamespace(is_complete=True, final_plan=final, project=SimpleNamespace(files=ORIGINAL),
                               file_count=1, generation_rounds=1, total_repair_count=0)
    monkeypatch.setattr(module, "AutonomousProjectGenerator", lambda *a, **kw: SimpleNamespace(generate=generate))
    monkeypatch.setattr(module, "CodeGenerationContextBuilder", lambda **kw: SimpleNamespace(project_plan=kw["project_plan"]))
    def repair(builder, files, *, on_progress):
        events.append("repair")
        assert files == ORIGINAL
        result = SimpleNamespace(files=engineering_files, history=(), report=SimpleNamespace(
            passed=tests_pass, to_payload=lambda: {"passed": tests_pass}))
        on_progress(result)
        return result
    monkeypatch.setattr(module, "RuntimeRepairController", lambda c: SimpleNamespace(run=repair))
    def acceptance(**kwargs):
        events.append("acceptance")
        plan = kwargs["acceptance_plan"]
        assert kwargs["files"] in (engineering_files, REPAIRED)
        assert kwargs["project_plan"] == final
        assert plan.project_plan_digest == fingerprint(final.model_dump(mode="json"))
        assert plan.draft.cases[1].steps[0].assertions[1].expected == "6"
        ids = tuple(c.case_id for c in plan.draft.cases)
        if business_repair:
            from backend.app.sandbox.assertion_evaluator import AssertionEvaluator
            from backend.app.sandbox.execution_evidence import ExecutionEvidence
            from backend.app.sandbox.executor import SandboxExecutionResult
            cases = []
            for case in plan.draft.cases:
                stdout = "usage" if case.kind == "startup" else ("6" if kwargs["files"] == REPAIRED else "0")
                execution = SandboxExecutionResult(("python", "main.py"), "fixture", 0, stdout, "", 0.1)
                from dataclasses import replace
                step = AssertionEvaluator().evaluate_step(step_index=1, step=case.steps[0], execution=execution)
                diag = {"exit_code": 0, "timed_out": False, "stdout_truncated": False, "stderr_truncated": False,
                        "evidence": ExecutionEvidence.from_execution(execution).to_payload()}
                cases.append(AcceptanceCaseResult(case.case_id, case.title, (replace(step, diagnostics=diag),), 1))
            return AcceptanceReport(final.project_name, fingerprint(plan.model_dump(mode="json")),
                                    fingerprint(kwargs["files"]), ids, tuple(cases),
                                    failure_classification="passed" if kwargs["files"] == REPAIRED else "business_failure")
        cases = tuple(AcceptanceCaseResult(c.case_id, c.title, (
            AcceptanceStepResult(1, tuple(AssertionResult(a.kind, AcceptanceStatus(outcome), "fixture", expected=a.expected, pointer=a.pointer) for a in (c.steps[0].assertions[:1] if missing_assertion else c.steps[0].assertions))),
        ), 1) for c in plan.draft.cases)
        return AcceptanceReport(final.project_name, fingerprint(plan.model_dump(mode="json")),
                                "0" * 64 if bad_binding else fingerprint(REPAIRED), ids, cases)
    runner = Mock(side_effect=acceptance)
    monkeypatch.setattr(module, "AgentAcceptanceRunner", lambda **kw: SimpleNamespace(run=runner))
    if business_repair:
        from backend.app.agents.generator import acceptance_repair_controller as repair_module
        from backend.app.sandbox.test_runner import ProjectTestReport, ProjectTestStatus
        def business_fix(context):
            events.append("business_fix")
            assert context.files == ORIGINAL
            assert context.acceptance_failures[0]["expected"] == "6"
            return REPAIRED, "Fix the business output"
        def retest(files):
            events.append("retest")
            assert files == REPAIRED
            return ProjectTestReport(ProjectTestStatus.PASSED, (), None, None, 0.1)
        monkeypatch.setattr(repair_module, "RuntimeRepairService", lambda c: SimpleNamespace(repair=business_fix))
        monkeypatch.setattr(repair_module, "ProjectTestRunner", lambda: SimpleNamespace(run=retest))
    service = module.AgentBuildV2Service(checkpoint_dir=tmp_path)
    try:
        key = service.submit(REQUEST, resume_payload=payload)["build_id"]
    finally:
        service.close()
    return service, key, events


def test_acceptance_schema_and_feasibility_reject_non_objective_kinds():
    from pydantic import ValidationError

    from backend.app.schemas.acceptance_plan import (
        AcceptancePlan,
        acceptance_feasibility_issues,
    )

    with pytest.raises(ValidationError):
        AcceptancePlan.model_validate({
            "project_name": "double_agent",
            "entrypoint": "main.py",
            "request_digest": "a" * 64,
            "project_plan_digest": "b" * 64,
            "criteria": ["3 produces 6."],
            "draft": {
                "launch": "script",
                "cases": [
                    {
                        "case_id": "startup",
                        "title": "help",
                        "kind": "startup",
                        "criterion_indices": [],
                        "requires_model": False,
                        "steps": [{"argv": ["--help"], "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {"kind": "stdout_contains", "expected": "usage", "basis": "help"},
                        ]}],
                    },
                    {
                        "case_id": "double",
                        "title": "double",
                        "kind": "behavior",
                        "criterion_indices": [1],
                        "requires_model": False,
                        "steps": [{"argv": ["3"], "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {"kind": "semantic", "expected": "rubric", "basis": "advisory"},
                        ]}],
                    },
                ],
            },
        })

    import json

    plan = AcceptancePlan.model_validate_json(json.dumps({
        "project_name": "double_agent",
        "entrypoint": "main.py",
        "request_digest": "a" * 64,
        "project_plan_digest": "b" * 64,
        "criteria": ["3 produces 6."],
        "draft": draft(),
    }))
    assert acceptance_feasibility_issues(plan) == []

    weak = AcceptancePlan.model_validate_json(json.dumps({
        "project_name": "double_agent",
        "entrypoint": "main.py",
        "request_digest": "a" * 64,
        "project_plan_digest": "b" * 64,
        "criteria": ["3 produces 6."],
        "draft": {
            "launch": "script",
            "cases": [
                {
                    "case_id": "startup",
                    "title": "help",
                    "kind": "startup",
                    "criterion_indices": [],
                    "requires_model": False,
                    "steps": [{"argv": ["--help"], "assertions": [
                        {"kind": "exit_code", "expected": "0", "basis": "ok"},
                        {"kind": "stdout_contains", "expected": "c", "basis": "placeholder"},
                    ]}],
                },
                {
                    "case_id": "double",
                    "title": "double",
                    "kind": "behavior",
                    "criterion_indices": [1],
                    "requires_model": False,
                    "steps": [{"argv": ["3"], "assertions": [
                        {"kind": "exit_code", "expected": "0", "basis": "ok"},
                        {"kind": "stdout_contains", "expected": "[", "basis": "placeholder"},
                    ]}],
                },
            ],
        },
    }))
    issues = acceptance_feasibility_issues(weak)
    assert any("weak placeholder" in item for item in issues)
    assert acceptance_feasibility_issues(plan) == []  # "usage" / "6" remain valid


def test_feasibility_rejects_basis_expected_mismatch_and_stdout_capture():
    import json

    from backend.app.schemas.acceptance_plan import AcceptancePlan, acceptance_feasibility_issues

    mismatched = AcceptancePlan.model_validate_json(json.dumps({
        "project_name": "ticket_agent",
        "entrypoint": "main.py",
        "request_digest": "a" * 64,
        "project_plan_digest": "b" * 64,
        "criteria": ["Draft references ticket id."],
        "draft": {
            "launch": "script",
            "fixtures": [{"path": "tickets.json", "content": '[{"ticket_id":"TICKET001"}]'}],
            "cases": [
                {
                    "case_id": "startup",
                    "title": "help",
                    "kind": "startup",
                    "criterion_indices": [],
                    "requires_model": False,
                    "steps": [{"argv": ["--help"], "assertions": [
                        {"kind": "exit_code", "expected": "0", "basis": "ok"},
                        {"kind": "stdout_contains", "expected": "usage", "basis": "help"},
                    ]}],
                },
                {
                    "case_id": "draft_ticket",
                    "title": "draft references ticket",
                    "kind": "behavior",
                    "criterion_indices": [1],
                    "requires_model": False,
                    "steps": [{"argv": ["draft", "TICKET001"], "assertions": [
                        {"kind": "exit_code", "expected": "0", "basis": "ok"},
                        {
                            "kind": "stdout_contains",
                            "expected": "pending",
                            "basis": "Draft should reference ticket_id TICKET001",
                        },
                    ]}],
                },
            ],
        },
    }))
    issues = acceptance_feasibility_issues(mismatched)
    assert any("conflicts with basis" in item for item in issues)

    infeasible = AcceptancePlan.model_validate_json(json.dumps({
        "project_name": "ticket_agent",
        "entrypoint": "main.py",
        "request_digest": "a" * 64,
        "project_plan_digest": "b" * 64,
        "criteria": ["Approve export."],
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
                    "steps": [{"argv": ["--help"], "assertions": [
                        {"kind": "exit_code", "expected": "0", "basis": "ok"},
                        {"kind": "stdout_contains", "expected": "usage", "basis": "help"},
                    ]}],
                },
                {
                    "case_id": "approval_flow",
                    "title": "approve using captured id",
                    "kind": "behavior",
                    "criterion_indices": [1],
                    "requires_model": False,
                    "steps": [
                        {
                            "argv": ["triage"],
                            "assertions": [
                                {"kind": "exit_code", "expected": "0", "basis": "ok"},
                                {
                                    "kind": "stdout_contains",
                                    "expected": "pending",
                                    "basis": "Extract request_id from stdout and save for next step",
                                },
                            ],
                        },
                        {
                            "argv": ["approve", "{scratch}/request_id.txt"],
                            "assertions": [
                                {"kind": "exit_code", "expected": "0", "basis": "ok"},
                                {"kind": "stdout_contains", "expected": "approved", "basis": "approved"},
                            ],
                        },
                    ],
                },
            ],
        },
    }))
    bad = acceptance_feasibility_issues(infeasible)
    assert any("cannot extract values from stdout" in item for item in bad)
    assert any("references {scratch}/request_id.txt" in item for item in bad)

    feasible = AcceptancePlan.model_validate_json(json.dumps({
        "project_name": "ticket_agent",
        "entrypoint": "main.py",
        "request_digest": "a" * 64,
        "project_plan_digest": "b" * 64,
        "criteria": ["Export via scratch."],
        "draft": {
            "launch": "script",
            "fixtures": [{"path": "req.json", "content": '{"request_id":"req_fixed_1"}'}],
            "cases": [
                {
                    "case_id": "startup",
                    "title": "help",
                    "kind": "startup",
                    "criterion_indices": [],
                    "requires_model": False,
                    "steps": [{"argv": ["--help"], "assertions": [
                        {"kind": "exit_code", "expected": "0", "basis": "ok"},
                        {"kind": "stdout_contains", "expected": "usage", "basis": "help"},
                    ]}],
                },
                {
                    "case_id": "scratch_write_read",
                    "title": "write then read scratch",
                    "kind": "behavior",
                    "criterion_indices": [1],
                    "requires_model": False,
                    "steps": [
                        {
                            "argv": ["triage", "--out", "{scratch}/report.json"],
                            "assertions": [
                                {"kind": "exit_code", "expected": "0", "basis": "ok"},
                                {
                                    "kind": "stdout_not_contains",
                                    "expected": "Traceback",
                                    "basis": "wrote report without traceback",
                                },
                            ],
                        },
                        {
                            "argv": [
                                "python",
                                "-c",
                                "print(open('{scratch}/report.json', encoding='utf-8').read())",
                            ],
                            "assertions": [
                                {"kind": "exit_code", "expected": "0", "basis": "ok"},
                                {
                                    "kind": "json_exists",
                                    "pointer": "/ticket_id",
                                    "basis": "report body has ticket_id",
                                },
                            ],
                        },
                    ],
                },
            ],
        },
    }))
    assert acceptance_feasibility_issues(feasible) == []


def test_feasibility_same_step_scratch_outfile_is_not_unread_artifact():
    import json

    from backend.app.schemas.acceptance_plan import AcceptancePlan, acceptance_feasibility_issues

    plan = AcceptancePlan.model_validate_json(json.dumps({
        "project_name": "ticket_agent",
        "entrypoint": "main.py",
        "request_digest": "a" * 64,
        "project_plan_digest": "b" * 64,
        "criteria": ["Triage writes JSON report."],
        "draft": {
            "launch": "script",
            "fixtures": [{"path": "tickets.json", "content": '[{"ticket_id":"TICKET001"}]'}],
            "cases": [
                {
                    "case_id": "startup",
                    "title": "help",
                    "kind": "startup",
                    "criterion_indices": [],
                    "requires_model": False,
                    "steps": [{"argv": ["--help"], "assertions": [
                        {"kind": "exit_code", "expected": "0", "basis": "ok"},
                        {"kind": "stdout_contains", "expected": "usage", "basis": "help"},
                    ]}],
                },
                {
                    "case_id": "triage_output_json",
                    "title": "triage output json",
                    "kind": "behavior",
                    "criterion_indices": [1],
                    "requires_model": False,
                    "steps": [{
                        "argv": ["triage", "{fixtures}/tickets.json", "{scratch}/triage.json"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "TICKET001",
                                "basis": "Write triage JSON output for ticket_id TICKET001",
                            },
                        ],
                    }],
                },
            ],
        },
    }))
    issues = acceptance_feasibility_issues(plan)
    assert not any("cannot extract values from stdout" in item for item in issues)
    assert not any("triage.json" in item for item in issues)


def test_feasibility_allows_scratch_workspace_dirs_and_evidence_backed_rewrites():
    import json

    from backend.app.schemas.acceptance_plan import (
        AcceptancePlan,
        acceptance_feasibility_issues,
        suggest_contains_expected,
    )

    # Evidence from fixtures / argv only — no invented domain vocabulary.
    assert suggest_contains_expected(
        case_id="ingest_and_triage",
        case_kind="behavior",
        assertion_kind="stdout_contains",
        argv=["triage", "--workspace", "{scratch}/ws_json"],
        title="triage",
        basis="classification output",
        fixtures=[{"path": "t.json", "content": '[{"ticket_id":"TICKET001","subject":"退款"}]'}],
    ) == "TICKET001"
    assert suggest_contains_expected(
        case_id="load_records",
        case_kind="behavior",
        assertion_kind="stdout_contains",
        argv=["load", "{fixtures}/tickets.json", "--workspace", "{scratch}/ws_json"],
        title="load",
        basis="loaded tickets",
        fixtures=[],
    ) is None
    assert suggest_contains_expected(
        case_id="draft_ticket",
        case_kind="behavior",
        assertion_kind="stdout_contains",
        argv=["draft", "TICKET009"],
        title="draft",
        basis="reply references ticket",
        fixtures=[],
    ) == "TICKET009"

    plan = AcceptancePlan.model_validate_json(json.dumps({
        "project_name": "ticket_agent",
        "entrypoint": "main.py",
        "request_digest": "a" * 64,
        "project_plan_digest": "b" * 64,
        "criteria": ["Ingest and triage tickets."],
        "draft": {
            "launch": "script",
            "fixtures": [{"path": "tickets.json", "content": '[{"ticket_id":"TICKET001","subject":"退款"}]'}],
            "cases": [
                {
                    "case_id": "startup",
                    "title": "help",
                    "kind": "startup",
                    "criterion_indices": [],
                    "requires_model": False,
                    "steps": [{"argv": ["--help"], "assertions": [
                        {"kind": "exit_code", "expected": "0", "basis": "ok"},
                        {"kind": "stdout_contains", "expected": "usage", "basis": "help"},
                    ]}],
                },
                {
                    "case_id": "ingest_and_triage",
                    "title": "ingest then triage",
                    "kind": "behavior",
                    "criterion_indices": [1],
                    "requires_model": False,
                    "steps": [
                        {
                            "argv": ["ingest", "{fixtures}/tickets.json", "--workspace", "{scratch}/ws_json"],
                            "assertions": [
                                {"kind": "exit_code", "expected": "0", "basis": "ok"},
                                {"kind": "stdout_contains", "expected": "c", "basis": "loaded"},
                            ],
                        },
                        {
                            "argv": ["triage", "--workspace", "{scratch}/ws_json"],
                            "assertions": [
                                {"kind": "exit_code", "expected": "0", "basis": "ok"},
                                {"kind": "stdout_contains", "expected": "r", "basis": "classified"},
                            ],
                        },
                    ],
                },
            ],
        },
    }))
    # Workspace dirs must not be treated as unread artifacts.
    # Weak c/r can be rewritten from fixture evidence (TICKET001 / 退款).
    issues = acceptance_feasibility_issues(plan)
    assert not any("ws_json" in item for item in issues)
    assert any("weak placeholder" in item and ("TICKET001" in item or "退款" in item) for item in issues)


def test_passed_acceptance_is_required_before_export(monkeypatch, tmp_path):
    service, key, events = run_build(monkeypatch, tmp_path)
    assert events == ["plan", "review", "generate", "repair", "acceptance"]
    assert service.status(key)["status"] == "completed"
    report = service.report(key)
    assert report["acceptance_report"]["passed"] is True
    saved = service._checkpoint_store.load(key)
    assert saved["acceptance_plan"] == report["acceptance_plan"]
    assert saved["acceptance_report"] == report["acceptance_report"]
    assert saved["acceptance_gate"]["passed"] is True
    assert saved["acceptance_gate"]["plan_review_valid"] is True
    assert saved["acceptance_plan_review"] == report["acceptance_plan_review"]
    assert saved["files"] == REPAIRED
    assert saved["completed"] is True
    with ZipFile(BytesIO(service.download(key))) as archive:
        assert archive.read("main.py").decode() == REPAIRED["main.py"]


@pytest.mark.parametrize("outcome,bad_binding", [("failed", False), ("blocked", False), ("inconclusive", False), ("passed", True)])
def test_unverified_acceptance_blocks_delivery(monkeypatch, tmp_path, outcome, bad_binding):
    service, key, events = run_build(monkeypatch, tmp_path, outcome=outcome, bad_binding=bad_binding)
    assert events[-1] == "acceptance"
    assert service.status(key)["status"] == "failed"
    assert service.status(key)["stage"] == "acceptance"
    assert service.download(key) is None
    saved = service._checkpoint_store.load(key)
    assert saved["acceptance_report"]["status"] == outcome
    assert saved["acceptance_gate"]["passed"] is False
    assert not saved.get("completed")
    assert saved["files"] == REPAIRED


def test_implementation_only_plan_change_preserves_oracles(monkeypatch, tmp_path):
    service, key, _ = run_build(monkeypatch, tmp_path, changed={"description": "Updated implementation detail"})
    assert service.status(key)["status"] == "completed"


def test_changed_criteria_cannot_weaken_oracles(monkeypatch, tmp_path):
    service, key, events = run_build(monkeypatch, tmp_path, changed={"acceptance_criteria": ["Any output is fine."]})
    assert events == ["plan", "review", "generate", "repair"]
    assert service.status(key)["stage"] == "acceptance"
    assert service.download(key) is None
    assert "acceptance_report" not in service.report(key)


def test_pytest_failure_skips_acceptance(monkeypatch, tmp_path):
    service, key, events = run_build(monkeypatch, tmp_path, tests_pass=False)
    assert events == ["plan", "review", "generate", "repair"]
    assert service.status(key)["stage"] == "testing_and_repair"
    assert service.download(key) is None


def test_acceptance_planning_failure_prevents_generation(monkeypatch, tmp_path):
    service, key, events = run_build(monkeypatch, tmp_path, planning_error=True)
    assert events == ["plan"]
    assert service.status(key)["stage"] == "acceptance_planning"
    assert service.download(key) is None
    assert "acceptance_report" not in service._checkpoint_store.load(key)


def test_business_repair_production_gate_exports_only_retested_files(monkeypatch, tmp_path):
    service, key, events = run_build(monkeypatch, tmp_path, business_repair=True)
    assert events == ["plan", "review", "generate", "repair", "acceptance", "business_fix", "retest", "acceptance"]
    assert service.status(key)["status"] == "completed"
    saved = service._checkpoint_store.load(key)
    assert saved["files"] == REPAIRED
    assert saved["acceptance_report"]["project_digest"] == fingerprint(REPAIRED)
    assert saved["runtime_test_report"]["passed"] is True
    assert saved["acceptance_repair_history"][0]["outcome"] == "retested"
    with ZipFile(BytesIO(service.download(key))) as archive:
        assert archive.read("main.py").decode() == REPAIRED["main.py"]


def test_partial_pass_report_cannot_release(monkeypatch, tmp_path):
    service, key, _ = run_build(monkeypatch, tmp_path, missing_assertion=True)
    assert service.status(key)["status"] == "failed"
    assert service.download(key) is None
    assert not service.report(key)["acceptance_gate"]["evidence_complete"]


@pytest.mark.parametrize("kwargs,status", [
    ({"review_outcome": "fail"}, "rejected"),
    ({"review_outcome": "uncertain"}, "rejected"),
    ({"review_invalid": True}, "blocked"),
    ({"review_error": True}, "blocked"),
])
def test_unapproved_plan_cannot_start_generation(monkeypatch, tmp_path, kwargs, status):
    service, key, events = run_build(monkeypatch, tmp_path, **kwargs)
    # Rejected/uncertain reviews may consume the 3-revision repair budget
    # (plan/review repeated); hard blocks can fail on the first review.
    assert events[0] == "plan"
    assert "review" in events
    assert "generate" not in events
    assert service.status(key)["stage"] == "acceptance_review"
    assert service.status(key)["status"] == "failed"
    assert service.download(key) is None
    saved = service._checkpoint_store.load(key)
    assert saved["acceptance_plan_review"]["status"] == status
    assert "acceptance_report" not in saved


def frozen_checkpoint(monkeypatch, tmp_path):
    service, key, _ = run_build(monkeypatch, tmp_path, tests_pass=False)
    payload = service._checkpoint_store.load(key)
    assert payload["acceptance_plan_review"]["status"] == "passed"
    return payload


def test_resume_reuses_exact_oracles_and_review_and_reruns_execution(monkeypatch, tmp_path):
    payload = frozen_checkpoint(monkeypatch, tmp_path)
    payload.update(acceptance_gate={"passed": True}, acceptance_report={"passed": True},
                   acceptance_repair_history=[{"stale": True}], completed=True)
    service, key, events = run_build(monkeypatch, tmp_path, resume_fields=payload)
    assert events == ["generate", "repair", "acceptance"]
    assert service.status(key)["status"] == "completed"
    saved = service._checkpoint_store.load(key)
    assert saved["acceptance_plan"] == payload["acceptance_plan"]
    assert saved["acceptance_plan_review"] == payload["acceptance_plan_review"]
    assert saved["acceptance_report"] != payload["acceptance_report"]
    assert saved["acceptance_repair_history"] == []


def test_resume_rebinds_engineering_changes_without_new_model_review(monkeypatch, tmp_path):
    from backend.app.agents.generator.acceptance_plan_reviewer import oracle_digest
    from backend.app.schemas.acceptance_plan import AcceptancePlan
    import json

    payload = frozen_checkpoint(monkeypatch, tmp_path)
    original_digest = payload["acceptance_plan"]["project_plan_digest"]
    payload["project_plan"]["description"] = "Refined engineering description."
    service, key, events = run_build(monkeypatch, tmp_path, resume_fields=payload)
    assert events == ["generate", "repair", "acceptance"]
    assert service.status(key)["status"] == "completed"
    saved = service._checkpoint_store.load(key)
    assert saved["acceptance_plan"]["project_plan_digest"] != original_digest
    old_plan = AcceptancePlan.model_validate_json(json.dumps(payload["acceptance_plan"]))
    new_plan = AcceptancePlan.model_validate_json(json.dumps(saved["acceptance_plan"]))
    assert oracle_digest(old_plan) == oracle_digest(new_plan)
    assert saved["acceptance_plan_review"] == payload["acceptance_plan_review"]


def test_preflight_failure_clears_results_but_keeps_frozen_contract(monkeypatch, tmp_path):
    payload = frozen_checkpoint(monkeypatch, tmp_path)
    payload.update(acceptance_gate={"passed": True}, acceptance_report={"passed": True})
    service, key, events = run_build(monkeypatch, tmp_path, resume_fields=payload, preflight_error=True)
    assert events == []
    assert service.status(key)["stage"] == "preflight"
    saved = service._checkpoint_store.load(key)
    assert saved["acceptance_plan"] == payload["acceptance_plan"]
    assert saved["acceptance_plan_review"] == payload["acceptance_plan_review"]
    for field in ("acceptance_gate", "acceptance_report", "runtime_test_report"):
        assert field not in saved


@pytest.mark.parametrize(
    "change",
    ["request", "criteria", "entrypoint", "malformed", "oracle", "missing_plan"],
)
def test_resume_rejects_incompatible_or_unreviewed_contract(monkeypatch, tmp_path, change):
    payload = frozen_checkpoint(monkeypatch, tmp_path)
    if change == "request":
        payload["acceptance_plan"]["request_digest"] = "0" * 64
    elif change == "criteria":
        payload["project_plan"]["acceptance_criteria"] = ["Different requirement."]
    elif change == "entrypoint":
        payload["acceptance_plan"]["entrypoint"] = "other.py"
    elif change == "malformed":
        payload["acceptance_plan"] = {"invalid": True}
    elif change == "oracle":
        payload["acceptance_plan"]["draft"]["cases"][1]["steps"][0]["assertions"][1]["expected"] = "999"
    else:
        del payload["acceptance_plan"]
    service, key, events = run_build(monkeypatch, tmp_path, resume_fields=payload)
    assert events == []
    assert service.status(key)["status"] == "failed"
    assert service.download(key) is None
    assert "acceptance_gate" not in service._checkpoint_store.load(key)


def test_resume_rereviews_when_acceptance_review_missing_but_plan_frozen(
    monkeypatch, tmp_path
):
    """Missing review + files should re-review the frozen plan, not hard-block."""
    payload = frozen_checkpoint(monkeypatch, tmp_path)
    del payload["acceptance_plan_review"]
    assert payload.get("files")
    service, key, events = run_build(monkeypatch, tmp_path, resume_fields=payload)
    assert "review" in events
    assert service.status(key)["status"] == "completed"
    assert service.report(key)["acceptance_plan_review"]["status"] == "passed"


def test_resume_reviews_existing_draft_before_implementation(monkeypatch, tmp_path):
    payload = frozen_checkpoint(monkeypatch, tmp_path)
    payload.pop("files")
    payload.pop("acceptance_plan_review")
    service, key, events = run_build(monkeypatch, tmp_path, resume_fields=payload)
    assert events == ["review", "generate", "repair", "acceptance"]
    assert service.status(key)["status"] == "completed"
    assert service.report(key)["acceptance_plan"] == payload["acceptance_plan"]


def test_resume_rereviews_after_rejected_review_with_implementation(monkeypatch, tmp_path):
    """Stale rejected review + files must re-review, not hard-block resume."""
    payload = frozen_checkpoint(monkeypatch, tmp_path)
    payload["acceptance_plan_review"] = {
        **payload["acceptance_plan_review"],
        "status": "rejected",
    }
    assert payload.get("files")
    service, key, events = run_build(monkeypatch, tmp_path, resume_fields=payload)
    assert "review" in events
    assert "generate" in events
    assert service.status(key)["status"] == "completed"
    assert service.report(key)["acceptance_plan_review"]["status"] == "passed"
