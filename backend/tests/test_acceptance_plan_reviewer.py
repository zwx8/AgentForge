"""Review completeness and immutable-oracle binding, with scripted responses."""
import json
from copy import deepcopy
from unittest.mock import Mock

import pytest

from backend.app.agents.generator.acceptance_planning_service import AcceptancePlanningService
from backend.app.agents.generator.acceptance_plan_reviewer import (
    AcceptancePlanReviewer, AcceptanceReviewError, review_matches,
)
from backend.app.schemas.acceptance_plan import AcceptancePlan
from backend.app.schemas.project_plan import ProjectPlan
from backend.tests.test_agent_build_v2_acceptance import REQUEST, draft, project


def inputs():
    plan = project()
    acceptance = AcceptancePlanningService(Mock(chat_json=Mock(return_value=draft()))).generate(
        request=REQUEST, project_plan=plan)
    return dict(request=REQUEST, project_plan=plan, acceptance_plan=acceptance)


def response():
    return {"request_coverage": "pass", "request_reason": "CLI doubles the input",
            "criteria": [{"criterion_index": 1, "verdict": "pass", "reason": "3 * 2 = 6"}],
            "cases": [{"case_id": name, "verdict": "pass", "reason": "Fixture verdict"}
                      for name in ("startup", "double")]}


def test_review_is_fresh_bounded_call_with_original_request_and_full_draft():
    kwargs = inputs()
    client = Mock(chat_json=Mock(return_value=response()))
    report = AcceptancePlanReviewer(client).review(**kwargs)
    assert report["status"] == "passed"
    assert review_matches(report, kwargs["acceptance_plan"])
    client.chat_json.assert_called_once()
    args, options = client.chat_json.call_args
    context = json.loads(args[0][1]["content"])
    assert context["user_request"] == REQUEST
    assert context["acceptance_plan"] == kwargs["acceptance_plan"].model_dump(mode="json")
    assert options["temperature"] == 0.0
    assert options["max_tokens"] == 8192
    assert "json_schema" in options


@pytest.mark.parametrize("field,verdict", [("criterion", "fail"), ("case", "uncertain"), ("request", "fail")])
def test_any_negative_or_uncertain_verdict_rejects(field, verdict):
    data = response()
    if field == "request":
        data["request_coverage"] = verdict
    else:
        data["criteria" if field == "criterion" else "cases"][0]["verdict"] = verdict
    kwargs = inputs()
    report = AcceptancePlanReviewer(Mock(chat_json=Mock(return_value=data))).review(**kwargs)
    assert report["status"] == "rejected"
    assert not review_matches(report, kwargs["acceptance_plan"])


@pytest.mark.parametrize("mutation", ["duplicate", "unknown", "missing", "extra", "blank", "boolean_index"])
def test_invalid_review_cannot_approve(mutation):
    data = response()
    if mutation == "duplicate":
        data["cases"][1] = deepcopy(data["cases"][0])
    elif mutation == "unknown":
        data["cases"][1]["case_id"] = "other"
    elif mutation == "missing":
        data["cases"].pop()
    elif mutation == "extra":
        data["passed"] = True
    elif mutation == "blank":
        data["request_reason"] = " "
    else:
        data["criteria"][0]["criterion_index"] = True
    with pytest.raises(AcceptanceReviewError, match="invalid or incomplete"):
        AcceptancePlanReviewer(Mock(chat_json=Mock(return_value=data))).review(**inputs())


def test_mismatched_request_is_rejected_before_model_call():
    client = Mock()
    kwargs = inputs()
    kwargs["request"] += " Also preserve the sign."
    with pytest.raises(AcceptanceReviewError, match="not bound"):
        AcceptancePlanReviewer(client).review(**kwargs)
    client.chat_json.assert_not_called()


def test_review_binding_preserves_only_unchanged_oracles():
    kwargs = inputs()
    original = kwargs["acceptance_plan"]
    report = AcceptancePlanReviewer(Mock(chat_json=Mock(return_value=response()))).review(**kwargs)
    changed = original.model_dump(mode="json")
    changed["project_plan_digest"] = "f" * 64
    rebound = AcceptancePlan.model_validate_json(json.dumps(changed))
    assert review_matches(report, rebound)
    changed["draft"]["cases"][1]["steps"][0]["assertions"][1]["expected"] = "5"
    modified = AcceptancePlan.model_validate_json(json.dumps(changed))
    assert not review_matches(report, modified)
    report["review"]["cases"].pop()
    assert not review_matches(report, original)


def test_review_context_limit_prevents_model_call(monkeypatch):
    from backend.app.agents.generator import acceptance_plan_reviewer as module
    monkeypatch.setattr(module, "MAX_CONTEXT_BYTES", 10)
    client = Mock()
    with pytest.raises(AcceptanceReviewError, match="context exceeds"):
        AcceptancePlanReviewer(client).review(**inputs())
    client.chat_json.assert_not_called()


def test_overlong_reason_fields_are_clipped_before_validation():
    from backend.app.agents.generator.acceptance_plan_reviewer import MAX_REASON_CHARS

    data = response()
    data["request_reason"] = "x" * (MAX_REASON_CHARS + 200)
    data["criteria"][0]["reason"] = "y" * (MAX_REASON_CHARS + 50)
    data["cases"][0]["reason"] = "z" * (MAX_REASON_CHARS + 10)
    kwargs = inputs()
    report = AcceptancePlanReviewer(Mock(chat_json=Mock(return_value=data))).review(**kwargs)
    assert report["status"] == "passed"
    review = report["review"]
    assert len(review["request_reason"]) == MAX_REASON_CHARS
    assert review["request_reason"].endswith("…")
    assert len(review["criteria"][0]["reason"]) == MAX_REASON_CHARS
    assert len(review["cases"][0]["reason"]) == MAX_REASON_CHARS


def test_review_payload_includes_platform_mock_policy():
    kwargs = inputs()
    client = Mock(chat_json=Mock(return_value=response()))
    AcceptancePlanReviewer(client).review(**kwargs)
    context = json.loads(client.chat_json.call_args.args[0][1]["content"])
    policy = context["platform_mock_policy"]
    assert "requires_model_means" in policy
    assert "gateway_mock_case_ids" in policy
    assert isinstance(policy["mockable_llm_required"], bool)


def test_reconcile_flips_request_coverage_when_only_platform_false_positives():
    from backend.app.agents.generator.acceptance_plan_reviewer import (
        AcceptanceReviewResponse,
        CaseReview,
        CriterionReview,
        reconcile_platform_mockability,
    )
    from backend.app.agents.generator.checkpoint import fingerprint
    from backend.app.schemas.acceptance_plan import AcceptanceDraft

    request = (
        "提供 10–20 条真实感示例票据。"
        "说明：回复草稿需要人工确认后发送，不要实现 approve/token 审批导出流程。"
        "LLM calls must be mockable."
    )
    plan = ProjectPlan.model_validate(
        {
            "project_name": "demo",
            "description": "Demo",
            "architecture_summary": "CLI",
            "entrypoint": "main.py",
            "files": [
                {
                    "path": "main.py",
                    "kind": "source",
                    "purpose": "CLI",
                    "implementation_requirements": ["Ingest samples."],
                }
            ],
            "dependencies": [],
            "acceptance_criteria": ["Ingest sample tickets."],
        }
    )
    tickets = [{"ticket_id": f"T{i:03d}", "subject": "x"} for i in range(1, 12)]
    draft = AcceptanceDraft.model_validate_json(
        json.dumps(
            {
                "launch": "module",
                "fixtures": [
                    {
                        "path": "tickets.json",
                        "content": json.dumps(tickets, ensure_ascii=False) + "\n",
                    }
                ],
                "cases": [
                    {
                        "case_id": "help",
                        "title": "Help",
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
                        "case_id": "ingest",
                        "title": "Ingest",
                        "kind": "behavior",
                        "criterion_indices": [1],
                        "requires_model": False,
                        "steps": [
                            {
                                "argv": ["ingest", "{fixtures}/tickets.json"],
                                "assertions": [
                                    {"kind": "exit_code", "expected": "0", "basis": "ok"},
                                    {
                                        "kind": "stdout_contains",
                                        "expected": "11",
                                        "basis": "count",
                                    },
                                ],
                            }
                        ],
                    },
                ],
            },
            ensure_ascii=False,
        )
    )
    acceptance = AcceptancePlan(
        project_name=plan.project_name,
        entrypoint=plan.entrypoint,
        request_digest=fingerprint(request),
        project_plan_digest=fingerprint(plan.model_dump(mode="json")),
        criteria=tuple(plan.acceptance_criteria),
        draft=draft,
    )
    review = AcceptanceReviewResponse(
        request_coverage="fail",
        request_reason=(
            "(1) 10–20 sample tickets (fixtures only provide 5); "
            "(2) no approve/token export flow; "
            "(3) minimal dependencies / no AgentForge dependency."
        ),
        criteria=(
            CriterionReview(
                criterion_index=1, verdict="pass", reason="Ingest covered."
            ),
        ),
        cases=(
            CaseReview(case_id="help", verdict="pass", reason="Startup help."),
            CaseReview(case_id="ingest", verdict="pass", reason="Ingest ok."),
        ),
    )
    fixed = reconcile_platform_mockability(
        review,
        request=request,
        project_plan=plan,
        acceptance_plan=acceptance,
    )
    assert fixed.request_coverage == "pass"

    # Real gaps (email/IM) must stay fail-closed.
    keep = AcceptanceReviewResponse(
        request_coverage="fail",
        request_reason=(
            "(1) 10–20 sample tickets ok; (2) no real email/IM or auto-send constraint covered."
        ),
        criteria=review.criteria,
        cases=review.cases,
    )
    assert (
        reconcile_platform_mockability(
            keep,
            request=request,
            project_plan=plan,
            acceptance_plan=acceptance,
        ).request_coverage
        == "fail"
    )


def test_reconcile_flips_criterion_dual_mock_llm_false_positive():
    """Criterion fails that only complain about --mock-llm + requires_model are FPs."""
    from backend.app.agents.generator.acceptance_plan_reviewer import (
        AcceptanceReviewResponse,
        CaseReview,
        CriterionReview,
        reconcile_platform_mockability,
    )
    from backend.app.agents.generator.checkpoint import fingerprint
    from backend.app.schemas.acceptance_plan import AcceptanceDraft

    request = (
        "Build a ticket agent. LLM calls must be mockable. "
        "不要 approve/token 导出。提供 10-20 条示例票据。"
    )
    plan = ProjectPlan.model_validate(
        {
            "project_name": "demo",
            "description": "Demo",
            "architecture_summary": "CLI",
            "entrypoint": "main.py",
            "files": [
                {
                    "path": "main.py",
                    "kind": "source",
                    "purpose": "CLI",
                    "implementation_requirements": ["Draft via local model."],
                }
            ],
            "dependencies": [],
            "acceptance_criteria": ["Draft a reply with mockable LLM."],
        }
    )
    tickets = [{"ticket_id": f"T{i:03d}", "subject": "x"} for i in range(1, 12)]
    draft = AcceptanceDraft.model_validate_json(
        json.dumps(
            {
                "launch": "module",
                "fixtures": [
                    {
                        "path": "tickets.json",
                        "content": json.dumps(tickets, ensure_ascii=False) + "\n",
                    }
                ],
                "cases": [
                    {
                        "case_id": "help",
                        "title": "Help",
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
                        "case_id": "cli_draft_with_mock",
                        "title": "Draft",
                        "kind": "behavior",
                        "criterion_indices": [1],
                        "requires_model": True,
                        "steps": [
                            {
                                "argv": ["draft", "T001"],
                                "assertions": [
                                    {"kind": "exit_code", "expected": "0", "basis": "ok"},
                                    {
                                        "kind": "json_exists",
                                        "pointer": "/draft_content",
                                        "basis": "draft JSON",
                                    },
                                ],
                            }
                        ],
                    },
                ],
            },
            ensure_ascii=False,
        )
    )
    acceptance = AcceptancePlan(
        project_name=plan.project_name,
        entrypoint=plan.entrypoint,
        request_digest=fingerprint(request),
        project_plan_digest=fingerprint(plan.model_dump(mode="json")),
        criteria=tuple(plan.acceptance_criteria),
        draft=draft,
    )
    review = AcceptanceReviewResponse(
        request_coverage="pass",
        request_reason="Core flows covered.",
        criteria=(
            CriterionReview(
                criterion_index=1,
                verdict="fail",
                reason=(
                    "Case cli_draft_with_mock includes --mock-llm in argv. With "
                    "requires_model=true, platform ModelGateway supplies mock; "
                    "app likely doesn't implement --mock-llm, causing argparse error."
                ),
            ),
        ),
        cases=(
            CaseReview(case_id="help", verdict="pass", reason="Startup help."),
            CaseReview(
                case_id="cli_draft_with_mock",
                verdict="fail",
                reason=(
                    "Passes --mock-llm despite requires_model=true (platform "
                    "ModelGateway already mocks)."
                ),
            ),
        ),
    )
    fixed = reconcile_platform_mockability(
        review,
        request=request,
        project_plan=plan,
        acceptance_plan=acceptance,
    )
    assert fixed.criteria[0].verdict == "pass"
    assert fixed.cases[1].verdict == "pass"


def test_reconcile_flips_mockability_only_fail_when_requires_model():
    from backend.app.agents.generator.acceptance_plan_reviewer import (
        AcceptanceReviewResponse,
        CaseReview,
        CriterionReview,
        failed_acceptance_case_ids,
        reconcile_platform_mockability,
    )
    from backend.app.agents.generator.checkpoint import fingerprint
    from backend.app.schemas.acceptance_plan import AcceptanceDraft

    request = "Build an agent. LLM calls must be mockable."
    plan = ProjectPlan.model_validate(
        {
            "project_name": "demo",
            "description": "Demo",
            "architecture_summary": "CLI",
            "entrypoint": "main.py",
            "files": [
                {
                    "path": "main.py",
                    "kind": "source",
                    "purpose": "CLI",
                    "implementation_requirements": ["Draft replies via local model."],
                }
            ],
            "dependencies": [],
            "acceptance_criteria": ["Draft a reply for a ticket via mockable LLM."],
        }
    )
    draft = AcceptanceDraft.model_validate_json(
        json.dumps(
            {
                "launch": "module",
                "fixtures": [{"path": "t.json", "content": '[{"ticket_id":"T001"}]\n'}],
                "cases": [
                    {
                        "case_id": "help",
                        "title": "Help",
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
                        "case_id": "draft_one",
                        "title": "Draft",
                        "kind": "behavior",
                        "criterion_indices": [1],
                        "requires_model": True,
                        "steps": [
                            {
                                "argv": ["draft", "T001"],
                                "assertions": [
                                    {"kind": "exit_code", "expected": "0", "basis": "ok"},
                                    {
                                        "kind": "stdout_contains",
                                        "expected": "T001",
                                        "basis": "echo ticket id",
                                    },
                                ],
                            }
                        ],
                    },
                ],
            },
            ensure_ascii=False,
        )
    )
    acceptance = AcceptancePlan(
        project_name=plan.project_name,
        entrypoint=plan.entrypoint,
        request_digest=fingerprint(request),
        project_plan_digest=fingerprint(plan.model_dump(mode="json")),
        criteria=tuple(plan.acceptance_criteria),
        draft=draft,
    )
    review = AcceptanceReviewResponse(
        request_coverage="pass",
        request_reason="Covers mockable draft.",
        criteria=(
            CriterionReview(
                criterion_index=1,
                verdict="pass",
                reason="Draft case covers criterion 1.",
            ),
        ),
        cases=(
            CaseReview(case_id="help", verdict="pass", reason="Startup help."),
            CaseReview(
                case_id="draft_one",
                verdict="fail",
                reason=(
                    "The case does not mock the Ollama LLM, making it non-deterministic "
                    "and reliant on a live Ollama instance. This violates mockable LLM."
                ),
            ),
        ),
    )
    fixed = reconcile_platform_mockability(
        review,
        request=request,
        project_plan=plan,
        acceptance_plan=acceptance,
    )
    assert fixed.cases[1].verdict == "pass"
    assert "ModelGateway" in fixed.cases[1].reason
    report = {
        "status": "passed",
        "review": fixed.model_dump(mode="json"),
    }
    assert failed_acceptance_case_ids(report) == []

    # Independent oracle flaws must stay fail-closed.
    keep = AcceptanceReviewResponse(
        request_coverage="pass",
        request_reason="ok",
        criteria=review.criteria,
        cases=(
            CaseReview(case_id="help", verdict="pass", reason="Startup help."),
            CaseReview(
                case_id="draft_one",
                verdict="fail",
                reason="stdout_contains expected='ticket' is weak; assert T001.",
            ),
        ),
    )
    assert (
        reconcile_platform_mockability(
            keep,
            request=request,
            project_plan=plan,
            acceptance_plan=acceptance,
        ).cases[1].verdict
        == "fail"
    )


def test_reconcile_dual_run_determinism_with_distinct_json_pointers():
    """Identical argv twice with different json_* targets still evidences determinism."""
    from backend.app.agents.generator.acceptance_plan_reviewer import (
        AcceptanceReviewResponse,
        CaseReview,
        CriterionReview,
        _dual_run_determinism_evidenced,
        reconcile_platform_mockability,
    )
    from backend.app.agents.generator.checkpoint import fingerprint
    from backend.app.schemas.acceptance_plan import AcceptanceDraft

    request = "Boundary priorities must be deterministic."
    plan = ProjectPlan.model_validate(
        {
            "project_name": "demo",
            "description": "Demo",
            "architecture_summary": "CLI",
            "entrypoint": "main.py",
            "files": [
                {
                    "path": "main.py",
                    "kind": "source",
                    "purpose": "CLI",
                    "implementation_requirements": ["Triage tickets."],
                }
            ],
            "dependencies": [],
            "acceptance_criteria": [
                "Priority boundary rules produce P0 and P3, and classification is deterministic."
            ],
        }
    )
    draft = AcceptanceDraft.model_validate_json(
        json.dumps(
            {
                "launch": "script",
                "fixtures": [
                    {
                        "path": "data/boundary_tickets.json",
                        "content": (
                            '[{"ticket_id":"B1","order_amount":600},'
                            '{"ticket_id":"B2","order_amount":30}]'
                        ),
                    }
                ],
                "cases": [
                    {
                        "case_id": "startup_help",
                        "title": "Help",
                        "kind": "startup",
                        "criterion_indices": [],
                        "requires_model": False,
                        "steps": [
                            {
                                "argv": ["--help"],
                                "assertions": [
                                    {
                                        "kind": "exit_code",
                                        "expected": "0",
                                        "basis": "ok",
                                    },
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
                        "case_id": "priority_boundary_and_determinism",
                        "title": (
                            "Priority boundary rules produce P0 and P3, "
                            "and classification is deterministic"
                        ),
                        "kind": "behavior",
                        "criterion_indices": [1],
                        "requires_model": False,
                        "steps": [
                            {
                                "argv": [
                                    "triage",
                                    "{fixtures}/data/boundary_tickets.json",
                                ],
                                "assertions": [
                                    {
                                        "kind": "exit_code",
                                        "expected": "0",
                                        "basis": "ok",
                                    },
                                    {
                                        "kind": "json_equals",
                                        "expected": '"P0"',
                                        "pointer": "/0/priority",
                                        "basis": "high amount refund is P0",
                                    },
                                ],
                            },
                            {
                                "argv": [
                                    "triage",
                                    "{fixtures}/data/boundary_tickets.json",
                                ],
                                "assertions": [
                                    {
                                        "kind": "exit_code",
                                        "expected": "0",
                                        "basis": "ok",
                                    },
                                    {
                                        "kind": "json_equals",
                                        "expected": '"P3"',
                                        "pointer": "/1/priority",
                                        "basis": "low amount other is P3",
                                    },
                                ],
                            },
                        ],
                    },
                ],
            }
        )
    )
    acceptance = AcceptancePlan(
        project_name=plan.project_name,
        entrypoint=plan.entrypoint,
        request_digest=fingerprint(request),
        project_plan_digest=fingerprint(plan.model_dump(mode="json")),
        criteria=tuple(plan.acceptance_criteria),
        draft=draft,
    )
    case = next(
        item
        for item in acceptance.draft.cases
        if item.case_id == "priority_boundary_and_determinism"
    )
    assert _dual_run_determinism_evidenced(case)

    review = AcceptanceReviewResponse(
        request_coverage="pass",
        request_reason="Covered.",
        criteria=(
            CriterionReview(
                criterion_index=1,
                verdict="uncertain",
                reason=(
                    "Case priority_boundary_and_determinism runs triage twice on same "
                    "input but only asserts specific priority values on each run; it "
                    "never compares the two outputs to confirm they are identical, so "
                    "determinism is not actually verified."
                ),
            ),
        ),
        cases=(
            CaseReview(case_id="startup_help", verdict="pass", reason="ok"),
            CaseReview(
                case_id="priority_boundary_and_determinism",
                verdict="uncertain",
                reason=(
                    "Correctly tests P0/P3 boundary rules but does not compare outputs "
                    "of the two triage runs, so the determinism part of the title is "
                    "not actually verified."
                ),
            ),
        ),
    )
    fixed = reconcile_platform_mockability(
        review,
        request=request,
        project_plan=plan,
        acceptance_plan=acceptance,
    )
    assert fixed.cases[1].verdict == "pass"
    assert fixed.criteria[0].verdict == "pass"


def test_reconcile_batch_summary_healed_digit_and_optional_arithmetic():
    """Healed T001 membership + json_exists fields clears over-strict summary fails."""
    from backend.app.agents.generator.acceptance_plan_reviewer import (
        AcceptanceReviewResponse,
        CaseReview,
        CriterionReview,
        _batch_summary_review_false_positive,
        _passed,
        reconcile_platform_mockability,
    )
    from backend.app.agents.generator.checkpoint import fingerprint
    from backend.app.schemas.acceptance_plan import AcceptanceDraft

    request = "Batch summary must expose total, by_category, and p0_tickets."
    plan = ProjectPlan.model_validate(
        {
            "project_name": "demo",
            "description": "Demo",
            "architecture_summary": "CLI",
            "entrypoint": "main.py",
            "files": [
                {
                    "path": "main.py",
                    "kind": "source",
                    "purpose": "CLI",
                    "implementation_requirements": ["Batch summary."],
                }
            ],
            "dependencies": [],
            "acceptance_criteria": [
                "Batch output includes summary.total, by_category, and p0_tickets."
            ],
        }
    )

    def make_acceptance(contains_expected: str):
        draft = AcceptanceDraft.model_validate_json(
            json.dumps(
                {
                    "launch": "script",
                    "fixtures": [
                        {
                            "path": "data/sample_tickets.json",
                            "content": '[{"ticket_id":"T001","order_amount":800}]',
                        }
                    ],
                    "cases": [
                        {
                            "case_id": "startup_help",
                            "title": "Help",
                            "kind": "startup",
                            "criterion_indices": [],
                            "requires_model": False,
                            "steps": [
                                {
                                    "argv": ["--help"],
                                    "assertions": [
                                        {
                                            "kind": "exit_code",
                                            "expected": "0",
                                            "basis": "ok",
                                        },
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
                            "case_id": "batch_summary_structure",
                            "title": "Run batch and verify summary structure",
                            "kind": "behavior",
                            "criterion_indices": [1],
                            "requires_model": False,
                            "steps": [
                                {
                                    "argv": [
                                        "batch",
                                        "{fixtures}/data/sample_tickets.json",
                                    ],
                                    "assertions": [
                                        {
                                            "kind": "exit_code",
                                            "expected": "0",
                                            "basis": "ok",
                                        },
                                        {
                                            "kind": "json_exists",
                                            "expected": None,
                                            "pointer": "/total",
                                            "basis": "summary.total",
                                        },
                                        {
                                            "kind": "json_exists",
                                            "expected": None,
                                            "pointer": "/by_category",
                                            "basis": "summary.by_category",
                                        },
                                        {
                                            "kind": "json_exists",
                                            "expected": None,
                                            "pointer": "/p0_tickets",
                                            "basis": "summary.p0_tickets",
                                        },
                                        {
                                            "kind": "stdout_contains",
                                            "expected": contains_expected,
                                            "basis": (
                                                "T001 is a P0 ticket and should "
                                                "appear in p0_tickets list"
                                            ),
                                        },
                                    ],
                                }
                            ],
                        },
                    ],
                }
            )
        )
        return AcceptancePlan(
            project_name=plan.project_name,
            entrypoint=plan.entrypoint,
            request_digest=fingerprint(request),
            project_plan_digest=fingerprint(plan.model_dump(mode="json")),
            criteria=tuple(plan.acceptance_criteria),
            draft=draft,
        )

    reason = (
        'stdout_contains assertion expects "0" but basis says T001 should appear '
        'in p0_tickets — "0" will not match T001. Also lacks verification that '
        "sum(by_category)==total and that p0_tickets contains only P0 IDs."
    )
    broken = make_acceptance("0")
    healed = make_acceptance("T001")
    broken_case = next(
        item
        for item in broken.draft.cases
        if item.case_id == "batch_summary_structure"
    )
    healed_case = next(
        item
        for item in healed.draft.cases
        if item.case_id == "batch_summary_structure"
    )
    assert not _batch_summary_review_false_positive(broken_case, reason)
    assert _batch_summary_review_false_positive(healed_case, reason)

    review = AcceptanceReviewResponse(
        request_coverage="fail",
        request_reason=(
            "Criteria 1 has a flawed batch summary assertion with expected 0 "
            "and missing sum(by_category)==total checks."
        ),
        criteria=(
            CriterionReview(
                criterion_index=1,
                verdict="fail",
                reason=reason,
            ),
        ),
        cases=(
            CaseReview(case_id="startup_help", verdict="pass", reason="ok"),
            CaseReview(
                case_id="batch_summary_structure",
                verdict="fail",
                reason=reason,
            ),
        ),
    )
    still_blocked = reconcile_platform_mockability(
        review,
        request=request,
        project_plan=plan,
        acceptance_plan=broken,
    )
    assert still_blocked.cases[1].verdict == "fail"
    assert not _passed(still_blocked)

    cleared = reconcile_platform_mockability(
        review,
        request=request,
        project_plan=plan,
        acceptance_plan=healed,
    )
    assert cleared.cases[1].verdict == "pass"
    assert cleared.criteria[0].verdict == "pass"
    assert cleared.request_coverage == "pass"
    assert _passed(cleared)


def test_reconcile_batch_summary_root_vs_nested_pointer_dispute():
    """/total vs /summary/total nesting fights are not release-blocking."""
    from backend.app.agents.generator.acceptance_plan_reviewer import (
        AcceptanceReviewResponse,
        CaseReview,
        CriterionReview,
        _batch_summary_review_false_positive,
        _passed,
        reconcile_platform_mockability,
    )
    from backend.app.agents.generator.checkpoint import fingerprint
    from backend.app.schemas.acceptance_plan import AcceptanceDraft

    request = "Batch summary must expose total, by_category, and p0_tickets."
    plan = ProjectPlan.model_validate(
        {
            "project_name": "demo",
            "description": "Demo",
            "architecture_summary": "CLI",
            "entrypoint": "main.py",
            "files": [
                {
                    "path": "main.py",
                    "kind": "source",
                    "purpose": "CLI",
                    "implementation_requirements": [
                        "Batch prints {results, summary:{total, by_category, p0_tickets}}."
                    ],
                }
            ],
            "dependencies": [],
            "acceptance_criteria": [
                "Batch JSON includes summary.total, summary.by_category, summary.p0_tickets."
            ],
        }
    )
    draft = AcceptanceDraft.model_validate_json(
        json.dumps(
            {
                "launch": "script",
                "fixtures": [
                    {
                        "path": "data/sample_tickets.json",
                        "content": '[{"ticket_id":"T001","order_amount":800}]',
                    }
                ],
                "cases": [
                    {
                        "case_id": "startup_help",
                        "title": "Help",
                        "kind": "startup",
                        "criterion_indices": [],
                        "requires_model": False,
                        "steps": [
                            {
                                "argv": ["--help"],
                                "assertions": [
                                    {
                                        "kind": "exit_code",
                                        "expected": "0",
                                        "basis": "ok",
                                    },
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
                        "case_id": "batch_summary_structure",
                        "title": "Run batch and verify summary structure",
                        "kind": "behavior",
                        "criterion_indices": [1],
                        "requires_model": False,
                        "steps": [
                            {
                                "argv": [
                                    "batch",
                                    "{fixtures}/data/sample_tickets.json",
                                ],
                                "assertions": [
                                    {
                                        "kind": "exit_code",
                                        "expected": "0",
                                        "basis": "ok",
                                    },
                                    {
                                        "kind": "json_exists",
                                        "expected": None,
                                        "pointer": "/total",
                                        "basis": "summary.total",
                                    },
                                    {
                                        "kind": "json_exists",
                                        "expected": None,
                                        "pointer": "/by_category",
                                        "basis": "summary.by_category",
                                    },
                                    {
                                        "kind": "json_exists",
                                        "expected": None,
                                        "pointer": "/p0_tickets",
                                        "basis": "summary.p0_tickets",
                                    },
                                    {
                                        "kind": "stdout_contains",
                                        "expected": "T001",
                                        "basis": "T001 should appear in p0_tickets",
                                    },
                                ],
                            }
                        ],
                    },
                ],
            }
        )
    )
    acceptance = AcceptancePlan(
        project_name=plan.project_name,
        entrypoint=plan.entrypoint,
        request_digest=fingerprint(request),
        project_plan_digest=fingerprint(plan.model_dump(mode="json")),
        criteria=tuple(plan.acceptance_criteria),
        draft=draft,
    )
    reason = (
        "JSON pointers /total, /by_category, /p0_tickets are incorrect. Per project "
        "plan, output is {results, summary:{...}}, so pointers should be "
        "/summary/total, /summary/by_category, /summary/p0_tickets. Assertions will "
        "fail on correct implementation."
    )
    case = next(
        item
        for item in acceptance.draft.cases
        if item.case_id == "batch_summary_structure"
    )
    assert _batch_summary_review_false_positive(case, reason)
    review = AcceptanceReviewResponse(
        request_coverage="fail",
        request_reason=(
            "Case batch_summary_structure uses incorrect JSON pointers (/total) "
            "instead of nested /summary/total paths."
        ),
        criteria=(
            CriterionReview(criterion_index=1, verdict="fail", reason=reason),
        ),
        cases=(
            CaseReview(case_id="startup_help", verdict="pass", reason="ok"),
            CaseReview(
                case_id="batch_summary_structure",
                verdict="fail",
                reason=reason,
            ),
        ),
    )
    fixed = reconcile_platform_mockability(
        review,
        request=request,
        project_plan=plan,
        acceptance_plan=acceptance,
    )
    assert fixed.cases[1].verdict == "pass"
    assert fixed.criteria[0].verdict == "pass"
    assert fixed.request_coverage == "pass"
    assert _passed(fixed)
