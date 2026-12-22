"""Regression coverage for delivery-hardening: objective acceptance + dual gateway + errors."""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from backend.app.agents.generator.acceptance_repair_controller import (
    protocol_client_repair_evidence,
)
from backend.app.agents.generator.checkpoint import fingerprint
from backend.app.schemas.acceptance_plan import AcceptanceAssertion, AcceptancePlan
from backend.app.schemas.acceptance_report import (
    AcceptanceCaseResult,
    AcceptanceReport,
    AcceptanceStatus,
    AcceptanceStepResult,
    AssertionResult,
)
from backend.app.services.agent_build_v2_service import (
    AcceptanceGateError,
    _public_failure_message,
)


def test_objective_assertion_kinds_only():
    with pytest.raises(ValidationError):
        AcceptanceAssertion(
            kind="semantic",
            basis="advisory rubric",
            expected="must not be accepted",
        )
    assertion = AcceptanceAssertion(
        kind="stdout_contains",
        basis="CLI prints usage",
        expected="usage",
    )
    assert assertion.kind == "stdout_contains"


def test_public_failure_message_surfaces_backend_errors():
    from backend.app.llm.base import LLMResponseError

    assert _public_failure_message(LLMResponseError("x finish_reason=length y")) == (
        "Model JSON output was truncated."
    )
    assert "Independent" in _public_failure_message(
        AcceptanceGateError("Independent acceptance did not pass.")
    )


def test_protocol_client_repair_evidence_for_zero_call_403():
    import json

    plan = AcceptancePlan.model_validate_json(
        json.dumps(
            {
                "project_name": "demo_agent",
                "entrypoint": "main.py",
                "request_digest": "a" * 64,
                "project_plan_digest": "b" * 64,
                "criteria": ["Answer a question via the model."],
                "draft": {
                    "launch": "script",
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
                            "case_id": "ask",
                            "title": "ask",
                            "kind": "behavior",
                            "criterion_indices": [1],
                            "requires_model": True,
                            "steps": [
                                {
                                    "argv": ["--task", "hi"],
                                    "assertions": [
                                        {"kind": "exit_code", "expected": "0", "basis": "ok"},
                                        {
                                            "kind": "stdout_contains",
                                            "expected": "report",
                                            "basis": "output",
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
    files = {"main.py": "print('hi')\n"}
    blocked = AcceptanceStepResult(
        1,
        (),
        0.2,
        "Model gateway failed or no model interaction observed.",
        {
            "exit_code": 2,
            "timed_out": False,
            "stdout_truncated": False,
            "stderr_truncated": False,
            "model_gateway": {
                "events": [{"status": 403, "model_calls": 0}],
                "model_calls": 0,
                "relay_error": None,
            },
            "evidence": {
                "exit_code": 2,
                "timed_out": False,
                "stdout": {"preview": "", "truncated": False},
                "stderr": {
                    "preview": "Model provider returned HTTP 403.",
                    "truncated": False,
                },
            },
        },
    )
    cases = (
        AcceptanceCaseResult(
            "startup",
            "help",
            (
                AcceptanceStepResult(
                    1,
                    (
                        AssertionResult(
                            "exit_code", AcceptanceStatus.PASSED, "ok", expected="0"
                        ),
                        AssertionResult(
                            "stdout_contains",
                            AcceptanceStatus.PASSED,
                            "ok",
                            expected="usage",
                        ),
                    ),
                ),
            ),
            1,
        ),
        AcceptanceCaseResult("ask", "ask", (blocked,), 1),
    )
    report = AcceptanceReport(
        plan.project_name,
        fingerprint(plan.model_dump(mode="json")),
        fingerprint(files),
        ("startup", "ask"),
        cases,
        failure_classification="model_failure",
    )
    evidence = protocol_client_repair_evidence(plan, files, report)
    assert evidence
    assert evidence[0]["kind"] == "model_client_protocol"
    assert "chat/completions" in evidence[0]["expected"]


def test_protocol_client_repair_evidence_for_zero_call_no_interaction():
    """Harness 'no model interaction' with zero calls is repairable wiring."""
    import json

    plan = AcceptancePlan.model_validate_json(
        json.dumps(
            {
                "project_name": "demo_agent",
                "entrypoint": "main.py",
                "request_digest": "a" * 64,
                "project_plan_digest": "b" * 64,
                "criteria": ["Answer a question via the model."],
                "draft": {
                    "launch": "script",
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
                            "case_id": "ask",
                            "title": "ask",
                            "kind": "behavior",
                            "criterion_indices": [1],
                            "requires_model": True,
                            "steps": [
                                {
                                    "argv": ["--task", "hi"],
                                    "assertions": [
                                        {"kind": "exit_code", "expected": "0", "basis": "ok"},
                                        {
                                            "kind": "stdout_contains",
                                            "expected": "report",
                                            "basis": "output",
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
    files = {"main.py": "print('offline without model')\n"}
    blocked = AcceptanceStepResult(
        1,
        (),
        0.2,
        "Model gateway failed or no model interaction observed.",
        {
            "exit_code": 0,
            "timed_out": False,
            "stdout_truncated": False,
            "stderr_truncated": False,
            "model_gateway": {
                "events": [],
                "model_calls": 0,
                "relay_error": None,
            },
            "evidence": {
                "exit_code": 0,
                "timed_out": False,
                "stdout": {"preview": "offline without model", "truncated": False},
                "stderr": {"preview": "", "truncated": False},
            },
        },
    )
    cases = (
        AcceptanceCaseResult(
            "startup",
            "help",
            (
                AcceptanceStepResult(
                    1,
                    (
                        AssertionResult(
                            "exit_code", AcceptanceStatus.PASSED, "ok", expected="0"
                        ),
                        AssertionResult(
                            "stdout_contains",
                            AcceptanceStatus.PASSED,
                            "ok",
                            expected="usage",
                        ),
                    ),
                ),
            ),
            1,
        ),
        AcceptanceCaseResult("ask", "ask", (blocked,), 1),
    )
    report = AcceptanceReport(
        plan.project_name,
        fingerprint(plan.model_dump(mode="json")),
        fingerprint(files),
        ("startup", "ask"),
        cases,
        failure_classification="model_failure",
    )
    evidence = protocol_client_repair_evidence(plan, files, report)
    assert evidence
    assert evidence[0]["kind"] == "model_client_protocol"
    assert "127.0.0.1:11434" in evidence[0]["expected"]
    assert "OLLAMA_HOST" in evidence[0]["expected"]


def test_acceptance_bootstrap_injects_gateway_env_when_model_enabled():
    from backend.app.sandbox.acceptance_executor import _BOOTSTRAP

    assert "OLLAMA_HOST" in _BOOTSTRAP
    assert "OPENAI_BASE_URL" in _BOOTSTRAP
    assert "AGENT_BASE_URL" in _BOOTSTRAP
    assert "127.0.0.1:11434" in _BOOTSTRAP
    assert "if model_enabled:" in _BOOTSTRAP
    assert "EMBEDDING_MODEL" in _BOOTSTRAP
    assert "nomic-embed-text" in _BOOTSTRAP


def test_acceptance_bootstrap_injects_scratch_vector_store_when_persist_scratch():
    """Cross-step RAG must not use private /tmp — harness pins /scratch."""
    from backend.app.sandbox.acceptance_executor import _BOOTSTRAP

    assert "persist_scratch" in _BOOTSTRAP
    assert 'VECTOR_STORE_PATH' in _BOOTSTRAP
    assert "/scratch/agentforge_vector_store.json" in _BOOTSTRAP
    assert "AGENT_VECTOR_STORE_PATH" in _BOOTSTRAP
