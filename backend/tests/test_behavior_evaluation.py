from types import SimpleNamespace
import json

from backend.app.schemas.acceptance_plan import AcceptanceAssertion
from backend.app.schemas.acceptance_report import AcceptanceStatus
from backend.app.sandbox.execution_evidence import ExecutionEvidence
from backend.app.sandbox.behavior_evaluator import BehaviorEvaluator
from backend.app.sandbox.semantic_evaluator import SemanticEvaluator
from backend.app.sandbox.acceptance_failure_classifier import (
    AcceptanceFailureClassifier,
    FailureCategory,
)


def execution(stdout="", stderr="", *, stdout_truncated=False, stderr_truncated=False):
    return SimpleNamespace(
        command=("python", "-m", "demo"),
        exit_code=0,
        timed_out=False,
        elapsed_seconds=0.12,
        stdout=stdout,
        stderr=stderr,
        stdout_truncated=stdout_truncated,
        stderr_truncated=stderr_truncated,
    )


def semantic_assertion():
    # SemanticEvaluator still accepts assertion-shaped objects for advisory
    # judging, but release AcceptanceAssertion schemas no longer allow kind=semantic.
    return SimpleNamespace(
        kind="semantic",
        basis="The report must identify the root cause.",
        expected="A report with a supported root cause.",
    )


def test_execution_evidence_hashes_and_redacts_preview():
    evidence = ExecutionEvidence.from_execution(
        execution(stdout='{"api_key":"secret-value","ok":true}')
    )
    payload = evidence.to_payload()
    assert len(payload["stdout"]["sha256"]) == 64
    assert "secret-value" not in payload["stdout"]["preview"]
    assert payload["stdout"]["captured_bytes"] > 0
    assert "stdout" in evidence.available_refs()


def test_behavior_observation_extracts_common_json_fields():
    observed = BehaviorEvaluator.observe(json.dumps({
        "tool_calls": [{"tool": "metrics", "arguments": {"window": "24h"}}],
        "tool_results": [{"tool": "metrics", "result": {"count": 4}}],
        "final_report": {"summary": "healthy"},
        "evidence_refs": ["metrics.json"],
    }))
    assert observed.status == "observed"
    assert observed.tool_calls[0]["tool"] == "metrics"
    assert observed.tool_results[0]["tool"] == "metrics"
    assert observed.final_report_present
    assert observed.evidence_refs == ("metrics.json",)


def test_behavior_observation_does_not_infer_non_json_output():
    observed = BehaviorEvaluator.observe("done")
    assert observed.status == "unavailable"
    assert observed.tool_calls == ()


class FakeGateway:
    timeout = 5

    def __init__(self, content):
        self.content = content
        self.calls = 0

    def handle(self, frame, *, deadline):
        self.calls += 1
        request = json.loads(frame)
        assert request["path"] == "/api/chat"
        return {
            "status": 200,
            "body": {
                "message": {"content": self.content}
            },
        }


def test_semantic_evaluator_requires_cited_evidence():
    gateway = FakeGateway(json.dumps({
        "verdict": "passed",
        "rationale": "The output explicitly identifies the root cause.",
        "evidence_refs": [{"ref": "stdout", "quote": "disk capacity"}],
        "confidence": 0.91,
    }))
    evidence = ExecutionEvidence.from_execution(
        execution(stdout='{"root_cause":"disk capacity"}')
    )
    result = SemanticEvaluator().evaluate(
        semantic_assertion(), evidence, gateway=gateway
    )
    assert result.status == AcceptanceStatus.INCONCLUSIVE
    assert "Advisory semantic verdict (passed)" in result.message
    assert gateway.calls == 1


def test_semantic_evaluator_rejects_uncited_verdict():
    gateway = FakeGateway(json.dumps({
        "verdict": "passed",
        "rationale": "Looks correct.",
        "evidence_refs": ["invented"],
        "confidence": 0.99,
    }))
    evidence = ExecutionEvidence.from_execution(execution(stdout="some output"))
    result = SemanticEvaluator().evaluate(
        semantic_assertion(), evidence, gateway=gateway
    )
    assert result.status == AcceptanceStatus.INCONCLUSIVE


def test_semantic_evaluator_fails_closed_when_truncated():
    gateway = FakeGateway("{}")
    evidence = ExecutionEvidence.from_execution(
        execution(stdout="partial", stdout_truncated=True)
    )
    result = SemanticEvaluator().evaluate(
        semantic_assertion(), evidence, gateway=gateway
    )
    assert result.status == AcceptanceStatus.INCONCLUSIVE
    assert gateway.calls == 0


def test_failure_classifier_distinguishes_failure_domains():
    classify = AcceptanceFailureClassifier.classify
    assert classify(status="failed") == FailureCategory.BUSINESS_FAILURE
    assert classify(
        status="blocked",
        blocked_reason="Real model gateway unavailable.",
    ) == FailureCategory.MODEL_FAILURE
    assert classify(
        status="blocked",
        diagnostics={"stage": "dependency_preparation"},
    ) == FailureCategory.INFRASTRUCTURE_FAILURE
    assert classify(status="inconclusive") == FailureCategory.INSUFFICIENT_EVIDENCE


def test_preview_limit_is_not_capture_loss():
    evidence = ExecutionEvidence.from_execution(execution(stdout="x" * 5000))
    assert not evidence.stdout.truncated
    assert evidence.stdout.preview_truncated
    assert len(evidence.stdout.content) == 5000


def test_count_protocol_is_not_invalid():
    observed = BehaviorEvaluator.observe(json.dumps({"tool_calls": 1, "trace": [{"tool": "lookup"}]}))
    assert observed.status == "observed"
    assert observed.tool_calls[0]["tool"] == "lookup"


def test_source_review_cannot_use_runtime_error():
    assertion = SimpleNamespace(kind="semantic", basis="源码审查", expected="审查 pyproject.toml")
    gateway = FakeGateway("{}")
    result = SemanticEvaluator().evaluate(assertion, ExecutionEvidence.from_execution(execution(stderr="missing data")), gateway=gateway)
    assert result.status == AcceptanceStatus.INCONCLUSIVE
    assert gateway.calls == 0


def test_release_assertion_schema_rejects_semantic_kind():
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        AcceptanceAssertion(
            kind="semantic",
            basis="The report must identify the root cause.",
            expected="A report with a supported root cause.",
        )


def test_fabricated_quote_rejected():
    gateway = FakeGateway(json.dumps({"verdict": "failed", "rationale": "wrong", "evidence_refs": [{"ref": "stdout", "quote": "invented"}], "confidence": 1}))
    result = SemanticEvaluator().evaluate(semantic_assertion(), ExecutionEvidence.from_execution(execution(stdout="actual")), gateway=gateway)
    assert result.status == AcceptanceStatus.INCONCLUSIVE
    assert "invalid evidence verdict" in result.message
