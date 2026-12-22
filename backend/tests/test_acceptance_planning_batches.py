"""Regression coverage for bounded multi-batch acceptance planning."""
import json
import logging
from unittest.mock import Mock

import pytest

from backend.app.agents.generator.acceptance_planning_service import (
    AcceptancePlanningError,
    AcceptancePlanningService,
)
from backend.app.llm.base import LLMConnectionError, LLMResponseError
from backend.app.schemas.acceptance_plan import AcceptancePlan
from backend.app.schemas.project_plan import ProjectPlan
from backend.tests.test_acceptance_planning import REQUEST, make_plan, step


def project_with_criteria(count=18):
    payload = make_plan().model_dump(mode="json")
    payload["acceptance_criteria"] = [f"Verify requirement {n}." for n in range(1, count + 1)]
    return ProjectPlan.model_validate(payload)


def batch_from_messages(messages):
    context = json.loads(messages[1]["content"])["context"]
    index = context["batch"]["index"]
    cases = [{"case_id": f"business_{index}", "title": f"Business {index}",
              "kind": "behavior", "criterion_indices": [item["index"] for item in context["criteria"]],
              "requires_model": False, "steps": [step(["--text", "abc"], "ABC")]}]
    if index == 1:
        cases.insert(0, {"case_id": "startup", "title": "Help", "kind": "startup",
                         "criterion_indices": [], "requires_model": False,
                         "steps": [step(["--help"], "usage:")]})
    return {"launch": "script", "fixtures": [{"path": "sample.txt", "content": "abc"}], "cases": cases}


@pytest.mark.parametrize("count, expected_calls", [(5, 2), (18, 5), (30, 8)])
def test_batched_coverage_and_fixture_dedup(count, expected_calls):
    client = Mock()
    client.chat_json.side_effect = lambda messages, **kw: batch_from_messages(messages)
    plan = project_with_criteria(count)
    result = AcceptancePlanningService(client).generate(request=REQUEST, project_plan=plan)
    assert client.chat_json.call_count == expected_calls
    assert len(result.draft.fixtures) == 1
    assert len(result.draft.cases) == expected_calls + 1
    assert {i for c in result.draft.cases for i in c.criterion_indices} == set(range(1, count + 1))
    assert result.status == "draft"
    assert AcceptancePlan.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize("failure", ["truncated", "coverage", "launch", "fixture", "duplicate_id", "timeout"])
def test_only_failed_batch_retried(failure, caplog):
    calls = []
    def respond(messages, **kw):
        payload = json.loads(messages[1]["content"])
        context = payload["context"]
        index = context["batch"]["index"]
        calls.append(index)
        draft = batch_from_messages(messages)
        if index == 2 and calls.count(2) == 1:
            if failure == "truncated":
                raise LLMResponseError("JSON output truncated (finish_reason=length; completion_tokens=8192; max_tokens=8192).")
            if failure == "coverage":
                draft["cases"][0]["criterion_indices"] = [1]
            elif failure == "launch":
                draft["launch"] = "module"
            elif failure == "fixture":
                draft["fixtures"][0]["content"] = "changed"
            elif failure == "duplicate_id":
                draft["cases"][0]["case_id"] = "business_1"
            elif failure == "timeout":
                draft["cases"][0]["steps"] = [dict(step([], "ABC"), timeout_seconds=300)] * 4
        if index == 2 and calls.count(2) == 2:
            assert "validation_feedback" in payload
            assert "business_1" in context["accepted_case_ids"]
            assert context["accepted_fixtures"][0]["content"] == "abc"
            if failure == "truncated":
                assert "finish_reason=length" in payload["validation_feedback"]
        return draft
    client = Mock()
    client.chat_json.side_effect = respond
    with caplog.at_level(logging.INFO):
        result = AcceptancePlanningService(client).generate(request=REQUEST, project_plan=project_with_criteria())
    assert calls == [1, 2, 2, 3, 4, 5]
    assert result.draft.fixtures[0].content == "abc"
    assert "batch 2/5" in caplog.text and "rejected" in caplog.text


def test_exhausted_response_preserves_error_and_cause():
    client = Mock()
    error = LLMResponseError("JSON output truncated (finish_reason=length; completion_tokens=8192; max_tokens=8192).")
    client.chat_json.side_effect = error
    with pytest.raises(AcceptancePlanningError, match="finish_reason=length") as exc:
        AcceptancePlanningService(client).generate(request=REQUEST, project_plan=project_with_criteria())
    assert exc.value.__cause__ is error
    assert client.chat_json.call_count == 2
    assert "batch 1/5" in str(exc.value)


def test_batch_transport_failure_retries_batch_then_aborts():
    calls = []
    def respond(messages, **kw):
        index = json.loads(messages[1]["content"])["context"]["batch"]["index"]
        calls.append(index)
        if index == 2:
            raise LLMConnectionError("offline")
        return batch_from_messages(messages)
    client = Mock()
    client.chat_json.side_effect = respond
    with pytest.raises(AcceptancePlanningError, match="model request failed"):
        AcceptancePlanningService(client).generate(request=REQUEST, project_plan=project_with_criteria())
    # Batch 1 succeeds once; batch 2 is retried within max_attempts then aborts.
    assert calls == [1, 2, 2]
