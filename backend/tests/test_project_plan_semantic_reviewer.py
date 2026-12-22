from __future__ import annotations

import json
from copy import deepcopy

import pytest

from backend.app.agents.generator.project_plan_semantic_reviewer import (
    ProjectPlanSemanticReviewer,
    ProjectPlanSemanticReviewError,
    build_semantic_review_messages,
    SemanticIssueCategory,
    SemanticIssueSeverity,
)
from backend.app.schemas.project_plan import ProjectPlan
from backend.tests.test_project_planning_service import (
    FakeLLMClient,
)
from backend.tests.test_project_planning_service import (
    agent_spec as agent_spec,
)
from backend.tests.test_project_planning_service import (
    development_plan as development_plan,
)
from backend.tests.test_project_planning_service import (
    model_project_plan as model_project_plan,
)

REQUEST = "Build a standalone custom Agent."


@pytest.fixture
def project_plan(model_project_plan):
    return ProjectPlan.model_validate(model_project_plan)


def make_issue(**overrides):
    issue = {
        "category": "dependency",
        "severity": "blocking",
        "affected_paths": ["custom_logic.py"],
        "description": ("A required dependency is missing."),
        "evidence": ("The implementation requires a library that is not declared."),
        "recommendation": ("Declare the required dependency."),
    }

    issue.update(overrides)

    return issue


def make_response(*issues):
    return {
        "summary": "Engineering plan review completed.",
        "issues": list(issues),
    }


def review(
    client,
    project_plan,
    development_plan,
    agent_spec,
    **options,
):
    reviewer = ProjectPlanSemanticReviewer(
        client,
        **options,
    )

    return reviewer.review(
        request=REQUEST,
        development_plan=development_plan,
        agent_spec=agent_spec,
        project_plan=project_plan,
    )


def test_clean_review(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient([make_response()])

    result = review(
        client,
        project_plan,
        development_plan,
        agent_spec,
    )

    assert result.passed
    assert result.issue_count == 0
    assert result.blocking_count == 0
    assert result.warning_count == 0
    assert len(client.calls) == 1


def test_blocking_issue(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient([make_response(make_issue())])

    result = review(
        client,
        project_plan,
        development_plan,
        agent_spec,
    )

    assert not result.passed
    assert result.blocking_count == 1

    assert result.issues[0].category == SemanticIssueCategory.DEPENDENCY

    assert result.issues[0].severity == SemanticIssueSeverity.BLOCKING

    # A rejected plan is a valid review result.
    assert len(client.calls) == 1


def test_warning_only(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient([make_response(make_issue(severity="warning"))])

    result = review(
        client,
        project_plan,
        development_plan,
        agent_spec,
    )

    assert result.passed
    assert result.warning_count == 1
    assert result.blocking_count == 0


def test_mixed_issues(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        [
            make_response(
                make_issue(),
                make_issue(
                    severity="warning",
                    category="test_coverage",
                ),
            )
        ]
    )

    result = review(
        client,
        project_plan,
        development_plan,
        agent_spec,
    )

    assert not result.passed
    assert result.issue_count == 2
    assert result.blocking_count == 1
    assert result.warning_count == 1

    assert "dependency" in result.to_feedback()

    assert "test_coverage" not in result.to_feedback()

    assert "test_coverage" in result.to_feedback(blocking_only=False)


@pytest.mark.parametrize(
    "category",
    [category.value for category in SemanticIssueCategory],
)
def test_supported_categories(
    project_plan,
    development_plan,
    agent_spec,
    category,
):
    client = FakeLLMClient([make_response(make_issue(category=category))])

    result = review(
        client,
        project_plan,
        development_plan,
        agent_spec,
    )

    assert result.issues[0].category.value == category


def test_project_level_issue(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient([make_response(make_issue(affected_paths=[]))])

    result = review(
        client,
        project_plan,
        development_plan,
        agent_spec,
    )

    assert not result.passed
    assert "project-level" in result.to_feedback()


@pytest.mark.parametrize(
    "invalid_response",
    [
        None,
        [],
        {},
        {"summary": "Missing issues."},
        {"summary": "", "issues": []},
        {
            "summary": "Invalid issues.",
            "issues": "invalid",
        },
        make_response(make_issue(category="unknown")),
        make_response(make_issue(severity="critical")),
        make_response(make_issue(description="")),
        make_response(make_issue(evidence="")),
        make_response(make_issue(recommendation="")),
        make_response(make_issue(affected_paths=["missing.py"])),
        make_response(
            make_issue(
                affected_paths=[
                    "custom_logic.py",
                    "custom_logic.py",
                ]
            )
        ),
        make_response(
            make_issue(),
            make_issue(),
        ),
        {
            **make_response(make_issue()),
            "passed": True,
        },
        {
            **make_response(),
            "unexpected": "field",
        },
    ],
)
def test_invalid_response_retried(
    project_plan,
    development_plan,
    agent_spec,
    invalid_response,
):
    client = FakeLLMClient(
        [
            invalid_response,
            make_response(),
        ]
    )

    result = review(
        client,
        project_plan,
        development_plan,
        agent_spec,
    )

    assert result.passed
    assert len(client.calls) == 2


def test_retry_budget_exhausted(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient([{}, {}])

    with pytest.raises(
        ProjectPlanSemanticReviewError,
        match="after 2 attempts",
    ):
        review(
            client,
            project_plan,
            development_plan,
            agent_spec,
        )

    assert len(client.calls) == 2


def test_model_failure_not_retried(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient([RuntimeError("Model unavailable.")])

    with pytest.raises(
        ProjectPlanSemanticReviewError,
        match="model request failed",
    ):
        review(
            client,
            project_plan,
            development_plan,
            agent_spec,
        )

    assert len(client.calls) == 1


def test_oversized_response(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        [
            {
                "summary": "x" * 70000,
                "issues": [],
            },
            make_response(),
        ]
    )

    result = review(
        client,
        project_plan,
        development_plan,
        agent_spec,
    )

    assert result.passed
    assert len(client.calls) == 2


def test_oversized_context(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient([])

    oversized_plan = {
        **development_plan,
        "extra": "x" * (130 * 1024),
    }

    with pytest.raises(
        ProjectPlanSemanticReviewError,
        match="context exceeds",
    ):
        review(
            client,
            project_plan,
            oversized_plan,
            agent_spec,
        )

    assert client.calls == []


def test_result_payload(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient([make_response(make_issue())])

    result = review(
        client,
        project_plan,
        development_plan,
        agent_spec,
    )

    payload = result.to_payload()

    assert payload["passed"] is False
    assert payload["issue_count"] == 1
    assert payload["blocking_count"] == 1
    assert payload["warning_count"] == 0

    assert payload["issues"][0]["category"] == "dependency"

    json.dumps(payload)


def test_inputs_not_modified(
    project_plan,
    development_plan,
    agent_spec,
):
    original_plan = project_plan.model_dump(mode="json")

    original_development = deepcopy(development_plan)

    original_spec = deepcopy(agent_spec)

    client = FakeLLMClient([make_response()])

    review(
        client,
        project_plan,
        development_plan,
        agent_spec,
    )

    assert project_plan.model_dump(mode="json") == original_plan

    assert development_plan == original_development
    assert agent_spec == original_spec


@pytest.mark.parametrize(
    "max_attempts",
    [0, -1, 4, True, None, 1.5],
)
def test_invalid_max_attempts(max_attempts):
    with pytest.raises(ValueError):
        ProjectPlanSemanticReviewer(
            FakeLLMClient([]),
            max_attempts=max_attempts,
        )


@pytest.mark.parametrize(
    "max_output_tokens",
    [0, 511, 16385, True, None, 4096.5],
)
def test_invalid_output_tokens(max_output_tokens):
    with pytest.raises(ValueError):
        ProjectPlanSemanticReviewer(
            FakeLLMClient([]),
            max_output_tokens=max_output_tokens,
        )


@pytest.mark.parametrize(
    "invalid_request",
    ["", "   ", None, 123, "x" * 20001],
)
def test_invalid_request(
    project_plan,
    development_plan,
    agent_spec,
    invalid_request,
):
    client = FakeLLMClient([])

    reviewer = ProjectPlanSemanticReviewer(client)

    with pytest.raises(ValueError):
        reviewer.review(
            request=invalid_request,
            development_plan=development_plan,
            agent_spec=agent_spec,
            project_plan=project_plan,
        )

    assert client.calls == []


def test_semantic_review_prompt_checks_planned_tool_implementation_coverage(
    project_plan,
    development_plan,
    agent_spec,
):
    messages = build_semantic_review_messages(
        request=REQUEST,
        development_plan=development_plan,
        agent_spec=agent_spec,
        project_plan=project_plan,
    )
    system_prompt = messages[0]["content"]

    assert "status 'planned'" in system_prompt
    assert "target-Agent implementation" in system_prompt
    assert "Do not treat absence from AgentForge's design-preset catalog as unsupported" in system_prompt




def test_structured_output_schema_forwarded(
    project_plan,
    development_plan,
    agent_spec,
):
    from backend.app.agents.generator.project_plan_semantic_reviewer import (
        ProjectPlanSemanticReviewResult,
    )

    client = FakeLLMClient([make_response()])

    result = review(
        client,
        project_plan,
        development_plan,
        agent_spec,
    )

    assert result.passed
    assert len(client.calls) == 1
    assert client.calls[0]["json_schema"] == (
        ProjectPlanSemanticReviewResult.model_json_schema()
    )


def test_llm_response_error_retried(
    project_plan,
    development_plan,
    agent_spec,
):
    from backend.app.llm.base import LLMResponseError

    client = FakeLLMClient([
        LLMResponseError(
            "The model must return a JSON object. "
            "actual_root_type=list; finish_reason=stop."
        ),
        make_response(make_issue()),
    ])

    result = review(
        client,
        project_plan,
        development_plan,
        agent_spec,
        max_attempts=2,
        max_output_tokens=16384,
    )

    assert not result.passed
    assert result.blocking_count == 1
    assert len(client.calls) == 2

    assert client.calls[0]["json_schema"] == (
        client.calls[1]["json_schema"]
    )

    assert client.calls[0]["max_tokens"] == 16384
    assert client.calls[1]["max_tokens"] == 16384

    payload = json.loads(
        client.calls[1]["messages"][1]["content"]
    )

    assert "actual_root_type=list" in (
        payload["previous_response_feedback"]
    )

    from backend.app.agents.generator.approval_scope import (
        align_agent_spec_with_request,
    )

    assert payload["user_request"] == REQUEST
    assert payload["development_plan"] == development_plan
    assert payload["agent_specification"] == align_agent_spec_with_request(
        REQUEST, deepcopy(agent_spec)
    )
    assert payload["project_plan"] == (
        project_plan.model_dump(mode="json")
    )


def test_semantic_review_payload_realigns_forbidden_approval_flags(
    project_plan,
    development_plan,
):
    """b0f098: local KB-QA must not keep requires_approval=true vs gated=[]."""
    from backend.app.agents.generator.approval_scope import approval_policy_notes

    kb_request = (
        "研发一个可独立运行的本地知识库问答 Agent：支持加载本地文档并回答；命令行入口。"
    )
    dirty_spec = {
        "name": "kb_qa",
        "tools": [
            {
                "name": "ingest_local_documents",
                "requires_approval": True,
                "input_schema": {"type": "object", "properties": {}},
            }
        ],
    }
    messages = build_semantic_review_messages(
        request=kb_request,
        development_plan=development_plan,
        agent_spec=dirty_spec,
        project_plan=project_plan,
    )
    payload = json.loads(messages[1]["content"])
    tools = payload["agent_specification"]["tools"]
    assert tools[0]["requires_approval"] is False
    policy = payload["aligned_approval_policy"]
    assert policy["gated_tools"] == []
    assert dirty_spec["tools"][0]["requires_approval"] is True
    assert approval_policy_notes(kb_request, payload["agent_specification"])[
        "gated_tools"
    ] == []


def test_llm_connection_error_retried(
    project_plan,
    development_plan,
    agent_spec,
):
    from backend.app.llm.base import LLMConnectionError

    client = FakeLLMClient([
        LLMConnectionError("dashscope returned HTTP 400."),
        make_response(),
    ])

    result = review(
        client,
        project_plan,
        development_plan,
        agent_spec,
        max_attempts=2,
        max_output_tokens=16384,
    )

    assert result.passed
    assert len(client.calls) == 2
    feedback = json.loads(client.calls[1]["messages"][1]["content"])
    assert "HTTP 400" in feedback["previous_response_feedback"]


