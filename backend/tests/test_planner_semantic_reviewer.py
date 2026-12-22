from backend.app.agents.planner.schemas import AgentPlan
from backend.app.agents.planner.service import PlannerOutputError, PlannerService


def valid_plan():
    return {
        "agent_name": "order_management_agent",
        "goal": "Manage order lookup, shipment tracking, and safe order cancellation.",
        "features": {
            "retrieval_enabled": False,
            "rerank_enabled": False,
            "long_term_memory": False,
            "external_api_required": True,
        },
        "tool_requirements": [
            {
                "name": "order_query",
                "purpose": "查询订单",
                "description": "根据订单编号查询订单状态和金额。",
                "input_requirements": ["order_id"],
                "output_requirements": ["order_status", "total_amount"],
                "side_effects": False,
            },
            {
                "name": "shipment_tracking",
                "purpose": "查询物流",
                "description": "根据订单编号查询物流状态和轨迹。",
                "input_requirements": ["order_id"],
                "output_requirements": ["shipment_status", "tracking_events"],
                "side_effects": False,
            },
            {
                "name": "order_cancel",
                "purpose": "取消订单",
                "description": "根据订单编号和原因发起订单取消。",
                "input_requirements": ["order_id", "cancel_reason"],
                "output_requirements": ["cancel_status"],
                "side_effects": True,
            },
        ],
        "require_approval_for_side_effects": True,
        "implementation_steps": [
            "Integrate the order service API",
            "Implement order lookup and shipment tracking",
            "Implement cancellation with approval before execution",
        ],
        "assumptions": ["The business system exposes authenticated order APIs."],
        "risk_notes": ["Order cancellation changes business data and requires approval."],
    }


def passed_review():
    return {
        "passed": True,
        "summary": "All explicit user requirements are represented in the plan.",
        "coverage": [
            {
                "requirement": "查询订单",
                "covered": True,
                "plan_evidence": "tool_requirements includes order_query",
            },
            {
                "requirement": "查询物流",
                "covered": True,
                "plan_evidence": "tool_requirements includes shipment_tracking",
            },
            {
                "requirement": "取消订单前需要用户确认",
                "covered": True,
                "plan_evidence": "approval requirement and implementation step",
            },
        ],
        "issues": [],
    }


def failed_review():
    return {
        "passed": False,
        "summary": "The plan omits the explicit order cancellation requirement.",
        "coverage": [
            {
                "requirement": "查询订单",
                "covered": True,
                "plan_evidence": "order_query",
            },
            {
                "requirement": "取消订单",
                "covered": False,
                "plan_evidence": "",
            },
        ],
        "issues": [
            {
                "category": "missing_requirement",
                "severity": "blocking",
                "requirement": "取消订单",
                "description": "The plan contains no cancellation capability or step.",
                "suggested_fix": "Add an order cancellation tool and approval-gated implementation step.",
            }
        ],
    }


class FakeLLMClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def chat_json(self, messages, **kwargs):
        self.calls += 1
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def test_semantic_review_passes_and_is_returned_in_evaluation():
    client = FakeLLMClient([valid_plan(), passed_review()])
    service = PlannerService(client, enable_semantic_review=True)

    plan, evaluation = service.create_plan_with_evaluation(
        "Create an agent to query orders, track shipments, and cancel orders only after user confirmation."
    )

    assert isinstance(plan, AgentPlan)
    assert evaluation["passed"] is True
    assert evaluation["semantic_review"]["passed"] is True
    assert evaluation["validation_stages"]["semantic_review"] is True
    assert client.calls == 2


def test_semantic_failure_consumes_the_shared_single_repair_budget():
    repaired = valid_plan()
    client = FakeLLMClient(
        [valid_plan(), failed_review(), repaired, passed_review()]
    )
    service = PlannerService(client, enable_semantic_review=True)

    plan, evaluation = service.create_plan_with_evaluation(
        "Create an agent to query orders and cancel orders only after user confirmation."
    )

    assert isinstance(plan, AgentPlan)
    assert evaluation["semantic_review"]["passed"] is True
    # Plan generation + semantic review, then one repair generation + re-review.
    assert client.calls == 4


def test_semantic_failure_after_one_repair_is_terminal():
    client = FakeLLMClient(
        [valid_plan(), failed_review(), valid_plan(), failed_review()]
    )
    service = PlannerService(client, enable_semantic_review=True)

    try:
        service.create_plan(
            "Create an agent to query orders and cancel orders only after user confirmation."
        )
    except PlannerOutputError:
        pass
    else:
        raise AssertionError("Expected PlannerOutputError after the single repair.")

    assert client.calls == 4



def test_semantic_reviewer_execution_error_does_not_consume_plan_repair_budget():
    from backend.app.llm.base import LLMResponseError

    reviewer_error = LLMResponseError(
        "The model must return a JSON object. actual_root_type=list"
    )
    client = FakeLLMClient([valid_plan(), reviewer_error, reviewer_error])
    service = PlannerService(client, enable_semantic_review=True)

    try:
        service.create_plan(
            "Create an agent to query orders and cancel orders only after user confirmation."
        )
    except PlannerOutputError as exc:
        assert "semantic review could not be completed" in str(exc).lower()
        assert isinstance(exc.__cause__, LLMResponseError)
    else:
        raise AssertionError("Expected an explicit semantic-review execution failure.")

    # One Planner generation and two reviewer calls. The valid plan is not
    # regenerated merely because the reviewer returned malformed JSON.
    assert client.calls == 3


def test_semantic_review_is_opt_in_for_backward_compatibility():
    client = FakeLLMClient([valid_plan()])
    service = PlannerService(client)

    plan, evaluation = service.create_plan_with_evaluation(
        "Create an order management agent for order lookup."
    )

    assert isinstance(plan, AgentPlan)
    assert evaluation["semantic_review"] is None
    assert evaluation["validation_stages"]["semantic_review"] is None
    assert client.calls == 1


def test_semantic_reviewer_uses_structured_output_schema():
    from unittest.mock import Mock

    from backend.app.agents.planner.semantic_reviewer import (
        PlanSemanticReviewer,
        PlanSemanticReviewResult,
    )

    client = Mock()
    client.chat_json.return_value = passed_review()

    reviewer = PlanSemanticReviewer(
        client,
        max_output_tokens=4096,
    )

    result = reviewer.review(
        request=(
            "Create an agent to query orders, track shipments, "
            "and cancel orders only after user confirmation."
        ),
        plan=valid_plan(),
    )

    assert isinstance(result, PlanSemanticReviewResult)
    assert result.passed is True

    client.chat_json.assert_called_once()

    kwargs = client.chat_json.call_args.kwargs

    assert kwargs["json_schema"] == (
        PlanSemanticReviewResult.model_json_schema()
    )

    assert kwargs["temperature"] == 0.0
    assert kwargs["max_tokens"] == 4096


def test_semantic_reviewer_preserves_schema_during_format_repair():
    from unittest.mock import Mock

    from backend.app.agents.planner.semantic_reviewer import (
        PlanSemanticReviewer,
        PlanSemanticReviewResult,
    )
    from backend.app.llm.base import LLMResponseError

    client = Mock()

    error = LLMResponseError(
        "The model must return a JSON object."
    )
    error.actual_root_type = "list"
    error.finish_reason = "stop"

    client.chat_json.side_effect = [
        error,
        passed_review(),
    ]

    reviewer = PlanSemanticReviewer(
        client,
        max_output_tokens=4096,
    )

    result = reviewer.review(
        request=(
            "Create an agent to query orders, track shipments, "
            "and cancel orders only after user confirmation."
        ),
        plan=valid_plan(),
    )

    assert result.passed is True
    assert client.chat_json.call_count == 2

    first_call, second_call = (
        client.chat_json.call_args_list
    )

    expected_schema = (
        PlanSemanticReviewResult.model_json_schema()
    )

    assert first_call.kwargs["json_schema"] == expected_schema
    assert second_call.kwargs["json_schema"] == expected_schema

    assert first_call.kwargs["max_tokens"] == 4096
    assert second_call.kwargs["max_tokens"] == 8192