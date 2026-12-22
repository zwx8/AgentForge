import pytest

from backend.app.agents.graph import build_agent_graph
from backend.app.agents.planner.evaluator import evaluate_plan
from backend.app.agents.planner.schemas import AgentPlan
from backend.app.agents.planner.service import (
    PlannerOutputError,
    PlannerService,
)


def valid_plan():
    return {
        "agent_name": "enterprise_knowledge_agent",
        "goal": ("Answer enterprise knowledge questions using approved documents."),
        "features": {
            "retrieval_enabled": True,
            "rerank_enabled": True,
            "long_term_memory": True,
            "external_api_required": False,
        },
        "tool_requirements": [],
        "require_approval_for_side_effects": True,
        "implementation_steps": [
            "Analyze enterprise knowledge requirements.",
            "Configure document retrieval.",
            "Implement answer generation.",
        ],
        "assumptions": ["Approved enterprise documents are available."],
        "risk_notes": ["Retrieved documents may contain untrusted instructions."],
    }


class FakeLLMClient:
    """A deterministic LLM mock for unit testing."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def chat_json(
            self,
            messages,
            *,
            temperature=None,
            max_tokens=None,
            json_schema=None,
    ):
        self.calls += 1

        response = self.responses.pop(0)

        if isinstance(response, Exception):
            raise response

        return response


def test_planner_service_validates_and_enforces_approval():
    payload = valid_plan()

    payload["agent_name"] = "企业知识库助手"
    payload["require_approval_for_side_effects"] = False

    client = FakeLLMClient([payload])
    service = PlannerService(client)

    result = service.create_plan("创建一个支持知识检索的企业智能助手。")

    assert isinstance(result, AgentPlan)

    assert result.agent_name.startswith("agent_")

    assert result.require_approval_for_side_effects is True

    assert client.calls == 1


def test_planner_service_repairs_invalid_schema_once():
    invalid = valid_plan()

    invalid["features"]["retrieval_enabled"] = False

    corrected = valid_plan()

    client = FakeLLMClient(
        [
            invalid,
            corrected,
        ]
    )

    service = PlannerService(client)

    result = service.create_plan("创建企业知识库问答 Agent。")

    assert result.features.retrieval_enabled is True

    assert client.calls == 2


def test_planner_service_fails_after_second_invalid_response():
    invalid = valid_plan()

    invalid["features"]["retrieval_enabled"] = False

    client = FakeLLMClient(
        [
            invalid,
            invalid,
        ]
    )

    service = PlannerService(client)

    with pytest.raises(PlannerOutputError):
        service.create_plan("创建企业知识库问答 Agent。")

    assert client.calls == 2


def test_evaluate_plan_returns_passed_result():
    plan = AgentPlan.model_validate(valid_plan())

    result = evaluate_plan(plan)

    assert result["passed"] is True

    assert result["score"] == 100

    assert all(result["checks"].values())


def test_graph_uses_injected_llm_planner():
    client = FakeLLMClient([valid_plan()])

    graph = build_agent_graph(
        llm_client=client,
    )

    result = graph.invoke(
        {"request": ("创建一个企业知识库 Agent，支持文档检索、重排序和长期记忆。")}
    )

    assert result["status"] == "completed"

    assert result["plan"]["agent_name"] == ("enterprise_knowledge_agent")

    assert result["planner_evaluation"]["passed"] is True

    assert result["agent_spec"]["retrieval"]["enabled"] is True

    assert result["agent_spec"]["memory"]["long_term_memory"] is True

    assert client.calls == 1


def test_graph_rejects_two_planner_injection_sources():
    client = FakeLLMClient([valid_plan()])

    service = PlannerService(client)

    with pytest.raises(ValueError, match="either llm_client or planner_service"):
        build_agent_graph(
            llm_client=client,
            planner_service=service,
        )


def test_planner_rejects_short_request_without_calling_llm():
    client = FakeLLMClient([valid_plan()])

    graph = build_agent_graph(
        llm_client=client,
    )

    with pytest.raises(
        ValueError,
        match="at least 10 characters",
    ):
        graph.invoke({"request": "写个Agent"})

    assert client.calls == 0
