import pytest

from backend.app.agents.planner import service as planner_service_module
from backend.app.agents.planner.schemas import AgentPlan
from backend.app.llm.base import LLMResponseError, LLMConnectionError
from backend.app.agents.planner.service import PlannerOutputError, PlannerService


def valid_plan():
    return {
        "agent_name": "enterprise_knowledge_agent",
        "goal": "Answer enterprise knowledge questions using approved documents.",
        "features": {
            "retrieval_enabled": True,
            "rerank_enabled": True,
            "long_term_memory": True,
            "external_api_required": False,
        },
        "tool_requirements": [],
        "require_approval_for_side_effects": True,
        "implementation_steps": ["Configure retrieval", "Answer questions"],
        "assumptions": [],
        "risk_notes": [],
    }


class FakeLLMClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.messages = []

    def chat_json(self, messages, **kwargs):
        self.calls += 1
        self.messages.append(list(messages))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response




def test_array_root_response_is_preserved_for_repair():
    invalid_response = '[{"agent_name": "wrong"}]'

    error = LLMResponseError(
        "The model must return a JSON object."
    )
    error.response_content = invalid_response

    client = FakeLLMClient([
        error,
        valid_plan(),
    ])

    plan, evaluation = PlannerService(
        client
    ).create_plan_with_evaluation(
        "创建企业知识库问答 Agent。"
    )

    assert isinstance(plan, AgentPlan)
    assert evaluation["passed"] is True
    assert client.calls == 2

    repair_messages = client.messages[1]

    assert any(
        message["role"] == "assistant"
        and message["content"] == invalid_response
        for message in repair_messages
    )


def test_schema_failure_uses_one_repair_then_returns_evaluation():
    invalid = valid_plan()
    invalid.pop("goal")
    client = FakeLLMClient([invalid, valid_plan()])

    plan, evaluation = PlannerService(client).create_plan_with_evaluation(
        "创建企业知识库问答 Agent。"
    )

    assert isinstance(plan, AgentPlan)
    assert evaluation["passed"] is True
    assert client.calls == 2
    assert "校验阶段：AgentPlan Schema 结构校验" in client.messages[1][-1]["content"]


def test_evaluator_failure_uses_the_same_single_repair(monkeypatch):
    calls = 0

    def fake_evaluator(_plan):
        nonlocal calls
        calls += 1
        passed = calls == 2
        return {
            "passed": passed,
            "score": 100 if passed else 80,
            "checks": {"simulated_business_rule": passed},
            "feedback": [] if passed else ["simulated_business_rule"],
        }

    monkeypatch.setattr(planner_service_module, "evaluate_plan", fake_evaluator)
    client = FakeLLMClient([valid_plan(), valid_plan()])

    plan, evaluation = PlannerService(client).create_plan_with_evaluation(
        "创建企业知识库问答 Agent。"
    )

    assert isinstance(plan, AgentPlan)
    assert evaluation["passed"] is True
    assert client.calls == 2
    repair_message = client.messages[1][-1]["content"]
    assert "校验阶段：Evaluator 业务规则校验" in repair_message
    assert "simulated_business_rule" in repair_message


def test_second_evaluator_failure_is_terminal_after_one_repair(monkeypatch):
    def always_fail(_plan):
        return {
            "passed": False,
            "score": 80,
            "checks": {"simulated_business_rule": False},
            "feedback": ["simulated_business_rule"],
        }

    monkeypatch.setattr(planner_service_module, "evaluate_plan", always_fail)
    client = FakeLLMClient([valid_plan(), valid_plan()])

    with pytest.raises(PlannerOutputError):
        PlannerService(client).create_plan("创建企业知识库问答 Agent。")

    assert client.calls == 2


def test_create_plan_keeps_backward_compatible_return_type():
    client = FakeLLMClient([valid_plan()])

    result = PlannerService(client).create_plan("创建企业知识库问答 Agent。")

    assert isinstance(result, AgentPlan)
    assert client.calls == 1


@pytest.mark.parametrize("message", ["The model must return a JSON object.", "The model returned invalid JSON.", "finish_reason=length"])
def test_response_failure_repaired(message):
    client = FakeLLMClient([LLMResponseError(message), valid_plan()])
    plan, evaluation = PlannerService(client).create_plan_with_evaluation("Create enterprise knowledge agent")
    assert isinstance(plan, AgentPlan)
    assert evaluation["passed"]
    assert client.calls == 2
    assert "根节点必须是 JSON 对象" in client.messages[1][-1]["content"]
    assert len(client.messages[1]) == 3


def test_response_failure_twice_preserves_diagnostic():
    client = FakeLLMClient([LLMResponseError("invalid"), LLMResponseError("finish_reason=length")])
    with pytest.raises(LLMResponseError, match="finish_reason=length"):
        PlannerService(client).create_plan("Create enterprise knowledge agent")
    assert client.calls == 2


def test_response_then_schema_failure_shares_budget():
    client = FakeLLMClient([LLMResponseError("invalid"), {}])
    with pytest.raises(PlannerOutputError):
        PlannerService(client).create_plan("Create enterprise knowledge agent")
    assert client.calls == 2


def test_schema_then_response_failure_shares_budget():
    client = FakeLLMClient([{}, LLMResponseError("invalid")])
    with pytest.raises(PlannerOutputError):
        PlannerService(client).create_plan(
            "Create enterprise knowledge agent"
        )
        PlannerService(client).create_plan("Create enterprise knowledge agent")
    assert client.calls == 2


def test_connection_error_not_repaired():
    client = FakeLLMClient([LLMConnectionError("offline")])
    with pytest.raises(LLMConnectionError):
        PlannerService(client).create_plan("Create enterprise knowledge agent")
    assert client.calls == 1


def test_prompt_schema_contract_and_risk_limit_repair():
    import json
    invalid = valid_plan()
    invalid["risk_notes"] = [f"risk {i}" for i in range(11)]
    client = FakeLLMClient([invalid, valid_plan()])
    PlannerService(client).create_plan("Create enterprise knowledge agent")
    contract = json.loads(client.messages[0][0]["content"].split("AgentPlan JSON Schema (validation contract):\n", 1)[1])
    assert contract["properties"]["risk_notes"]["maxItems"] == AgentPlan.model_json_schema()["properties"]["risk_notes"]["maxItems"]
    assert "description" in contract["$defs"]["ToolRequirement"]["properties"]
    assert contract["additionalProperties"] is False
    assert "risk_notes" in client.messages[1][-1]["content"]
    assert client.calls == 2


def test_non_empty_array_repair_instructs_merge_into_one_agent_plan():
    invalid_response = '[{"agent_name":"sales_data_agent"},{"agent_name":"customer_agent"}]'
    error = LLMResponseError("The model must return a JSON object. actual_root_type=list")
    error.response_content = invalid_response
    error.actual_root_type = "list"
    client = FakeLLMClient([error, valid_plan()])

    plan, evaluation = PlannerService(client).create_plan_with_evaluation(
        "创建包含销售分析和客户管理能力的企业业务平台。"
    )

    assert isinstance(plan, AgentPlan)
    assert evaluation["passed"] is True
    repair = client.messages[1][-1]["content"]
    assert "合并其有效业务目标、能力和工具需求为一个目标 Agent" in repair
    assert "不得提取第一项后丢弃其余项" in repair
    assert "sales_management_agent" not in repair


def test_tool_only_object_is_not_wrapped_as_hard_coded_sales_plan():
    tool_only = {
        "name": "lookup_records",
        "purpose": "Look up records",
        "description": "Find records using a query.",
    }
    client = FakeLLMClient([tool_only, valid_plan()])

    plan, evaluation = PlannerService(client).create_plan_with_evaluation(
        "Create an enterprise knowledge assistant."
    )

    assert isinstance(plan, AgentPlan)
    assert evaluation["passed"] is True
    assert client.calls == 2
    repair = client.messages[1][-1]["content"]
    assert "工具定义只能放在 tool_requirements" in repair
    assert "不能把工具对象包装成虚构业务计划" in repair
    assert plan.goal == valid_plan()["goal"]


def test_build_planner_node_uses_same_5000_character_limit():
    from backend.app.agents.planner.node import build_llm_planner_node

    class StubPlannerService:
        def __init__(self):
            self.requests = []

        def create_plan_with_evaluation(self, request):
            self.requests.append(request)
            return AgentPlan.model_validate(valid_plan()), {
                "passed": True,
                "score": 100,
                "checks": {},
                "feedback": [],
            }

    service = StubPlannerService()
    node = build_llm_planner_node(service)

    # Longer natural-language briefs are accepted consistently by the Build node.
    node({"request": "Create a platform. " + ("x" * 1100)})
    assert len(service.requests) == 1

    with pytest.raises(ValueError, match="5000 characters"):
        node({"request": "Create a platform. " + ("x" * 5000)})
    assert len(service.requests) == 1
