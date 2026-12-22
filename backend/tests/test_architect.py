import pytest

from backend.app.agents.architect.service import ArchitectService
from backend.app.agents.graph import build_agent_graph
from backend.app.schemas.agent_spec import ModelConfig


def valid_plan():
    return {
        "agent_name": "enterprise_knowledge_agent",
        "goal": "Build an enterprise knowledge assistant.",
        "features": {
            "retrieval_enabled": True,
            "rerank_enabled": True,
            "long_term_memory": True,
            "external_api_required": True,
        },
        "tool_requirements": [
            {
                "name": "pdf_parser",
                "purpose": "解析 PDF",
                "description": "从已授权 PDF 文档提取文本内容。",
                "input_requirements": ["document_id"],
                "output_requirements": ["text"],
                "side_effects": False,
            },
            {
                "name": "word_parser",
                "purpose": "解析 Word",
                "description": "从已授权 Word 文档提取文本内容。",
                "input_requirements": ["document_id"],
                "output_requirements": ["text"],
                "side_effects": False,
            },
            {
                "name": "order_query",
                "purpose": "查询订单",
                "description": "根据订单编号查询订单状态。",
                "input_requirements": ["order_id"],
                "output_requirements": ["order_status"],
                "side_effects": False,
            },
        ],
        "require_approval_for_side_effects": True,
        "implementation_steps": [
            "Configure document parsing.",
            "Implement retrieval.",
            "Configure enterprise API integration.",
        ],
        "assumptions": [],
        "risk_notes": [],
    }


def valid_decision():
    return {
        "retrieval_top_k": 8,
        "max_steps": 12,
        "max_tool_calls": 8,
        "timeout_seconds": 180,
        "conversation_memory": True,
    }


def target_model():
    return ModelConfig(
        provider="ollama",
        model="qwen3:4b-instruct",
        base_url="http://localhost:11434/v1",
        temperature=0.2,
        max_output_tokens=2048,
    )



class FakeLLMClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.messages = []

    def chat_json(
            self,
            messages,
            *,
            temperature=None,
            max_tokens=None,
            json_schema=None,
    ):
        self.calls += 1

        # 保存调用时的消息快照，避免后续修改影响历史记录。
        self.messages.append([dict(message) for message in messages])

        response = self.responses.pop(0)

        # 模拟真实 LLM 客户端：异常必须抛出，不能作为普通结果返回。
        if isinstance(response, BaseException):
            raise response

        return response



def test_architect_receives_revision_feedback():
    client = FakeLLMClient([valid_decision()])

    service = ArchitectService(
        llm_client=client,
        target_model=target_model(),
    )

    feedback = ["Reduce max_tool_calls to improve execution efficiency."]

    service.create_agent_spec(
        valid_plan(),
        revision_instructions=feedback,
    )

    user_message = client.messages[0][-1]["content"]

    assert feedback[0] in user_message


def test_graph_passes_review_feedback_to_architect(monkeypatch):
    planner_client = FakeLLMClient([valid_plan()])

    architect_client = FakeLLMClient(
        [
            valid_decision(),
            valid_decision(),
        ]
    )

    review_calls = 0

    feedback = "Reduce max_tool_calls to improve execution efficiency."

    def mock_reviewer(state):
        nonlocal review_calls
        review_calls += 1

        if review_calls == 1:
            return {
                "review_passed": False,
                "review_feedback": [feedback],
            }

        return {
            "review_passed": True,
            "review_feedback": [],
        }

    monkeypatch.setattr(
        "backend.app.agents.graph.reviewer_node",
        mock_reviewer,
    )

    graph = build_agent_graph(
        llm_client=planner_client,
        architect_llm_client=architect_client,
        target_model=target_model(),
    )

    result = graph.invoke({"request": "Create an enterprise knowledge assistant."})

    assert result["status"] == "completed"
    assert result["review_passed"] is True
    assert result["revision_count"] == 1

    assert feedback in architect_client.messages[1][-1]["content"]


def test_architect_builds_complete_agent_spec():
    client = FakeLLMClient([valid_decision()])

    service = ArchitectService(
        llm_client=client,
        target_model=target_model(),
    )

    spec = service.create_agent_spec(valid_plan())

    assert spec["schema_version"] == "1.1"

    assert spec["model"]["provider"] == "ollama"

    assert spec["model"]["model"] == "qwen3:4b-instruct"

    assert spec["retrieval"]["enabled"] is True

    assert spec["retrieval"]["top_k"] == 8

    assert spec["retrieval"]["rerank"] is True

    assert spec["memory"]["long_term_memory"] is True

    assert len(spec["tools"]) == 3

    assert {tool["name"] for tool in spec["tools"]} == {
        "pdf_parser",
        "word_parser",
        "order_query",
    }

    assert all(tool["status"] == "planned" for tool in spec["tools"])

    assert all(
        tool["requires_approval"] == tool["side_effects"]
        for tool in spec["tools"]
    )

    # The budget belongs to the target Agent being generated, not AgentForge's registry.
    assert spec["runtime"]["max_tool_calls"] == 8

    assert spec["runtime"]["require_approval_for_side_effects"] is True

    assert client.calls == 1


def test_architect_keeps_unknown_tools_as_planned_custom_requirements():
    plan = valid_plan()
    plan["tool_requirements"] = [{
        "name": "unknown_enterprise_tool",
        "purpose": "查询未知业务信息",
        "description": "请求一个尚未注册的企业业务查询工具。",
        "input_requirements": ["query"],
        "output_requirements": ["result"],
        "side_effects": False,
    }]

    client = FakeLLMClient([valid_decision()])

    service = ArchitectService(
        llm_client=client,
        target_model=target_model(),
    )

    spec = service.create_agent_spec(plan)

    assert len(spec["tools"]) == 1

    tool = spec["tools"][0]
    assert tool["status"] == "planned"
    assert tool["input_schema"]["properties"]["query"]["type"] == "string"
    assert tool["output_requirements"] == ["result"]
    assert spec["runtime"]["max_tool_calls"] >= 1


def test_architect_repairs_invalid_decision():
    invalid = valid_decision()
    invalid["retrieval_top_k"] = 0

    client = FakeLLMClient(
        [
            invalid,
            valid_decision(),
        ]
    )

    service = ArchitectService(
        llm_client=client,
        target_model=target_model(),
    )

    spec = service.create_agent_spec(valid_plan())

    assert spec["retrieval"]["top_k"] == 8

    assert client.calls == 2


def test_graph_integrates_planner_and_architect():
    planner_client = FakeLLMClient([valid_plan()])

    architect_client = FakeLLMClient([valid_decision()])

    graph = build_agent_graph(
        llm_client=planner_client,
        architect_llm_client=architect_client,
        target_model=target_model(),
    )

    result = graph.invoke(
        {"request": ("创建一个企业知识库 Agent，支持 PDF、Word、订单查询和长期记忆。")}
    )

    assert result["status"] == "completed"

    assert result["evaluation"]["passed"] is True

    assert result["agent_spec"]["schema_version"] == "1.1"

    assert result["agent_spec"]["model"]["provider"] == "ollama"

    assert len(result["agent_spec"]["tools"]) == 3

    assert planner_client.calls == 1

    assert architect_client.calls == 1

    assert "agent_spec.json" in result["generated_files"]


def test_model_config_rejects_api_key():
    with pytest.raises(ValueError):
        ModelConfig.model_validate(
            {
                "provider": "ollama",
                "model": "qwen3:4b-instruct",
                "api_key": "should-not-be-stored",
            }
        )


def test_architect_disables_tool_budget_only_when_no_tools_are_requested():
    plan = valid_plan()
    plan["tool_requirements"] = []
    plan["features"]["external_api_required"] = False
    client = FakeLLMClient([valid_decision()])
    service = ArchitectService(llm_client=client, target_model=target_model())

    spec = service.create_agent_spec(plan)

    assert spec["tools"] == []
    assert spec["runtime"]["max_tool_calls"] == 0


def test_architect_enforces_positive_tool_budget_for_requested_tools():
    decision = valid_decision()
    decision["max_tool_calls"] = 0
    client = FakeLLMClient([decision])
    service = ArchitectService(llm_client=client, target_model=target_model())

    spec = service.create_agent_spec(valid_plan())

    assert spec["runtime"]["max_tool_calls"] == 1


def test_architect_repairs_json_response_error_with_original_content():
    from backend.app.llm.base import LLMResponseError

    malformed = LLMResponseError("The model must return a JSON object.")
    malformed.response_content = '[{"retrieval_top_k": 8}]'
    malformed.actual_root_type = "list"
    malformed.finish_reason = "stop"
    client = FakeLLMClient([malformed, valid_decision()])

    service = ArchitectService(llm_client=client, target_model=target_model())
    spec = service.create_agent_spec(valid_plan())

    assert spec["retrieval"]["top_k"] == 8
    assert client.calls == 2
    assert '[{"retrieval_top_k": 8}]' in client.messages[1][-2]["content"]


def test_architect_raises_domain_error_after_second_response_error():
    from backend.app.agents.architect.service import ArchitectOutputError
    from backend.app.llm.base import LLMResponseError

    client = FakeLLMClient([
        LLMResponseError("first invalid response"),
        LLMResponseError("second invalid response"),
    ])
    service = ArchitectService(llm_client=client, target_model=target_model())

    with pytest.raises(ArchitectOutputError):
        service.create_agent_spec(valid_plan())
    assert client.calls == 2
