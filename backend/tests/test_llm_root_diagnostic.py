import pytest
from backend.app.llm.base import LLMResponseError
from backend.app.llm.config import LLMSettings
from backend.app.llm.openai_compatible import OpenAICompatibleLLM
from unittest.mock import Mock
from types import SimpleNamespace

def make_fake_client():
    return Mock()

def make_response(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")], model="qwen3:4b-instruct", usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10, total_tokens=30))

@pytest.mark.parametrize("raw,root", [("[]", "list"), ('"secret-example"', "str"), ("null", "NoneType"), ("42", "int"), ("true", "bool")])
def test_non_object_diagnostic(raw, root):
    fake = make_fake_client()
    fake.chat.completions.create.return_value = make_response(raw)
    llm = OpenAICompatibleLLM(LLMSettings(), client=fake)
    with pytest.raises(LLMResponseError) as error:
        llm.chat_json([{"role": "user", "content": "JSON"}])
    assert f"actual_root_type={root}" in str(error.value)
    assert "finish_reason=stop" in str(error.value)
    assert "secret-example" not in str(error.value)
    assert error.value.response_content == raw
    assert fake.chat.completions.create.call_count == 1


def test_non_empty_array_is_rejected_without_silently_selecting_first_object():
    raw = '[{"agent_name":"first_agent"},{"agent_name":"second_agent"}]'
    fake = make_fake_client()
    fake.chat.completions.create.return_value = make_response(raw)
    llm = OpenAICompatibleLLM(LLMSettings(), client=fake)

    with pytest.raises(LLMResponseError) as error:
        llm.chat_json([{"role": "user", "content": "Return one object"}])

    assert "actual_root_type=list" in str(error.value)
    assert error.value.response_content == raw
    assert error.value.actual_root_type == "list"


def test_invalid_json_preserves_original_response_for_repair():
    raw = '{"agent_name":'
    fake = make_fake_client()
    fake.chat.completions.create.return_value = make_response(raw)
    llm = OpenAICompatibleLLM(LLMSettings(), client=fake)

    with pytest.raises(LLMResponseError) as error:
        llm.chat_json([{"role": "user", "content": "Return JSON"}])

    assert error.value.response_content == raw


def test_array_response_flows_from_llm_adapter_into_planner_repair():
    import json

    from backend.app.agents.planner.service import PlannerService

    valid_plan = {
        "agent_name": "enterprise_sales_agent",
        "goal": "Analyze sales performance and identify customer growth opportunities.",
        "features": {
            "retrieval_enabled": False,
            "rerank_enabled": False,
            "long_term_memory": False,
            "external_api_required": False,
        },
        "tool_requirements": [],
        "require_approval_for_side_effects": True,
        "implementation_steps": ["Analyze sales data", "Produce growth recommendations"],
        "assumptions": [],
        "risk_notes": [],
    }
    array_response = '[{"agent_name":"sales_data_agent"},{"agent_name":"customer_agent"}]'
    fake = make_fake_client()
    fake.chat.completions.create.side_effect = [
        make_response(array_response),
        make_response(json.dumps(valid_plan)),
    ]
    llm = OpenAICompatibleLLM(LLMSettings(), client=fake)

    plan, evaluation = PlannerService(llm).create_plan_with_evaluation(
        "Create an enterprise sales growth platform with sales and customer analysis."
    )

    assert plan.agent_name == "enterprise_sales_agent"
    assert evaluation["passed"] is True
    assert fake.chat.completions.create.call_count == 2
    repair_messages = fake.chat.completions.create.call_args.kwargs["messages"]
    assert any(message["content"] == array_response for message in repair_messages)
    assert any("合并其有效业务目标" in message["content"] for message in repair_messages)
