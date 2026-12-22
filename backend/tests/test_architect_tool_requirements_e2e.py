"""End-to-end tests for Planner ToolRequirement -> Architect -> Tool Registry -> AgentSpec."""

from backend.app.agents.architect.service import ArchitectService
from backend.app.schemas.agent_spec import ModelConfig


class FakeLLMClient:
    def __init__(self):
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

        return {
            "retrieval_top_k": 5,
            "max_steps": 8,
            "max_tool_calls": 8,
            "timeout_seconds": 120,
            "conversation_memory": True,
        }


def make_plan(requirement):
    return {
        "agent_name": "tool_e2e_agent",
        "goal": "Handle the requested business tool operation safely.",
        "features": {
            "retrieval_enabled": False,
            "rerank_enabled": False,
            "long_term_memory": False,
            "external_api_required": True,
        },
        "tool_requirements": [requirement],
        "require_approval_for_side_effects": True,
        "implementation_steps": ["Resolve the requested tool through the trusted registry."],
        "assumptions": [],
        "risk_notes": [],
    }


def make_service():
    client = FakeLLMClient()
    service = ArchitectService(
        llm_client=client,
        target_model=ModelConfig(
            provider="ollama",
            model="qwen3:4b-instruct",
            base_url="http://localhost:11434/v1",
            temperature=0.2,
            max_output_tokens=2048,
        ),
    )
    return service, client


def test_registered_order_query_flows_into_agent_spec_with_trusted_schema():
    service, client = make_service()
    spec = service.create_agent_spec(make_plan({
        "name": "order_query",
        "purpose": "查询订单",
        "description": "根据订单编号查询订单状态。",
        "input_requirements": ["order_id"],
        "output_requirements": ["order_status"],
        "side_effects": False,
    }))

    assert len(spec["tools"]) == 1
    tool = spec["tools"][0]
    assert tool["name"] == "order_query"
    assert tool["status"] == "planned"
    assert tool["side_effects"] is False
    assert tool["requires_approval"] is False
    assert tool["input_schema"]["required"] == ["order_id"]
    assert "order_id" in tool["input_schema"]["properties"]
    assert spec["runtime"]["require_approval_for_side_effects"] is True
    # Catalog tools are planned, not executable; runtime calls remain disabled.
    assert spec["runtime"]["max_tool_calls"] == 8
    assert client.calls == 1


def test_unregistered_crm_tool_flows_into_agent_spec_as_planned_custom_tool():
    service, _ = make_service()
    requirement = {
        "name": "crm_customer_lookup",
        "purpose": "查询 CRM 客户",
        "description": "根据客户编号查询 CRM 客户资料。",
        "input_requirements": ["customer_id"],
        "output_requirements": ["customer_profile"],
        "side_effects": False,
    }
    spec = service.create_agent_spec(make_plan(requirement))

    assert len(spec["tools"]) == 1
    tool = spec["tools"][0]
    assert tool["name"] == "crm_customer_lookup"
    assert tool["status"] == "planned"
    assert tool["side_effects"] is False
    assert tool["requires_approval"] is False
    assert tool["input_schema"]["properties"]["customer_id"]["type"] == "string"
    assert tool["output_requirements"] == ["customer_profile"]
    assert spec["runtime"]["max_tool_calls"] == 8


def test_side_effecting_order_cancel_keeps_platform_approval_policy():
    service, _ = make_service()
    requirement = {
        "name": "order_cancel",
        "purpose": "取消订单",
        "description": "根据订单编号和取消原因发起订单取消。",
        "input_requirements": ["order_id", "cancel_reason"],
        "output_requirements": ["cancel_status"],
        "side_effects": True,
    }
    spec = service.create_agent_spec(make_plan(requirement))

    tool = spec["tools"][0]
    # New tools are planned for the target Agent, but remain approval-gated.
    assert tool["status"] == "planned"
    assert tool["side_effects"] is True
    assert tool["requires_approval"] is True
    assert tool["input_schema"]["properties"]["cancel_reason"]["type"] == "string"
    assert spec["runtime"]["require_approval_for_side_effects"] is True
    assert spec["runtime"]["max_tool_calls"] == 8


def test_catalog_preset_schema_is_not_expanded_by_planner_requirements():
    service, _ = make_service()
    spec = service.create_agent_spec(make_plan({
        "name": "order_query",
        "purpose": "查询订单",
        "description": "尝试扩展订单查询参数。",
        "input_requirements": ["order_id", "admin_override"],
        "output_requirements": ["order_status"],
        "side_effects": False,
    }))

    schema = spec["tools"][0]["input_schema"]
    assert "order_id" in schema["properties"]
    assert "admin_override" not in schema["properties"]
    assert schema["additionalProperties"] is False
    # The original request remains visible to the downstream planner via the
    # development plan; the reviewed preset itself is not silently widened.
