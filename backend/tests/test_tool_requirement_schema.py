
import pytest
from pydantic import ValidationError

from backend.app.agents.planner.schemas import AgentPlan, ToolRequirement


def tool_requirement(**overrides):
    value = {
        "name": "order_query",
        "purpose": "查询订单",
        "description": "根据订单编号查询订单状态和金额。",
        "input_requirements": ["order_id"],
        "output_requirements": ["order_status", "total_amount"],
        "side_effects": False,
    }
    value.update(overrides)
    return value


def valid_plan():
    return {
        "agent_name": "order_agent",
        "goal": "查询订单状态并向用户返回订单信息。",
        "features": {
            "retrieval_enabled": False,
            "rerank_enabled": False,
            "long_term_memory": False,
            "external_api_required": True,
        },
        "tool_requirements": [tool_requirement()],
        "require_approval_for_side_effects": True,
        "implementation_steps": ["接入订单查询能力并实现结果展示。"],
        "assumptions": [],
        "risk_notes": [],
    }


def test_tool_requirement_is_structured():
    plan = AgentPlan.model_validate(valid_plan())
    item = plan.tool_requirements[0]
    assert isinstance(item, ToolRequirement)
    assert item.name == "order_query"
    assert item.input_requirements == ["order_id"]


def test_duplicate_tool_requirement_names_are_rejected():
    payload = valid_plan()
    payload["tool_requirements"].append(tool_requirement())
    with pytest.raises(ValidationError):
        AgentPlan.model_validate(payload)


def test_tool_requirement_rejects_extra_fields():
    payload = tool_requirement()
    payload["api_url"] = "https://example.invalid"
    with pytest.raises(ValidationError):
        ToolRequirement.model_validate(payload)


def test_tool_requirement_rejects_duplicate_input_fields():
    payload = tool_requirement(input_requirements=["order_id", "order_id"])
    with pytest.raises(ValidationError):
        ToolRequirement.model_validate(payload)


def test_side_effect_tool_keeps_approval_policy_enabled():
    payload = valid_plan()
    payload["tool_requirements"] = [tool_requirement(side_effects=True)]
    payload["require_approval_for_side_effects"] = False
    with pytest.raises(ValidationError):
        AgentPlan.model_validate(payload)


def test_tool_requirement_accepts_typed_input_fields():
    item = ToolRequirement.model_validate(tool_requirement(
        input_fields=[
            {"name": "order_id", "type": "string", "description": "订单编号"}
        ]
    ))
    assert item.input_requirements == ["order_id"]
    assert item.input_fields[0].type == "string"


def test_tool_input_fields_must_match_legacy_input_names_when_both_are_given():
    payload = tool_requirement(
        input_fields=[{"name": "customer_id", "type": "string"}]
    )
    with pytest.raises(ValidationError):
        ToolRequirement.model_validate(payload)


def test_tool_input_field_rejects_unsupported_type():
    payload = tool_requirement(
        input_fields=[{"name": "order_id", "type": "file"}]
    )
    with pytest.raises(ValidationError):
        ToolRequirement.model_validate(payload)
