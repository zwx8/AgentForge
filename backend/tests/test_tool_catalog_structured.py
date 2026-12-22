from backend.app.agents.architect.catalog import build_tool_specs
from backend.app.agents.planner.schemas import ToolRequirement


def test_catalog_preset_uses_trusted_schema_and_preserves_planner_contract():
    requirement = ToolRequirement(
        name="order_query",
        purpose="查询订单",
        description="Planner 的需求描述。",
        input_requirements=["order_id", "invented_field"],
        output_requirements=["order_status"],
        side_effects=False,
    )
    tool = build_tool_specs([requirement])[0]

    assert tool.name == "order_query"
    assert tool.status == "planned"
    assert "order_id" in tool.input_schema["properties"]
    assert "invented_field" not in tool.input_schema["properties"]
    assert tool.description == requirement.description
    assert tool.purpose == requirement.purpose
    assert tool.output_requirements == ["order_status"]
    assert tool.side_effects is False
    assert tool.side_effects is False
    assert tool.requires_approval is False


def test_unknown_tool_gets_dynamic_schema_and_keeps_requirement_context():
    requirement = ToolRequirement(
        name="new_crm_lookup",
        purpose="查询 CRM 客户",
        description="根据客户编号查询 CRM 客户资料。",
        input_requirements=["customer_id", "include_history"],
        output_requirements=["customer_profile", "purchase_history"],
        side_effects=False,
    )
    tool = build_tool_specs([requirement])[0]

    assert tool.status == "planned"
    assert set(tool.input_schema["properties"]) == {"customer_id", "include_history"}
    assert tool.input_schema["properties"]["customer_id"]["type"] == "string"
    assert tool.input_schema["required"] == ["customer_id", "include_history"]
    assert tool.output_requirements == ["customer_profile", "purchase_history"]
    assert tool.purpose == "查询 CRM 客户"
    assert tool.side_effects is False
    assert tool.requires_approval is False


def test_unknown_tool_uses_planner_supplied_input_types():
    requirement = ToolRequirement(
        name="sales_growth_calculator",
        purpose="计算销售增长率",
        description="根据本期和上期销售额计算增长率。",
        input_requirements=["current_sales", "previous_sales"],
        input_fields=[
            {"name": "current_sales", "type": "number", "required": True},
            {"name": "previous_sales", "type": "number", "required": True},
        ],
        output_requirements=["growth_rate"],
        side_effects=False,
    )
    tool = build_tool_specs([requirement])[0]

    assert tool.input_schema["properties"]["current_sales"]["type"] == "number"
    assert tool.input_schema["properties"]["previous_sales"]["type"] == "number"


def test_optional_dynamic_input_field_is_not_required():
    requirement = ToolRequirement(
        name="customer_lookup",
        purpose="查询客户",
        description="根据客户编号查询客户资料。",
        input_requirements=["customer_id", "include_history"],
        input_fields=[
            {"name": "customer_id", "type": "string", "required": True},
            {"name": "include_history", "type": "boolean", "required": False},
        ],
        output_requirements=["customer_profile"],
    )
    tool = build_tool_specs([requirement])[0]

    assert tool.input_schema["required"] == ["customer_id"]
    assert tool.input_schema["properties"]["include_history"]["type"] == "boolean"
