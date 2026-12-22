from backend.app.agents.architect.catalog import (
    build_tool_specs,
    normalize_tool_name,
)
from backend.app.agents.planner.schemas import ToolRequirement


def test_pdf_extraction_alias_resolves_to_pdf_parser():
    assert normalize_tool_name("pdf_extraction") == "pdf_parser"


def test_word_extraction_alias_resolves_to_word_parser():
    assert normalize_tool_name("word_extraction") == "word_parser"


def test_registered_tools_are_planned():
    tools = build_tool_specs(["pdf_parser", "word_parser", "order_query"])

    assert len(tools) == 3

    assert all(tool.status == "planned" for tool in tools)


def test_planner_aliases_resolve_to_registered_tools():
    tools = build_tool_specs(["pdf_extraction", "word_extraction", "order_query"])

    assert {tool.name for tool in tools} == {
        "pdf_parser",
        "word_parser",
        "order_query",
    }

    assert all(tool.status == "planned" for tool in tools)


def test_alias_and_canonical_name_are_deduplicated():
    tools = build_tool_specs(
        [
            "pdf_extraction",
            "pdf_parser",
            "word_extraction",
            "word_parser",
        ]
    )

    assert len(tools) == 2

    assert {tool.name for tool in tools} == {
        "pdf_parser",
        "word_parser",
    }


def test_unknown_tool_is_a_planned_custom_tool_not_unsupported():
    tools = build_tool_specs([
        ToolRequirement(
            name="unknown_enterprise_tool",
            purpose="查询企业信息",
            description="根据查询条件获取企业信息。",
            input_requirements=["query"],
            output_requirements=["result"],
        )
    ])

    assert len(tools) == 1
    assert tools[0].status == "planned"
    assert "query" in tools[0].input_schema["properties"]


def test_read_only_tools_do_not_require_approval():
    tools = build_tool_specs(
        [
            "pdf_extraction",
            "word_extraction",
            "order_query",
            ToolRequirement(
                name="unknown_tool",
                purpose="执行自定义查询",
                description="根据查询条件执行自定义查询。",
                input_requirements=["query"],
                output_requirements=["result"],
            ),
        ]
    )

    assert all(tool.side_effects is False for tool in tools)
    assert all(tool.requires_approval is False for tool in tools)


def test_no_design_time_tool_is_marked_available():
    tools = build_tool_specs(["pdf_parser", "word_parser", "order_query"])

    assert all(tool.status != "available" for tool in tools)


def test_unknown_legacy_name_requires_structured_requirement():
    import pytest

    with pytest.raises(ValueError, match="requires a structured ToolRequirement"):
        build_tool_specs(["unknown_enterprise_tool"])


def test_side_effect_tool_requires_approval():
    tools = build_tool_specs(
        [
            ToolRequirement(
                name="custom_record_update",
                purpose="修改记录",
                description="根据记录编号修改指定记录。",
                input_requirements=["record_id"],
                output_requirements=["operation_status"],
                side_effects=True,
            ),
        ]
    )

    assert len(tools) == 1
    assert tools[0].side_effects is True
    assert tools[0].requires_approval is True
