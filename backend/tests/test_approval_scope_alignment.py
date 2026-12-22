from backend.app.agents.generator.approval_scope import (
    align_agent_spec_with_request,
    align_conditional_required_fields,
    align_path_derived_required_fields,
    align_development_plan_with_spec,
    approval_explicitly_forbidden,
    approval_policy_notes,
    approval_scoped_to_customer_mutations,
    approval_scoped_to_mutations,
    strip_forbidden_approval_plan_artifacts,
)


def test_mutate_only_approval_scope_detected():
    request = "开发企业客户管理 Agent。修改和删除客户数据必须经过人工审批。"
    assert approval_scoped_to_mutations(request) is True
    assert approval_scoped_to_customer_mutations(request) is True


def test_create_also_gated_not_mutated_only():
    request = "写操作都要审批，创建也需审批，修改删除同样。"
    assert approval_scoped_to_mutations(request) is False


def test_align_customer_mutate_only_ungates_followup_and_reports():
    request = "客户 CRM。修改和删除客户数据必须审批。"
    spec = {
        "tools": [
            {
                "name": "customer_create",
                "requires_approval": True,
                "input_schema": {
                    "type": "object",
                    "required": ["customer_name", "approval_token"],
                    "properties": {
                        "approval_token": {"type": "string"},
                    },
                },
            },
            {
                "name": "customer_update",
                "requires_approval": True,
                "input_schema": {
                    "type": "object",
                    "required": ["customer_id", "approval_token"],
                    "properties": {},
                },
            },
            {
                "name": "customer_delete",
                "requires_approval": True,
                "input_schema": {
                    "type": "object",
                    "required": ["customer_id"],
                    "properties": {},
                },
            },
            {
                "name": "followup_record_update",
                "requires_approval": True,
                "input_schema": {
                    "type": "object",
                    "required": ["record_id"],
                    "properties": {
                        "approval_token": {"type": "string"},
                    },
                },
            },
            {
                "name": "opportunity_report_save",
                "requires_approval": True,
                "input_schema": {
                    "type": "object",
                    "required": ["report_json"],
                    "properties": {
                        "approval_token": {"type": "string"},
                    },
                },
            },
        ]
    }
    aligned = align_agent_spec_with_request(request, spec)
    by_name = {tool["name"]: tool for tool in aligned["tools"]}
    assert by_name["customer_create"]["requires_approval"] is False
    assert "approval_token" not in by_name["customer_create"]["input_schema"]["properties"]
    assert by_name["customer_update"]["requires_approval"] is True
    assert "approval_token" not in by_name["customer_update"]["input_schema"]["required"]
    assert "approval_token" in by_name["customer_update"]["input_schema"]["properties"]
    assert by_name["customer_delete"]["requires_approval"] is True
    assert by_name["followup_record_update"]["requires_approval"] is False
    assert "approval_token" not in by_name["followup_record_update"]["input_schema"]["properties"]
    assert by_name["opportunity_report_save"]["requires_approval"] is False
    assert "approval_token" not in by_name["opportunity_report_save"]["input_schema"]["properties"]
    policy = approval_policy_notes(request, aligned)
    assert policy["user_approval_scope"] == "customer_modification_and_deletion_only"
    assert set(policy["gated_tools"]) == {"customer_update", "customer_delete"}
    assert "followup_record_update" in policy["ungated_tools"]
    assert "opportunity_report_save" in policy["ungated_tools"]
    assert any("per-tool requires_approval" in rule for rule in policy["rules"])


def test_align_creates_and_optional_token():
    request = "库存系统。修改和删除必须审批。"
    spec = {
        "tools": [
            {
                "name": "inventory_create",
                "requires_approval": True,
                "input_schema": {
                    "type": "object",
                    "required": ["sku", "approval_token"],
                    "properties": {
                        "approval_token": {"type": "string"},
                    },
                },
            },
            {
                "name": "inventory_update",
                "requires_approval": True,
                "input_schema": {
                    "type": "object",
                    "required": ["sku", "approval_token"],
                    "properties": {},
                },
            },
        ]
    }
    aligned = align_agent_spec_with_request(request, spec)
    create, update = aligned["tools"]
    assert create["requires_approval"] is False
    assert "approval_token" not in create["input_schema"]["required"]
    assert "approval_token" not in create["input_schema"]["properties"]
    assert update["requires_approval"] is True
    assert "approval_token" not in update["input_schema"]["required"]
    assert "approval_token" in update["input_schema"]["properties"]
    policy = approval_policy_notes(request, aligned)
    assert policy["user_approval_scope"] == "modification_and_deletion_only"
    assert "inventory_create" in policy["ungated_tools"]
    assert "inventory_update" in policy["gated_tools"]


def test_align_keeps_multi_action_customer_tool_gated():
    request = "企业客户管理。修改和删除客户数据必须经过人工审批。"
    spec = {
        "tools": [
            {
                "name": "manage_customer_info",
                "requires_approval": True,
                "input_schema": {
                    "type": "object",
                    "required": ["action", "customer_id"],
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["create", "query", "update", "delete"],
                        },
                        "customer_id": {"type": "string"},
                        "approval_token": {"type": "string"},
                    },
                },
            },
            {
                "name": "followup_record_create",
                "requires_approval": True,
                "input_schema": {
                    "type": "object",
                    "required": ["customer_id", "content"],
                    "properties": {"customer_id": {"type": "string"}},
                },
            },
        ]
    }
    aligned = align_agent_spec_with_request(request, spec)
    by_name = {tool["name"]: tool for tool in aligned["tools"]}
    assert by_name["manage_customer_info"]["requires_approval"] is True
    assert "approval_token" in by_name["manage_customer_info"]["input_schema"]["properties"]
    assert by_name["followup_record_create"]["requires_approval"] is False
    policy = approval_policy_notes(request, aligned)
    assert policy["gated_tools"] == ["manage_customer_info"]


def test_align_keeps_gate_on_multi_action_manage_customer_info():
    request = "开发企业客户管理 Agent。修改和删除客户数据必须经过人工审批。"
    spec = {
        "tools": [
            {
                "name": "manage_customer_info",
                "requires_approval": False,
                "side_effects": True,
                "input_schema": {
                    "type": "object",
                    "required": ["action", "customer_id"],
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["create", "query", "update", "delete"],
                            "description": "create query update or delete customer",
                        },
                        "customer_id": {"type": "string"},
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "manage_followup_records",
                "requires_approval": True,
                "input_schema": {
                    "type": "object",
                    "required": ["action"],
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["create", "query", "update"],
                        },
                        "approval_token": {"type": "string"},
                    },
                },
            },
        ]
    }
    aligned = align_agent_spec_with_request(request, spec)
    by_name = {tool["name"]: tool for tool in aligned["tools"]}
    assert by_name["manage_customer_info"]["requires_approval"] is True
    assert "approval_token" in by_name["manage_customer_info"]["input_schema"]["properties"]
    assert "approval_token" not in by_name["manage_customer_info"]["input_schema"]["required"]
    assert by_name["manage_followup_records"]["requires_approval"] is False
    assert "approval_token" not in by_name["manage_followup_records"]["input_schema"]["properties"]
    policy = approval_policy_notes(request, aligned)
    assert policy["gated_tools"] == ["manage_customer_info"]
    assert "manage_followup_records" in policy["ungated_tools"]
    assert any("action-conditional" in rule for rule in policy["rules"])


def test_align_development_plan_softens_mandatory_token_wording():
    request = "客户 CRM。修改和删除客户数据必须审批。"
    spec = {
        "tools": [
            {
                "name": "manage_customer_info",
                "requires_approval": True,
                "input_schema": {
                    "type": "object",
                    "required": ["action"],
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["create", "update", "delete"],
                        },
                        "approval_token": {"type": "string"},
                    },
                },
            }
        ]
    }
    aligned_spec = align_agent_spec_with_request(request, spec)
    plan = {
        "tool_requirements": [
            {
                "name": "manage_customer_info",
                "description": "修改客户必须提供有效的 approval_token 才能执行。",
                "input_requirements": ["action", "approval_token"],
                "input_fields": [
                    {"name": "action", "type": "string", "required": True},
                    {"name": "approval_token", "type": "string", "required": True},
                ],
            }
        ]
    }
    aligned_plan = align_development_plan_with_spec(plan, aligned_spec)
    req = aligned_plan["tool_requirements"][0]
    assert "必须提供有效的 approval_token" not in req["description"]
    assert "approval_token" in req["input_requirements"]
    token_field = next(f for f in req["input_fields"] if f["name"] == "approval_token")
    assert token_field["required"] is False


def test_align_conditional_required_drops_content_for_query_create_tool():
    spec = {
        "tools": [
            {
                "name": "communication_record_management",
                "requires_approval": False,
                "input_schema": {
                    "type": "object",
                    "required": ["customer_id", "record_type", "content", "action"],
                    "properties": {
                        "customer_id": {"type": "string"},
                        "record_type": {"type": "string"},
                        "content": {"type": "string"},
                        "action": {
                            "type": "string",
                            "enum": ["create", "query"],
                            "description": "create or query communication records",
                        },
                    },
                },
            }
        ]
    }
    aligned = align_conditional_required_fields(spec)
    required = aligned["tools"][0]["input_schema"]["required"]
    assert "content" not in required
    assert "action" in required
    assert "customer_id" in required
    # Via full align path as well.
    via_request = align_agent_spec_with_request("沟通记录可查询可创建", spec)
    assert "content" not in via_request["tools"][0]["input_schema"]["required"]


def test_align_path_derived_drops_required_file_format_when_path_present():
    spec = {
        "tools": [
            {
                "name": "load_ticket_data",
                "requires_approval": False,
                "input_schema": {
                    "type": "object",
                    "required": ["file_path", "file_format"],
                    "properties": {
                        "file_path": {"type": "string"},
                        "file_format": {
                            "type": "string",
                            "enum": ["json", "csv"],
                        },
                    },
                },
            }
        ]
    }
    aligned = align_path_derived_required_fields(spec)
    required = aligned["tools"][0]["input_schema"]["required"]
    assert required == ["file_path"]
    via_request = align_agent_spec_with_request("加载本地工单文件", spec)
    assert via_request["tools"][0]["input_schema"]["required"] == ["file_path"]


def test_approval_explicitly_forbidden_detects_chinese_negative_constraint():
    request = (
        "说明：回复草稿仅供人工审阅后发送，不要实现 approve/token 审批导出流程。"
    )
    assert approval_explicitly_forbidden(request) is True


def test_strip_forbidden_approval_plan_artifacts_removes_files_and_edges():
    plan = {
        "files": [
            {
                "path": "main.py",
                "depends_on": ["approval.py", "exporter.py"],
                "interfaces": [
                    {
                        "name": "approve",
                        "signature": "approve(request_id: str) -> str",
                        "description": "Print approval_token for gated export.",
                    },
                    {
                        "name": "run",
                        "signature": "run() -> None",
                        "description": "Start CLI.",
                    },
                ],
                "implementation_requirements": [
                    "Wire approve command and ApprovalManager.",
                    "Start the CLI.",
                ],
            },
            {
                "path": "approval.py",
                "depends_on": [],
                "interfaces": [],
                "implementation_requirements": ["Issue tokens."],
            },
            {
                "path": "exporter.py",
                "depends_on": [],
                "interfaces": [
                    {
                        "name": "export_triage_report",
                        "signature": (
                            "export_triage_report(path: str, approval_token: str) -> str"
                        ),
                        "description": "Export after approval_token check.",
                    }
                ],
                "implementation_requirements": ["Require approval_token before write."],
            },
            {
                "path": "tests/test_approval.py",
                "depends_on": ["approval.py"],
                "interfaces": [],
                "implementation_requirements": ["Cover approve flow."],
            },
        ],
        "acceptance_criteria": [
            "Direct file export works.",
            "approve <id> returns approval_token.",
            "export_triage_report rejects missing approval_token.",
        ],
    }
    cleaned = strip_forbidden_approval_plan_artifacts(plan)
    paths = {file["path"] for file in cleaned["files"]}
    assert "approval.py" not in paths
    assert "tests/test_approval.py" not in paths
    main = next(file for file in cleaned["files"] if file["path"] == "main.py")
    assert main["depends_on"] == ["exporter.py"]
    assert [item["name"] for item in main["interfaces"]] == ["run"]
    assert main["implementation_requirements"] == ["Start the CLI."]
    exporter = next(file for file in cleaned["files"] if file["path"] == "exporter.py")
    assert exporter["interfaces"] == []
    assert "approval_token" not in " ".join(exporter["implementation_requirements"]).casefold()
    assert cleaned["acceptance_criteria"] == ["Direct file export works."]
