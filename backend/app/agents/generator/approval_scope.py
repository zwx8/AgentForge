"""Align AgentSpec approval flags with the user's narrower request scope."""

from __future__ import annotations

import re
from typing import Any

_CREATE_NAME_MARKERS = (
    "_create",
    "_add",
    "_insert",
    "create_",
    "add_",
    "insert_",
)
_MUTATE_NAME_MARKERS = (
    "_update",
    "_delete",
    "_remove",
    "_patch",
    "update_",
    "delete_",
    "remove_",
    "modify_",
)


def _looks_like_create_tool(name: str) -> bool:
    lowered = name.casefold()
    if any(marker in lowered for marker in _MUTATE_NAME_MARKERS):
        return False
    return any(marker in lowered for marker in _CREATE_NAME_MARKERS)


def _customerish_name(name: str) -> bool:
    lowered = name.casefold().replace("-", "_")
    return any(token in lowered for token in ("customer", "profile"))


def _looks_like_customer_mutate_tool(name: str) -> bool:
    """True for customer/profile update/delete tools (not creates)."""
    lowered = name.casefold().replace("-", "_")
    if _looks_like_create_tool(name):
        return False
    if not _customerish_name(name):
        return False
    return any(marker in lowered for marker in _MUTATE_NAME_MARKERS) or any(
        token in lowered for token in ("delete", "update", "modify", "remove", "archive")
    )


def _multi_action_customer_tool_can_mutate(tool: dict[str, Any]) -> bool:
    """True when a customer multi-action tool can perform update/delete.

    Architect often collapses CRUD into manage_customer_info(action=...).
    Name-only heuristics miss these and incorrectly clear requires_approval,
    leaving gated_tools empty while the user still requires mutate approval.

    If the schema has an action discriminator but no parseable enum/description,
    still treat customerish tools as mutate-capable under customer-mutate scope
    (safer than emptying gated_tools).
    """
    name = str(tool.get("name") or "")
    if not _customerish_name(name):
        return False
    if _looks_like_create_tool(name):
        return False
    schema = tool.get("input_schema")
    if not isinstance(schema, dict):
        return False
    properties = schema.get("properties")
    if not isinstance(properties, dict) or "action" not in properties:
        return False
    actions = _action_values(schema)
    if actions:
        if actions & _MUTATE_ACTIONS:
            return True
        # Explicitly read-only action sets are not mutate tools.
        return False
    return True


def _drop_required_approval_token(tool: dict[str, Any]) -> None:
    """Keep approval_token optional so the first gated call can create a pending request."""
    schema = tool.get("input_schema")
    if not isinstance(schema, dict):
        return
    required = schema.get("required")
    if isinstance(required, list) and "approval_token" in required:
        schema["required"] = [item for item in required if item != "approval_token"]
    properties = schema.get("properties")
    if tool.get("requires_approval") and isinstance(properties, dict):
        properties.setdefault(
            "approval_token",
            {
                "type": "string",
                "description": "Optional token returned after human approval.",
            },
        )


def _strip_approval_token(tool: dict[str, Any]) -> None:
    """Remove approval_token from ungated tool schemas entirely."""
    schema = tool.get("input_schema")
    if not isinstance(schema, dict):
        return
    required = schema.get("required")
    if isinstance(required, list) and "approval_token" in required:
        schema["required"] = [item for item in required if item != "approval_token"]
    properties = schema.get("properties")
    if isinstance(properties, dict):
        properties.pop("approval_token", None)


def approval_explicitly_forbidden(request: str) -> bool:
    """True when the user forbids approve/token / approval-export workflows.

    Soft phrases like "draft needs human review before sending" are NOT enough —
    those mean advisory review, not an approval_token gate. This detector only
    fires on explicit negative constraints about implementing approve/token flows.
    """
    text = request or ""
    lowered = text.casefold()
    markers = (
        r"不要实现\s*approve",
        r"不要实现approve",
        r"不要实现.{0,24}审批导出",
        r"不要.{0,24}approve/token",
        r"不要.{0,24}approval_token",
        r"不要实现.{0,24}审批",
        r"不要审批流",
        r"不要.?审批",
        r"先不要.?审批",
        r"暂不需要.?审批",
        r"暂时不要.?审批",
        r"无需审批",
        r"不需要审批",
        r"禁止.{0,24}approve/token",
        r"禁止实现.{0,24}审批",
        r"无需审批导出",
        r"不需要审批导出",
        r"do not implement approve",
        r"don't implement approve",
        r"do not implement.{0,40}approval",
        r"no approval_token",
        r"without approval_token",
        r"no approve/token",
        r"no approval flow",
        r"without an? approval",
        r"without approval",
        r"no login.?or.?approval",
    )
    for marker in markers:
        if re.search(marker, text, flags=re.IGNORECASE) or re.search(
            marker, lowered, flags=re.IGNORECASE
        ):
            return True
    return False


def _looks_like_local_doc_qa_request(request: str) -> bool:
    """True for local knowledge-base / offline doc QA MVP phrasing."""
    text = request or ""
    lowered = text.casefold()
    return any(
        token in text or token in lowered
        for token in (
            "知识库",
            "本地文档",
            "本地 txt",
            "本地txt",
            "检索问答",
            "knowledge base",
            "knowledge-base",
            "local document",
            "local docs",
            "rag",
        )
    )


def approval_gate_not_requested(request: str) -> bool:
    """True when this request should not invent approve/token gates.

    Covers explicit forbids and local doc-QA MVPs that never asked for approval.
    Positive approval language keeps normal AgentSpec gating.
    """
    if approval_explicitly_forbidden(request):
        return True
    text = request or ""
    lowered = text.casefold()
    positive = any(
        token in text or token in lowered
        for token in (
            "需要审批",
            "必须审批",
            "要求审批",
            "审批后",
            "人工批准",
            "requires approval",
            "require approval",
            "must be approved",
            "approval required",
            "approval_token",
            "approve/token",
        )
    )
    if positive:
        return False
    return _looks_like_local_doc_qa_request(text)


def approval_scoped_to_mutations(request: str) -> bool:
    """True when the user asks for approval on modify/delete, not on create."""
    if approval_explicitly_forbidden(request):
        return False
    text = request
    has_approval = any(token in text for token in ("审批", "批准", "approval", "approve"))
    has_mutate = any(
        token in text
        for token in ("修改", "删除", "更新", "modify", "delete", "update")
    )
    create_also_gated = any(
        token in text
        for token in (
            "创建必须审批",
            "创建需要审批",
            "创建需审批",
            "创建也需审批",
            "新增必须审批",
            "新增需要审批",
            "创建也要审批",
            "所有写操作",
            "全部写操作",
            "create must be approved",
            "approve creates",
        )
    )
    return bool(has_approval and has_mutate and not create_also_gated)


def approval_scoped_to_customer_mutations(request: str) -> bool:
    """True when approval is limited to customer-data modify/delete."""
    if not approval_scoped_to_mutations(request):
        return False
    return any(token in request for token in ("客户", "customer", "profile"))


_READ_ACTIONS = frozenset(
    {"query", "list", "get", "search", "read", "fetch", "find", "view"}
)
_WRITE_ACTIONS = frozenset(
    {"create", "add", "insert", "update", "delete", "save", "write", "upsert", "remove"}
)
_MUTATE_ACTIONS = frozenset(
    {"update", "delete", "modify", "remove", "archive", "upsert"}
)
_ACTION_CONDITIONAL_PAYLOAD_FIELDS = frozenset(
    {
        "content",
        "body",
        "message",
        "text",
        "payload",
        "record_content",
        "note",
        "notes",
        "update_fields",
        "update_fields_json",
        "changes",
        "new_values",
        "data",
        "details",
    }
)


def _action_values(schema: dict[str, Any]) -> set[str]:
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return set()
    action = properties.get("action")
    if not isinstance(action, dict):
        return set()
    values: set[str] = set()
    enum = action.get("enum")
    if isinstance(enum, list):
        values.update(str(item).casefold() for item in enum if item is not None)
    description = str(action.get("description") or "").casefold()
    for token in _READ_ACTIONS | _WRITE_ACTIONS:
        if token in description:
            values.add(token)
    return values


_PATH_ARG_NAMES = frozenset({
    "file_path",
    "filepath",
    "path",
    "filename",
    "input_path",
    "source_path",
})
_FORMAT_ARG_NAMES = frozenset({
    "file_format",
    "format",
    "fmt",
    "mime_type",
    "mimetype",
    "content_type",
})


def align_path_derived_required_fields(agent_spec: dict[str, Any]) -> dict[str, Any]:
    """Make path-derived format args optional when a path argument already exists.

    Architects often require both file_path and file_format. CLIs typically take
    only a path and infer format from Path.suffix. Semantic review then blocks on
    interface_contract forever because repairs cannot rewrite AgentSpec. Drop
    format-like fields from required when a path field is present; the plan must
    still document suffix inference (or an optional --format flag) in the
    entrypoint implementation_requirements.
    """
    tools = agent_spec.get("tools")
    if not isinstance(tools, list):
        return agent_spec
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        schema = tool.get("input_schema")
        if not isinstance(schema, dict):
            continue
        properties = schema.get("properties")
        required = schema.get("required")
        if not isinstance(properties, dict) or not isinstance(required, list):
            continue
        prop_names = {str(name) for name in properties}
        has_path = bool(prop_names & _PATH_ARG_NAMES) or any(
            str(name).casefold().endswith("_path") or str(name).casefold().endswith("path")
            for name in prop_names
        )
        if not has_path:
            continue
        drop = {
            name
            for name in required
            if str(name) in _FORMAT_ARG_NAMES
            or str(name).casefold() in {item.casefold() for item in _FORMAT_ARG_NAMES}
            or str(name).casefold().endswith("_format")
            or str(name).casefold().endswith("format")
        }
        if not drop:
            continue
        schema["required"] = [name for name in required if name not in drop]
    return agent_spec


def align_conditional_required_fields(agent_spec: dict[str, Any]) -> dict[str, Any]:
    """Drop action-conditional payload fields from schema.required.

    Multi-action tools (e.g. create/query) often mark create-only fields such as
    content as globally required. Project plans then correctly make them optional
    for query, and semantic review deadlocks because repairs cannot rewrite
    AgentSpec. Narrow required here so plan and spec agree; enforce create-time
    non-empty checks in implementation_requirements instead.
    """
    tools = agent_spec.get("tools")
    if not isinstance(tools, list):
        return agent_spec
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        schema = tool.get("input_schema")
        if not isinstance(schema, dict):
            continue
        properties = schema.get("properties")
        required = schema.get("required")
        if not isinstance(properties, dict) or not isinstance(required, list):
            continue
        if "action" not in properties:
            continue
        actions = _action_values(schema)
        has_read = bool(actions & _READ_ACTIONS) if actions else True
        has_write = bool(actions & _WRITE_ACTIONS) if actions else True
        if not (has_read and has_write):
            continue
        schema["required"] = [
            name
            for name in required
            if name not in _ACTION_CONDITIONAL_PAYLOAD_FIELDS
        ]
    return align_path_derived_required_fields(agent_spec)


def align_agent_spec_with_request(request: str, agent_spec: dict[str, Any]) -> dict[str, Any]:
    """Resolve recurring approval-scope deadlocks before planning.

    When the user requires approval only for customer modification/deletion,
    gate only those customer mutate tools. Create/follow-up/report tools stay
    ungated. approval_token stays optional on gated tools and is stripped from
    ungated schemas. Per-tool requires_approval is authoritative for gating;
    runtime.require_approval_for_side_effects means the runtime supports gates.
    Also narrow action-conditional required fields on multi-action tools.

    When the user explicitly forbids approve/token workflows, or the request is a
    local doc-QA MVP that never asked for approval, force every tool ungated and
    strip approval_token fields — otherwise side_effects ingest tools invent an
    approve CLI and black-box acceptance dies on approval harness cases.

    Local KB-QA: search tool outputs are overwritten from
    ``kb_qa_canonical_contract`` so AgentSpec and ProjectPlan share one key set.
    """
    from backend.app.schemas.kb_qa_canonical_contract import (
        align_agent_spec_to_canonical,
    )

    agent_spec = align_agent_spec_to_canonical(request, agent_spec)
    tools = agent_spec.get("tools")
    if not isinstance(tools, list):
        return agent_spec
    if approval_gate_not_requested(request):
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            tool["requires_approval"] = False
            _strip_approval_token(tool)
        return align_conditional_required_fields(agent_spec)
    customer_mutate_only = approval_scoped_to_customer_mutations(request)
    mutate_only = approval_scoped_to_mutations(request)
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        name = str(tool.get("name") or "")
        if customer_mutate_only:
            if _looks_like_customer_mutate_tool(name) or _multi_action_customer_tool_can_mutate(
                tool
            ):
                tool["requires_approval"] = True
                _drop_required_approval_token(tool)
            else:
                tool["requires_approval"] = False
                _strip_approval_token(tool)
        elif mutate_only and _looks_like_create_tool(name):
            tool["requires_approval"] = False
            _strip_approval_token(tool)
        else:
            _drop_required_approval_token(tool)
    return align_conditional_required_fields(agent_spec)


_FORBIDDEN_APPROVAL_FILE_NAMES = frozenset({
    "approval.py",
    "approvals.py",
    "test_approval.py",
    "test_approvals.py",
})


def is_forbidden_approval_plan_path(path: str) -> bool:
    """True for approval.py / test_approval.py style plan paths."""
    name = str(path or "").replace("\\", "/").rsplit("/", 1)[-1].casefold()
    return name in _FORBIDDEN_APPROVAL_FILE_NAMES


_APPROVAL_ARTIFACT_TOKENS = (
    "approval_token",
    "approve <",
    "approve命令",
    "审批导出",
    "approvalmanager",
    "approval.py",
    "approve/token",
)


def _text_mentions_approval_artifact(text: str) -> bool:
    lowered = text.casefold()
    return any(token in lowered for token in _APPROVAL_ARTIFACT_TOKENS)


def strip_forbidden_approval_plan_artifacts(project_plan: dict[str, Any]) -> dict[str, Any]:
    """Remove approval modules/deps when the user forbade approve/token flows.

    Repair attempts often delete approval.py incompletely and leave
    main.py -> approval.py dangling dependencies that fail ProjectPlan validation.
    Also strip approval_token interface claims and approval-only acceptance criteria
    so semantic review does not keep blocking on leftover forbidden scope.
    """
    if not isinstance(project_plan, dict):
        return project_plan
    files = project_plan.get("files")
    if not isinstance(files, list):
        return project_plan

    kept: list[Any] = []
    removed_paths: set[str] = set()
    for file in files:
        if not isinstance(file, dict):
            kept.append(file)
            continue
        path = str(file.get("path") or "")
        if is_forbidden_approval_plan_path(path):
            removed_paths.add(path.casefold())
            continue
        file = dict(file)
        depends = file.get("depends_on")
        if isinstance(depends, list):
            file["depends_on"] = [
                item
                for item in depends
                if str(item).casefold() not in removed_paths
                and not is_forbidden_approval_plan_path(str(item))
            ]
        interfaces = file.get("interfaces")
        if isinstance(interfaces, list):
            cleaned_interfaces: list[Any] = []
            for interface in interfaces:
                if not isinstance(interface, dict):
                    cleaned_interfaces.append(interface)
                    continue
                blob = " ".join(
                    str(interface.get(key) or "")
                    for key in ("name", "signature", "description")
                )
                if _text_mentions_approval_artifact(blob):
                    continue
                cleaned_interfaces.append(interface)
            file["interfaces"] = cleaned_interfaces
        requirements = file.get("implementation_requirements")
        if isinstance(requirements, list):
            filtered_requirements = [
                item
                for item in requirements
                if not (isinstance(item, str) and _text_mentions_approval_artifact(item))
            ]
            file["implementation_requirements"] = filtered_requirements or [
                "Implement declared interfaces without approve/token approval-export workflows."
            ]
        kept.append(file)

    # Second pass: drop deps that pointed at removed files discovered mid-loop.
    cleaned: list[Any] = []
    for file in kept:
        if not isinstance(file, dict):
            cleaned.append(file)
            continue
        depends = file.get("depends_on")
        if isinstance(depends, list) and removed_paths:
            file = dict(file)
            file["depends_on"] = [
                item for item in depends if str(item).casefold() not in removed_paths
            ]
        cleaned.append(file)
    project_plan = dict(project_plan)
    project_plan["files"] = cleaned

    criteria = project_plan.get("acceptance_criteria")
    if isinstance(criteria, list):
        filtered = [
            item
            for item in criteria
            if not (isinstance(item, str) and _text_mentions_approval_artifact(item))
        ]
        if filtered:
            project_plan["acceptance_criteria"] = filtered

    return project_plan


def align_development_plan_with_spec(
    plan: dict[str, Any],
    agent_spec: dict[str, Any],
) -> dict[str, Any]:
    """Keep Planner tool_requirements consistent with the aligned AgentSpec.

    Stale development_plan text often still requires approval_token as a mandatory
    input after AgentSpec alignment made it optional (or removed it). Semantic
    review then blocks on plan-vs-spec contradiction that repairs cannot fix
    because development_plan is treated as input context.
    """
    tools = agent_spec.get("tools")
    if not isinstance(tools, list) or not isinstance(plan, dict):
        return plan
    by_name: dict[str, dict[str, Any]] = {}
    for tool in tools:
        if isinstance(tool, dict) and tool.get("name"):
            by_name[str(tool["name"])] = tool

    requirements = plan.get("tool_requirements")
    if not isinstance(requirements, list):
        return plan

    for req in requirements:
        if not isinstance(req, dict):
            continue
        name = str(req.get("name") or "")
        tool = by_name.get(name)
        if tool is None:
            continue
        gated = tool.get("requires_approval") is True
        schema = tool.get("input_schema") if isinstance(tool.get("input_schema"), dict) else {}
        properties = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        has_token = "approval_token" in properties

        input_reqs = req.get("input_requirements")
        if isinstance(input_reqs, list):
            if gated and has_token:
                # Keep token listed as an optional capability, never as the only gate story.
                if "approval_token" not in input_reqs:
                    input_reqs.append("approval_token")
            else:
                req["input_requirements"] = [item for item in input_reqs if item != "approval_token"]

        fields = req.get("input_fields")
        if isinstance(fields, list):
            cleaned_fields: list[Any] = []
            found_token = False
            for field in fields:
                if not isinstance(field, dict):
                    cleaned_fields.append(field)
                    continue
                if str(field.get("name") or "") == "approval_token":
                    found_token = True
                    if gated and has_token:
                        field = {**field, "required": False}
                        cleaned_fields.append(field)
                    continue
                cleaned_fields.append(field)
            if gated and has_token and not found_token:
                cleaned_fields.append(
                    {
                        "name": "approval_token",
                        "type": "string",
                        "description": "Optional token returned after human approval.",
                        "required": False,
                    }
                )
            req["input_fields"] = cleaned_fields

        description = str(req.get("description") or "")
        if gated and has_token:
            # Soften mandatory-token wording that contradicts optional schema.
            for phrase in (
                "必须提供有效的 approval_token",
                "必须提供 approval_token",
                "requires a valid approval_token",
                "must provide approval_token",
            ):
                if phrase in description:
                    description = description.replace(
                        phrase,
                        "update/delete 无 approval_token 时创建待审批并返回 pending_approval；"
                        "持有效 optional approval_token 后执行变更",
                    )
            req["description"] = description
        elif "approval_token" in description:
            req["description"] = description.replace("approval_token", "approval flow")

    return plan


def approval_policy_notes(request: str, agent_spec: dict[str, Any]) -> dict[str, Any]:
    """Explicit policy payload injected into planning/repair prompts."""
    tools = agent_spec.get("tools") if isinstance(agent_spec.get("tools"), list) else []
    gated = [
        str(tool.get("name"))
        for tool in tools
        if isinstance(tool, dict) and tool.get("requires_approval") is True
    ]
    ungated = [
        str(tool.get("name"))
        for tool in tools
        if isinstance(tool, dict)
        and tool.get("name")
        and tool.get("requires_approval") is not True
    ]
    forbidden = approval_gate_not_requested(request)
    customer_mutate_only = approval_scoped_to_customer_mutations(request)
    mutate_only = approval_scoped_to_mutations(request)
    scope = "follow_agent_spec_flags"
    if forbidden:
        scope = (
            "approval_explicitly_forbidden"
            if approval_explicitly_forbidden(request)
            else "approval_not_requested_local_doc_qa"
        )
        gated = []
        ungated = [
            str(tool.get("name"))
            for tool in tools
            if isinstance(tool, dict) and tool.get("name")
        ]
    elif customer_mutate_only:
        scope = "customer_modification_and_deletion_only"
    elif mutate_only:
        scope = "modification_and_deletion_only"
    rules = [
        "Treat this aligned AgentSpec as authoritative for requires_approval.",
        "Gate ONLY tools listed in gated_tools. All other tools must stay ungated.",
        "Do not reintroduce approval for follow-up/report/create tools when they are ungated.",
        "If a gated tool is multi-action (action=create/query/update/delete), keep "
        "requires_approval=true on the tool and enforce action-conditional gating in "
        "implementation: create/query execute immediately without a token; update/delete "
        "without approval_token create a pending request and return pending_approval; "
        "with a valid token execute the mutation. Do not invent a second parallel approval "
        "design that omits approval_token from the schema while still claiming gating.",
        "approval_token must remain optional in gated tool schemas so the first call can create a pending request.",
        "runtime.require_approval_for_side_effects means approval infrastructure exists; "
        "actual gating is driven solely by per-tool requires_approval.",
        "description/architecture_summary/acceptance_criteria/approval.py/registry/tests "
        "must all list the same gated_tools set — never a broader set. "
        "If user_approval_scope requires customer mutate approval, gated_tools must not be empty.",
        "Every file (especially approval/registry/tests) must obey the same single approval rule.",
        "Pending-action replay must be complete in one plan: either store full tool_name+arguments "
        "in pending state, or provide get_approval_by_id(request_id) that returns payload_json, "
        "never only an id without a retrieval path.",
        "Storage helpers that only return status=pending records are insufficient when the "
        "tool later needs status=approved; prefer get_latest_approval/get_approval_by_id that "
        "return status and payload, then branch in the tool.",
        "Approval validation must be callable with only approval_token from the tool schema: "
        "prefer validate_approval(token) that looks up request_id internally, or encode "
        "request_id inside the token (e.g. '<request_id>:<secret>') and parse it in the tool. "
        "Do not require a separate request_id tool argument unless it is also in input_schema.",
    ]
    if forbidden:
        rules = [
            "user_approval_scope=approval_explicitly_forbidden: the user forbade "
            "approve/token approval-export workflows. gated_tools MUST stay empty.",
            "Do NOT create approval.py, tests/test_approval.py, approve CLI commands, "
            "or approval_token fields on export/triage/batch/draft tools.",
            "Soft human-review language (draft for manual review before sending) is advisory "
            "only — it does not authorize an approval_token gate.",
            "runtime.require_approval_for_side_effects may remain true as platform capability, "
            "but no tool in this project may set requires_approval=true.",
            "Strip any leftover depends_on edges to approval.py when removing approval files.",
        ] + rules
    return {
        "user_approval_scope": scope,
        "gated_tools": gated,
        "ungated_tools": ungated,
        "rules": rules,
    }
