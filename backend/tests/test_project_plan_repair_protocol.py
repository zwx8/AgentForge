from copy import deepcopy
import json
import pytest
from backend.app.schemas.project_plan import ProjectPlan
from backend.app.agents.generator.project_plan_repair import ProjectPlanRepair
from backend.app.agents.generator.project_planning_service import ProjectPlanningService
from backend.tests.test_project_planning_service import FakeLLMClient, agent_spec, development_plan, model_project_plan


def test_project_plan_patch_preserves_other_files(model_project_plan):
    base = ProjectPlan.model_validate(model_project_plan)
    replacement = base.files[0].model_dump(mode="json")
    replacement["purpose"] = "A corrected entrypoint purpose."
    result = ProjectPlanRepair(replace_files=[replacement]).apply(base)
    assert result.files[1:] == base.files[1:]
    assert base.model_dump(mode="json") == ProjectPlan.model_validate(model_project_plan).model_dump(mode="json")
    assert result.files[0].purpose == replacement["purpose"]


def test_project_plan_patch_rejects_unknown_target(model_project_plan):
    base = ProjectPlan.model_validate(model_project_plan)
    with pytest.raises(ValueError):
        ProjectPlanRepair(remove_files=["missing.py"]).apply(base)
    with pytest.raises(ValueError):
        ProjectPlanRepair().apply(base)


def test_project_plan_remove_prunes_inbound_depends_on(model_project_plan):
    """Removing a file must not leave Unknown file dependency edges."""
    data = deepcopy(model_project_plan)
    data["files"].append(
        {
            "path": "approval.py",
            "kind": "source",
            "purpose": "Issue approval tokens.",
            "implementation_requirements": ["Create ApprovalManager."],
            "interfaces": [
                {
                    "name": "issue_token",
                    "signature": "issue_token(request_id: str) -> str",
                    "description": "Return approval_token.",
                }
            ],
            "depends_on": [],
        }
    )
    data["files"][0]["depends_on"] = ["custom_logic.py", "approval.py"]
    base = ProjectPlan.model_validate(data)
    result = ProjectPlanRepair(remove_files=["approval.py"]).apply(base)
    paths = {file.path for file in result.files}
    assert "approval.py" not in paths
    main = next(file for file in result.files if file.path == "main.py")
    assert main.depends_on == ["custom_logic.py"]


def test_forbidden_approval_repair_survives_dangling_approval_edge(
    agent_spec,
    development_plan,
    model_project_plan,
):
    """User forbade approve/token; repair removing approval.py must still converge."""
    tainted = deepcopy(model_project_plan)
    tainted["files"].append(
        {
            "path": "approval.py",
            "kind": "source",
            "purpose": "Issue approval tokens.",
            "implementation_requirements": ["Create ApprovalManager."],
            "depends_on": [],
        }
    )
    tainted["files"][0]["depends_on"] = ["custom_logic.py", "approval.py"]
    tainted["files"][0]["purpose"] = "CLI entrypoint without approve command."
    tainted["acceptance_criteria"] = [
        "Application starts successfully.",
        "Custom behavior works correctly.",
        "Automated tests pass.",
    ]
    # First response: tainted full plan (will be stripped / may still fail quality).
    # Second: repair that only removes approval.py (historically left dangling dep).
    clean = deepcopy(model_project_plan)
    client = FakeLLMClient(
        [
            tainted,
            {"remove_files": ["approval.py"]},
            clean,
        ]
    )
    request = (
        "Build a custom Agent. 说明：回复草稿仅供人工审阅后发送，"
        "不要实现 approve/token 审批导出流程。"
    )
    result = ProjectPlanningService(
        client,
        enforce_quality=True,
        max_attempts=3,
    ).generate(request=request, plan=development_plan, agent_spec=agent_spec)
    paths = {file.path for file in result.files}
    assert "approval.py" not in paths
    main = next(file for file in result.files if file.path == "main.py")
    assert "approval.py" not in main.depends_on


def test_project_plan_invalid_patch_retains_candidate(agent_spec, development_plan, model_project_plan):
    invalid = deepcopy(model_project_plan)
    invalid["files"][2]["kind"] = "source"
    client = FakeLLMClient([invalid, {"remove_files": ["missing.py"]}, {"replace_files": [model_project_plan["files"][2]]}])
    result = ProjectPlanningService(client, enforce_quality=True, max_attempts=3).generate(request="Build a custom Agent.", plan=development_plan, agent_spec=agent_spec)
    assert result == ProjectPlan.model_validate(model_project_plan)
    for call in client.calls[1:]:
        assert call["json_schema"] == ProjectPlanRepair.model_json_schema()
        payload = json.loads(call["messages"][1]["content"])
        assert payload["previous_project_plan"] == invalid
        assert "must use kind 'test'" in payload["previous_validation_feedback"]
        assert "Return a complete corrected ProjectPlan" not in payload["previous_validation_feedback"]
