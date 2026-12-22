from __future__ import annotations

from copy import deepcopy
from dataclasses import FrozenInstanceError

import pytest
from pydantic import ValidationError

from backend.app.agents.generator.project_plan_consistency import (
    ConsistencyIssueCode,
    ProjectPlanConsistencyError,
    ProjectPlanConsistencyIssue,
    ProjectPlanConsistencyResult,
    ProjectPlanConsistencyValidator,
)
from backend.app.schemas.project_plan import ProjectPlan
from backend.tests.test_project_planning_service import (
    model_project_plan as model_project_plan,
)


@pytest.fixture
def project_plan(model_project_plan):
    return ProjectPlan.model_validate(model_project_plan)


def make_interface(
    name="run",
    signature="run(value: str) -> str",
):
    return {
        "name": name,
        "signature": signature,
        "description": "Implement a public interface.",
    }


def make_plan(
    project_plan,
    *,
    interfaces=None,
    extra_files=None,
):
    payload = project_plan.model_dump(mode="json")

    if interfaces is not None:
        payload["files"][1]["interfaces"] = interfaces

    if extra_files:
        payload["files"].extend(extra_files)

    return ProjectPlan.model_validate(payload)


def make_file(
    path,
    *,
    kind="source",
    interfaces=None,
):
    return {
        "path": path,
        "kind": kind,
        "purpose": "Implement project functionality.",
        "implementation_requirements": [
            "Implement the planned behavior.",
        ],
        "interfaces": interfaces or [],
    }


def analyze(project_plan):
    return ProjectPlanConsistencyValidator.analyze(project_plan)


def test_valid_project_plan(project_plan):
    result = analyze(project_plan)

    assert isinstance(
        result,
        ProjectPlanConsistencyResult,
    )

    assert result.passed
    assert result.issue_count == 0
    assert result.issues == ()
    assert result.project_name == "custom_agent"


def test_validate_valid_plan(project_plan):
    assert ProjectPlanConsistencyValidator.validate(project_plan) is None


def test_collect_issues_valid_plan(project_plan):
    assert ProjectPlanConsistencyValidator.collect_issues(project_plan) == ()


@pytest.mark.parametrize(
    "signature",
    [
        "run(value: str) -> str",
        "def run(value: str) -> str",
        "def run(value: str) -> str:",
        "def run(value: str) -> str: ...",
        "def run(value: str) -> str: pass",
        "def run(value: str) -> str:\n    pass",
        "async def run(value: str) -> str",
        "async def run(value: str) -> str: ...",
        "run()",
        "run(*args, **kwargs)",
        "run(value, /, *, option=True)",
        "run(value: list[str]) -> dict[str, int]",
        "run(value: str | None = None) -> str",
        "run(value: 'CustomType') -> 'Result'",
        "run(\n    value: str,\n) -> str",
    ],
)
def test_valid_function_signatures(
    project_plan,
    signature,
):
    plan = make_plan(
        project_plan,
        interfaces=[
            make_interface(
                signature=signature,
            )
        ],
    )

    assert analyze(plan).passed


@pytest.mark.parametrize(
    "signature",
    [
        "class Agent",
        "class Agent:",
        "class Agent: ...",
        "class Agent(BaseAgent)",
        "class Agent(BaseAgent): ...",
        "class Agent:\n    pass",
    ],
)
def test_valid_class_signatures(
    project_plan,
    signature,
):
    plan = make_plan(
        project_plan,
        interfaces=[
            make_interface(
                name="Agent",
                signature=signature,
            )
        ],
    )

    assert analyze(plan).passed


@pytest.mark.parametrize(
    "name",
    [
        "123run",
        "run-agent",
        "run agent",
        "agent.run",
        "class",
        "return",
        "None",
        "True",
    ],
)
def test_invalid_interface_names(
    project_plan,
    name,
):
    plan = make_plan(
        project_plan,
        interfaces=[make_interface(name=name)],
    )

    result = analyze(plan)

    assert not result.passed
    assert result.issue_count == 1

    assert result.issues[0].code == ConsistencyIssueCode.INVALID_INTERFACE_NAME


@pytest.mark.parametrize(
    "signature",
    [
        "run(value: str",
        "run(value, value)",
        "run(value=1, required)",
        "run(**kwargs, value)",
        "def run(value: str) ->",
        "run(value: str) -> str ???",
        "def run():\n    break",
        "def run():\n    pass\ndef other():\n    pass",
        "def run():\n    pass\nx = 1",
        "def run():\n    pass\nimport os",
        "return value",
        "run",
    ],
)
def test_invalid_interface_signatures(
    project_plan,
    signature,
):
    plan = make_plan(
        project_plan,
        interfaces=[
            make_interface(
                signature=signature,
            )
        ],
    )

    result = analyze(plan)

    assert not result.passed
    assert result.issue_count == 1

    assert result.issues[0].code == ConsistencyIssueCode.INVALID_INTERFACE_SIGNATURE


def test_function_name_mismatch(project_plan):
    plan = make_plan(
        project_plan,
        interfaces=[
            make_interface(
                name="run",
                signature="execute(value: str) -> str",
            )
        ],
    )

    result = analyze(plan)

    assert not result.passed

    assert result.issues[0].code == ConsistencyIssueCode.INTERFACE_NAME_MISMATCH

    assert "execute" in result.issues[0].message


def test_class_name_mismatch(project_plan):
    plan = make_plan(
        project_plan,
        interfaces=[
            make_interface(
                name="Agent",
                signature="class Assistant: ...",
            )
        ],
    )

    assert analyze(plan).issues[0].code == ConsistencyIssueCode.INTERFACE_NAME_MISMATCH


def test_multiple_interfaces(project_plan):
    plan = make_plan(
        project_plan,
        interfaces=[
            make_interface(),
            make_interface(
                name="validate",
                signature="validate(value: str) -> bool",
            ),
            make_interface(
                name="Agent",
                signature="class Agent: ...",
            ),
        ],
    )

    assert analyze(plan).passed


def test_same_interface_in_different_files(
    project_plan,
):
    plan = make_plan(
        project_plan,
        extra_files=[
            make_file(
                "another_module.py",
                interfaces=[make_interface()],
            )
        ],
    )

    assert analyze(plan).passed


def test_unicode_interface_name(project_plan):
    plan = make_plan(
        project_plan,
        interfaces=[
            make_interface(
                name="处理",
                signature="处理(value: str) -> str",
            )
        ],
    )

    assert analyze(plan).passed


def test_normalized_interface_conflict(
    project_plan,
):
    plan = make_plan(
        project_plan,
        interfaces=[
            make_interface(
                name="K",
                signature="K()",
            ),
            make_interface(
                name="K",
                signature="K()",
            ),
        ],
    )

    result = analyze(plan)

    assert not result.passed

    assert result.issues[0].code == ConsistencyIssueCode.NORMALIZED_INTERFACE_CONFLICT


@pytest.mark.parametrize(
    ("path", "kind"),
    [
        ("config.json", "config"),
        ("settings.yaml", "config"),
        ("docs/guide.md", "documentation"),
        ("resources/data.txt", "resource"),
        ("requirements.txt", "dependency"),
    ],
)
def test_non_python_interface_rejected(
    project_plan,
    path,
    kind,
):
    plan = make_plan(
        project_plan,
        extra_files=[
            make_file(
                path,
                kind=kind,
                interfaces=[make_interface()],
            )
        ],
    )

    result = analyze(plan)

    assert not result.passed
    assert result.issues[0].path == path

    assert result.issues[0].code == ConsistencyIssueCode.NON_PYTHON_INTERFACE


def test_non_python_file_without_interface(
    project_plan,
):
    plan = make_plan(
        project_plan,
        extra_files=[
            make_file(
                "config.json",
                kind="config",
            )
        ],
    )

    assert analyze(plan).passed


def test_root_module_package_conflict(
    project_plan,
):
    plan = make_plan(
        project_plan,
        extra_files=[
            make_file("engine.py"),
            make_file("engine/__init__.py"),
        ],
    )

    result = analyze(plan)

    assert not result.passed

    assert result.issues[0].code == ConsistencyIssueCode.MODULE_PACKAGE_CONFLICT

    assert result.issues[0].path == "engine.py"


def test_nested_module_package_conflict(
    project_plan,
):
    plan = make_plan(
        project_plan,
        extra_files=[
            make_file("src/engine.py"),
            make_file("src/engine/__init__.py"),
        ],
    )

    result = analyze(plan)

    assert not result.passed

    assert result.issues[0].code == ConsistencyIssueCode.MODULE_PACKAGE_CONFLICT


def test_case_insensitive_package_conflict(
    project_plan,
):
    plan = make_plan(
        project_plan,
        extra_files=[
            make_file("Engine.py"),
            make_file("engine/__init__.py"),
        ],
    )

    assert analyze(plan).issues[0].code == ConsistencyIssueCode.MODULE_PACKAGE_CONFLICT


def test_distinct_module_locations(
    project_plan,
):
    plan = make_plan(
        project_plan,
        extra_files=[
            make_file("first/engine.py"),
            make_file("second/engine/__init__.py"),
        ],
    )

    assert analyze(plan).passed


def test_valid_package_structure(project_plan):
    plan = make_plan(
        project_plan,
        extra_files=[
            make_file("engine/__init__.py"),
            make_file("engine/core.py"),
            make_file("engine/utils.py"),
        ],
    )

    assert analyze(plan).passed


def test_namespace_directory_not_rejected(
    project_plan,
):
    plan = make_plan(
        project_plan,
        extra_files=[
            make_file("engine.py"),
            make_file("engine/helpers.py"),
        ],
    )

    assert analyze(plan).passed


def test_multiple_issues_collected(project_plan):
    plan = make_plan(
        project_plan,
        interfaces=[
            make_interface(
                name="invalid-name",
            ),
            make_interface(
                name="execute",
                signature="run()",
            ),
        ],
        extra_files=[
            make_file("engine.py"),
            make_file("engine/__init__.py"),
        ],
    )

    result = analyze(plan)

    assert result.issue_count == 3

    assert {issue.code for issue in result.issues} == {
        ConsistencyIssueCode.INVALID_INTERFACE_NAME,
        ConsistencyIssueCode.INTERFACE_NAME_MISMATCH,
        ConsistencyIssueCode.MODULE_PACKAGE_CONFLICT,
    }


def test_validation_error_preserves_result(
    project_plan,
):
    plan = make_plan(
        project_plan,
        interfaces=[
            make_interface(
                signature="run(value, value)",
            )
        ],
    )

    with pytest.raises(ProjectPlanConsistencyError) as caught:
        ProjectPlanConsistencyValidator.validate(plan)

    assert not caught.value.result.passed
    assert caught.value.result.issue_count == 1

    assert "invalid_interface_signature" in str(caught.value)


def test_issue_payload():
    issue = ProjectPlanConsistencyIssue(
        code=ConsistencyIssueCode.INTERFACE_NAME_MISMATCH,
        path="logic.py",
        message="Interface names do not match.",
        interface_name="run",
    )

    assert issue.to_payload() == {
        "code": "interface_name_mismatch",
        "path": "logic.py",
        "message": "Interface names do not match.",
        "interface_name": "run",
    }


def test_issue_feedback():
    issue = ProjectPlanConsistencyIssue(
        code=ConsistencyIssueCode.INVALID_INTERFACE_NAME,
        path="logic.py",
        message="Invalid name.",
        interface_name="run-agent",
    )

    assert issue.to_feedback() == ("[invalid_interface_name] logic.py::run-agent: Invalid name.")


def test_result_payload(project_plan):
    result = analyze(project_plan)

    assert result.to_payload() == {
        "project_name": "custom_agent",
        "passed": True,
        "issue_count": 0,
        "issues": [],
    }


def test_result_feedback(project_plan):
    plan = make_plan(
        project_plan,
        interfaces=[
            make_interface(
                signature="run(value, value)",
            )
        ],
    )

    result = analyze(plan)

    assert "custom_logic.py::run" in result.to_feedback()

    assert "[invalid_interface_signature]" in result.to_feedback()


def test_result_is_immutable(project_plan):
    result = analyze(project_plan)

    with pytest.raises(FrozenInstanceError):
        result.project_name = "changed"


def test_issue_is_immutable():
    issue = ProjectPlanConsistencyIssue(
        code=ConsistencyIssueCode.INVALID_INTERFACE_NAME,
        path="logic.py",
        message="Invalid name.",
    )

    with pytest.raises(FrozenInstanceError):
        issue.path = "changed.py"


def test_input_plan_not_modified(project_plan):
    snapshot = deepcopy(project_plan.model_dump(mode="json"))

    analyze(project_plan)

    assert project_plan.model_dump(mode="json") == snapshot


def test_mutated_invalid_plan_revalidated(
    project_plan,
):
    project_plan.entrypoint = "missing.py"

    with pytest.raises(ValidationError):
        analyze(project_plan)


@pytest.mark.parametrize(
    "invalid_plan",
    [
        None,
        {},
        [],
        "invalid",
        123,
    ],
)
def test_invalid_plan_type(invalid_plan):
    with pytest.raises(TypeError):
        analyze(invalid_plan)


def test_signature_is_never_executed(
    project_plan,
    tmp_path,
):
    target = tmp_path / "unexpected.txt"

    signature = f"def run(value=open({str(target)!r}, 'w')): ..."

    plan = make_plan(
        project_plan,
        interfaces=[
            make_interface(
                signature=signature,
            )
        ],
    )

    assert analyze(plan).passed

    assert not target.exists()


def test_deterministic_result(project_plan):
    plan = make_plan(
        project_plan,
        interfaces=[
            make_interface(
                name="invalid-name",
            ),
            make_interface(
                name="execute",
                signature="run()",
            ),
        ],
    )

    first = analyze(plan)
    second = analyze(plan)

    assert first == second
    assert first.to_payload() == second.to_payload()


def test_quality_rules_not_duplicated(
    project_plan,
):
    payload = project_plan.model_dump(mode="json")

    payload["files"] = [
        file
        for file in payload["files"]
        if file["kind"]
        not in {
            "test",
            "documentation",
        }
    ]

    plan = ProjectPlan.model_validate(payload)

    # Missing tests and documentation are handled by
    # ProjectPlanQualityValidator, not this validator.
    assert analyze(plan).passed


def test_owned_method_contract(project_plan):
    plan = make_plan(
        project_plan,
        interfaces=[
            make_interface("Engine", "class Engine"),
            make_interface("Engine.run", "def run(self, value: str) -> str"),
            make_interface("Engine.create", "@classmethod\ndef create(cls)"),
        ],
    )
    assert analyze(plan).passed


def test_unimplemented_claimed_capability_is_rejected(project_plan):
    payload = project_plan.model_dump(mode="json")
    payload["architecture_summary"] = (
        "A gated crm_sync_apply tool imports pulled records locally."
    )
    payload["acceptance_criteria"] = [
        "All tools including crm_sync_apply are registered and tested.",
        "Application starts successfully.",
    ]
    plan = ProjectPlan.model_validate(payload)
    result = analyze(plan)
    assert not result.passed
    assert any(
        issue.code == ConsistencyIssueCode.UNIMPLEMENTED_CLAIMED_CAPABILITY
        for issue in result.issues
    )


def test_claimed_capability_accepted_when_file_mentions_it(project_plan):
    payload = project_plan.model_dump(mode="json")
    payload["architecture_summary"] = (
        "A gated crm_sync_apply tool imports pulled records locally."
    )
    payload["acceptance_criteria"] = [
        "crm_sync_apply imports pulled records idempotently.",
    ]
    payload["files"].append(
        {
            "path": "sync_service.py",
            "kind": "source",
            "purpose": "Implement CRM sync apply.",
            "implementation_requirements": [
                "Expose crm_sync_apply for gated local import.",
            ],
            "interfaces": [
                {
                    "name": "apply",
                    "signature": "def apply(payload: dict) -> dict",
                    "description": "Apply remote records locally.",
                }
            ],
            "depends_on": ["custom_logic.py"],
        }
    )
    plan = ProjectPlan.model_validate(payload)
    assert analyze(plan).passed
