from __future__ import annotations

from copy import deepcopy

import pytest
from pydantic import ValidationError

from backend.app.schemas.task_decomposition import TaskDecomposition
from backend.tests.test_project_planning_service import model_project_plan as model_project_plan


@pytest.fixture
def proposal(model_project_plan):
    plan = deepcopy(model_project_plan)
    target = next(file for file in plan["files"] if file["path"] == "custom_logic.py")
    target["depends_on"] = ["worker.py"]
    plan["files"].append(
        {
            "path": "worker.py",
            "kind": "source",
            "purpose": "Implement the transformation.",
            "implementation_requirements": ["Transform input."],
        }
    )
    return {
        "target_path": "custom_logic.py",
        "rationale": "Separate implementation from the public interface.",
        "subtask_paths": ["worker.py"],
        "revised_plan": plan,
    }


def test_valid_proposal(proposal):
    result = TaskDecomposition.model_validate(proposal)
    assert result.target_path == "custom_logic.py"
    assert result.subtask_paths == ["worker.py"]
    assert TaskDecomposition.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize("path", ["../worker.py", "/worker.py", "C:/worker.py", "CON.py"])
@pytest.mark.parametrize("field", ["target_path", "subtask_paths"])
def test_invalid_path(proposal, path, field):
    proposal[field] = [path] if field == "subtask_paths" else path
    with pytest.raises(ValidationError):
        TaskDecomposition.model_validate(proposal)


@pytest.mark.parametrize(
    "paths",
    [
        [],
        ["worker.py"] * 2,
        ["worker.py", "WORKER.py"],
        ["worker.py"] * 6,
        ["custom_logic.py"],
        ["missing.py"],
        ["README.md"],
        ["tests/test_custom_logic.py"],
    ],
)
def test_invalid_subtasks(proposal, paths):
    proposal["subtask_paths"] = paths
    with pytest.raises(ValidationError):
        TaskDecomposition.model_validate(proposal)


@pytest.mark.parametrize("path", ["missing.py", "README.md", "tests/test_custom_logic.py"])
def test_invalid_target(proposal, path):
    proposal["target_path"] = path
    with pytest.raises(ValidationError):
        TaskDecomposition.model_validate(proposal)


def test_unreachable_subtask(proposal):
    proposal["revised_plan"]["files"][1]["depends_on"] = []
    with pytest.raises(ValidationError, match="dependency of the target"):
        TaskDecomposition.model_validate(proposal)


def test_transitive_subtask(proposal):
    plan = proposal["revised_plan"]
    plan["files"][-1]["depends_on"] = ["helper.py"]
    plan["files"].append(
        {
            "path": "helper.py",
            "kind": "source",
            "purpose": "Helper.",
            "implementation_requirements": ["Provide helper behavior."],
        }
    )
    proposal["subtask_paths"].append("helper.py")
    assert len(TaskDecomposition.model_validate(proposal).subtask_paths) == 2


@pytest.mark.parametrize("rationale", ["", "   ", "x" * 4001])
def test_invalid_rationale(proposal, rationale):
    proposal["rationale"] = rationale
    with pytest.raises(ValidationError):
        TaskDecomposition.model_validate(proposal)


def test_unknown_field(proposal):
    proposal["approved"] = True
    with pytest.raises(ValidationError):
        TaskDecomposition.model_validate(proposal)


def test_invalid_nested_plan(proposal):
    proposal["revised_plan"]["entrypoint"] = "missing.py"
    with pytest.raises(ValidationError):
        TaskDecomposition.model_validate(proposal)
