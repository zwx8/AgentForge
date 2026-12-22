from __future__ import annotations

from copy import deepcopy

import pytest
from pydantic import ValidationError

from backend.app.schemas.project_plan import (
    ProjectFileKind,
    ProjectPlan,
    validate_project_path,
)


@pytest.fixture
def valid_plan():
    return {
        "schema_version": "1.0",
        "project_name": "custom_agent",
        "description": "A dynamically planned Agent.",
        "architecture_summary": ("A modular Python application with independent business logic."),
        "entrypoint": "main.py",
        "files": [
            {
                "path": "main.py",
                "kind": "source",
                "purpose": "Application entrypoint.",
                "implementation_requirements": ["Start the Agent."],
                "depends_on": ["agent.py"],
            },
            {
                "path": "agent.py",
                "kind": "source",
                "purpose": "Implement Agent behavior.",
                "implementation_requirements": [
                    "Process user input.",
                    "Return a result.",
                ],
                "interfaces": [
                    {
                        "name": "run",
                        "signature": ("run(user_input: str) -> str"),
                        "description": "Run the Agent.",
                    }
                ],
                "depends_on": ["config.py"],
            },
            {
                "path": "config.py",
                "kind": "source",
                "purpose": "Load application settings.",
                "implementation_requirements": ["Read environment variables."],
            },
            {
                "path": "tests/test_agent.py",
                "kind": "test",
                "purpose": "Verify Agent behavior.",
                "implementation_requirements": ["Test normal user input."],
                "depends_on": ["agent.py"],
            },
            {
                "path": "requirements.txt",
                "kind": "dependency",
                "purpose": "Declare dependencies.",
                "implementation_requirements": ["List required Python packages."],
            },
            {
                "path": "README.md",
                "kind": "documentation",
                "purpose": "Document project usage.",
                "implementation_requirements": ["Explain installation and startup."],
            },
        ],
        "dependencies": [
            {
                "name": "python-dotenv",
                "version_constraint": ">=1.0,<2.0",
                "purpose": "Load environment variables.",
            }
        ],
        "acceptance_criteria": [
            "The application starts successfully.",
            "The Agent processes valid input.",
            "Automated tests pass.",
        ],
    }


def test_valid_project_plan(valid_plan):
    plan = ProjectPlan.model_validate(valid_plan)

    assert plan.project_name == "custom_agent"
    assert plan.entrypoint == "main.py"
    assert plan.file_count == 6


def test_source_file_filter(valid_plan):
    plan = ProjectPlan.model_validate(valid_plan)

    assert len(plan.source_files) == 3

    assert all(file.kind == ProjectFileKind.SOURCE for file in plan.source_files)


def test_test_file_filter(valid_plan):
    plan = ProjectPlan.model_validate(valid_plan)

    assert len(plan.test_files) == 1

    assert plan.test_files[0].path == "tests/test_agent.py"


def test_project_plan_json_roundtrip(valid_plan):
    plan = ProjectPlan.model_validate(valid_plan)

    restored = ProjectPlan.model_validate_json(plan.model_dump_json())

    assert restored == plan


def test_project_plan_json_schema():
    schema = ProjectPlan.model_json_schema()

    assert "files" in schema["properties"]
    assert "entrypoint" in schema["properties"]
    assert "dependencies" in schema["properties"]
    assert "acceptance_criteria" in schema["properties"]


@pytest.mark.parametrize(
    "path",
    [
        "main.py",
        "agent/core.py",
        "tests/test_agent.py",
        "README.md",
        ".env.example",
        "resources/example.json",
    ],
)
def test_valid_project_paths(path):
    assert validate_project_path(path) == path


@pytest.mark.parametrize(
    "path",
    [
        "",
        "/main.py",
        "../main.py",
        "agent/../main.py",
        "./main.py",
        "agent//main.py",
        "agent/",
        "C:/main.py",
        "agent\\main.py",
        "main.py:stream",
        "CON.py",
        "NUL.txt",
        "folder/COM1.py",
        "folder/LPT9.py",
        ".git/config",
        ".venv/main.py",
        "__pycache__/main.py",
        "folder./main.py",
        "folder /main.py",
        " main.py",
        "main.py ",
        "file?.py",
        "file\x00.py",
        "a" * 241,
    ],
)
def test_invalid_project_paths(path):
    with pytest.raises(ValueError):
        validate_project_path(path)


def test_duplicate_file_rejected(valid_plan):
    valid_plan["files"].append(deepcopy(valid_plan["files"][0]))

    with pytest.raises(
        ValidationError,
        match="Duplicate project file",
    ):
        ProjectPlan.model_validate(valid_plan)


def test_case_insensitive_file_conflict(valid_plan):
    duplicate = deepcopy(valid_plan["files"][0])

    duplicate["path"] = "MAIN.PY"

    valid_plan["files"].append(duplicate)

    with pytest.raises(
        ValidationError,
        match="Duplicate project file",
    ):
        ProjectPlan.model_validate(valid_plan)


def test_file_directory_conflict(valid_plan):
    valid_plan["files"].append(
        {
            "path": "agent.py/helper.py",
            "kind": "source",
            "purpose": "Conflicting file.",
            "implementation_requirements": ["Implement helper."],
        }
    )

    with pytest.raises(
        ValidationError,
        match="File/directory conflict",
    ):
        ProjectPlan.model_validate(valid_plan)


def test_missing_entrypoint_rejected(valid_plan):
    valid_plan["entrypoint"] = "missing.py"

    with pytest.raises(
        ValidationError,
        match="Entrypoint is not a planned file",
    ):
        ProjectPlan.model_validate(valid_plan)


def test_entrypoint_casing_rejected(valid_plan):
    valid_plan["entrypoint"] = "MAIN.PY"

    with pytest.raises(
        ValidationError,
        match="Entrypoint path casing mismatch",
    ):
        ProjectPlan.model_validate(valid_plan)


def test_non_source_entrypoint_rejected(valid_plan):
    valid_plan["entrypoint"] = "README.md"

    with pytest.raises(
        ValidationError,
        match="Entrypoint must be a Python source file",
    ):
        ProjectPlan.model_validate(valid_plan)


def test_sandbox_forbidden_package_dependency_rejected(valid_plan):
    valid_plan["dependencies"] = [
        {
            "name": "sentence-transformers",
            "version_constraint": ">=2.2.0",
            "purpose": "Local embeddings.",
        }
    ]

    with pytest.raises(
        ValidationError,
        match="forbidden in sandbox builds",
    ):
        ProjectPlan.model_validate(valid_plan)


def test_unknown_file_dependency(valid_plan):
    valid_plan["files"][0]["depends_on"] = ["unknown.py"]

    with pytest.raises(
        ValidationError,
        match="Unknown file dependency",
    ):
        ProjectPlan.model_validate(valid_plan)


def test_dependency_casing_rejected(valid_plan):
    valid_plan["files"][0]["depends_on"] = ["AGENT.PY"]

    with pytest.raises(
        ValidationError,
        match="Dependency path casing mismatch",
    ):
        ProjectPlan.model_validate(valid_plan)


def test_self_dependency_rejected(valid_plan):
    valid_plan["files"][0]["depends_on"] = ["main.py"]

    with pytest.raises(
        ValidationError,
        match="A file cannot depend on itself",
    ):
        ProjectPlan.model_validate(valid_plan)


def test_duplicate_file_dependencies(valid_plan):
    valid_plan["files"][0]["depends_on"] = [
        "agent.py",
        "agent.py",
    ]

    with pytest.raises(
        ValidationError,
        match="Duplicate file dependencies",
    ):
        ProjectPlan.model_validate(valid_plan)


def test_duplicate_interface_names(valid_plan):
    interfaces = valid_plan["files"][1]["interfaces"]

    interfaces.append(deepcopy(interfaces[0]))

    with pytest.raises(
        ValidationError,
        match="Duplicate interface names",
    ):
        ProjectPlan.model_validate(valid_plan)


def test_duplicate_package_names(valid_plan):
    valid_plan["dependencies"].append(
        {
            "name": "Python_Dotenv",
            "version_constraint": ">=1.0",
            "purpose": "Duplicate dependency.",
        }
    )

    with pytest.raises(
        ValidationError,
        match="Duplicate project dependency",
    ):
        ProjectPlan.model_validate(valid_plan)


@pytest.mark.parametrize(
    "constraint",
    [
        "",
        ">=1.0",
        "==2.0.1",
        ">=1.0,<2.0",
        "~=1.4",
        "!=1.2.0",
        "==1.*",
    ],
)
def test_valid_version_constraints(
    valid_plan,
    constraint,
):
    valid_plan["dependencies"][0]["version_constraint"] = constraint

    plan = ProjectPlan.model_validate(valid_plan)

    assert plan.dependencies[0].version_constraint == constraint


@pytest.mark.parametrize(
    "constraint",
    [
        "latest",
        "git+https://example.com/package",
        ">=1.0; os_name == 'nt'",
        ">=1.0 --extra-index-url example.com",
        ">=1.0\nother-package",
    ],
)
def test_invalid_version_constraints(
    valid_plan,
    constraint,
):
    valid_plan["dependencies"][0]["version_constraint"] = constraint

    with pytest.raises(ValidationError):
        ProjectPlan.model_validate(valid_plan)


@pytest.mark.parametrize(
    "name",
    [
        "../package",
        "package[extra]",
        "https://example.com/package",
        "-r requirements.txt",
        "package name",
    ],
)
def test_invalid_package_names(valid_plan, name):
    valid_plan["dependencies"][0]["name"] = name

    with pytest.raises(ValidationError):
        ProjectPlan.model_validate(valid_plan)


def test_empty_files_rejected(valid_plan):
    valid_plan["files"] = []

    with pytest.raises(ValidationError):
        ProjectPlan.model_validate(valid_plan)


def test_file_limit_enforced(valid_plan):
    template = valid_plan["files"][0]

    valid_plan["files"] = [
        {
            **template,
            "path": f"file_{index}.py",
            "depends_on": [],
        }
        for index in range(51)
    ]

    with pytest.raises(ValidationError):
        ProjectPlan.model_validate(valid_plan)


def test_empty_acceptance_criteria(valid_plan):
    valid_plan["acceptance_criteria"] = []

    with pytest.raises(ValidationError):
        ProjectPlan.model_validate(valid_plan)


def test_empty_implementation_requirements(valid_plan):
    valid_plan["files"][0]["implementation_requirements"] = []

    with pytest.raises(ValidationError):
        ProjectPlan.model_validate(valid_plan)


def test_blank_description_rejected(valid_plan):
    valid_plan["description"] = "   "

    with pytest.raises(ValidationError):
        ProjectPlan.model_validate(valid_plan)


def test_unknown_project_field_rejected(valid_plan):
    valid_plan["unknown_field"] = True

    with pytest.raises(ValidationError):
        ProjectPlan.model_validate(valid_plan)


def test_unknown_file_field_rejected(valid_plan):
    valid_plan["files"][0]["source_code"] = "pass"

    with pytest.raises(ValidationError):
        ProjectPlan.model_validate(valid_plan)


def test_unsupported_schema_version(valid_plan):
    valid_plan["schema_version"] = "99.0"

    with pytest.raises(
        ValidationError,
        match="Unsupported project plan schema version",
    ):
        ProjectPlan.model_validate(valid_plan)


@pytest.mark.parametrize(
    "module_name",
    [
        "retriever.py",
        "long_term_memory.py",
        "multi_agent_coordinator.py",
        "custom_workflow.py",
        "unseen_business_algorithm.py",
        "custom_scientific_simulation.py",
    ],
)
def test_arbitrary_application_modules_supported(
    valid_plan,
    module_name,
):
    valid_plan["files"].append(
        {
            "path": module_name,
            "kind": "source",
            "purpose": "Implement a custom capability.",
            "implementation_requirements": ["Implement user-specific behavior."],
            "depends_on": ["config.py"],
        }
    )

    plan = ProjectPlan.model_validate(valid_plan)

    assert module_name in {file.path for file in plan.source_files}

    assert plan.file_count == 7
