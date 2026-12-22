from __future__ import annotations

import json
from copy import deepcopy

import pytest

from backend.app.agents.generator.code_generation_context import (
    MAX_CONTEXT_BYTES,
    MAX_DEPENDENCY_CONTEXT_BYTES,
    MAX_FILE_BYTES,
    CodeGenerationContextBuilder,
    CodeGenerationContextError,
)
from backend.app.schemas.project_plan import ProjectPlan
from backend.tests.test_project_planning_service import (
    agent_spec as agent_spec,
)
from backend.tests.test_project_planning_service import (
    development_plan as development_plan,
)
from backend.tests.test_project_planning_service import (
    model_project_plan as model_project_plan,
)


@pytest.fixture
def project_plan(model_project_plan):
    return ProjectPlan.model_validate(model_project_plan)


@pytest.fixture
def builder(
    agent_spec,
    development_plan,
    project_plan,
):
    return CodeGenerationContextBuilder(
        request="Build a custom Agent.",
        development_plan=development_plan,
        agent_spec=agent_spec,
        project_plan=project_plan,
    )


def test_generation_order(builder):
    order = builder.generation_order

    assert len(order) == 4

    assert order.index("custom_logic.py") < order.index("main.py")

    assert order.index("custom_logic.py") < order.index("tests/test_custom_logic.py")


def test_build_root_file_context(builder):
    context = builder.build(
        "custom_logic.py",
        {},
    )

    assert context.target_path == "custom_logic.py"
    assert context.dependency_count == 0
    assert context.dependency_files == {}


def test_build_dependent_file_context(builder):
    source = "def run(user_input: str) -> str:\n    return user_input\n"

    context = builder.build(
        "main.py",
        {
            "custom_logic.py": source,
        },
    )

    assert context.target_path == "main.py"

    assert context.dependency_files == {
        "custom_logic.py": source,
    }

    assert context.dependency_count == 1


def test_preserves_original_request(builder):
    context = builder.build(
        "custom_logic.py",
        {},
    )

    assert context.request == "Build a custom Agent."


def test_preserves_project_name(builder):
    context = builder.build(
        "custom_logic.py",
        {},
    )

    assert context.project_name == "custom_agent"


def test_preserves_target_requirements(builder):
    context = builder.build(
        "custom_logic.py",
        {},
    )

    assert context.target_file.purpose
    assert context.target_file.implementation_requirements
    assert context.target_file.interfaces


def test_payload_is_json_serializable(builder):
    context = builder.build(
        "custom_logic.py",
        {},
    )

    payload = context.to_payload()

    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
    )

    decoded = json.loads(encoded)

    assert decoded == payload


def test_payload_contains_complete_project_plan(builder):
    context = builder.build(
        "custom_logic.py",
        {},
    )

    payload = context.to_payload()

    assert len(payload["project_plan"]["files"]) == 4

    assert payload["target_file"]["path"] == "custom_logic.py"


def test_missing_dependency_rejected(builder):
    with pytest.raises(
        CodeGenerationContextError,
        match="Missing generated dependencies",
    ):
        builder.build(
            "main.py",
            {},
        )


def test_unknown_target_rejected(builder):
    with pytest.raises(
        CodeGenerationContextError,
        match="Unknown target file",
    ):
        builder.build(
            "unknown.py",
            {},
        )


@pytest.mark.parametrize(
    "path",
    [
        "../main.py",
        "/main.py",
        "folder\\main.py",
        "folder//main.py",
    ],
)
def test_invalid_target_path_rejected(
    builder,
    path,
):
    with pytest.raises(
        CodeGenerationContextError,
        match="Invalid target file path",
    ):
        builder.build(path, {})


def test_existing_target_rejected(builder):
    with pytest.raises(
        CodeGenerationContextError,
        match="Target file already exists",
    ):
        builder.build(
            "custom_logic.py",
            {
                "custom_logic.py": "pass\n",
            },
        )


def test_unplanned_generated_file_rejected(builder):
    with pytest.raises(
        CodeGenerationContextError,
        match="Unplanned generated file",
    ):
        builder.build(
            "custom_logic.py",
            {
                "unexpected.py": "pass\n",
            },
        )


def test_non_string_file_content_rejected(builder):
    with pytest.raises(
        CodeGenerationContextError,
        match="Invalid file content",
    ):
        builder.build(
            "main.py",
            {
                "custom_logic.py": 123,
            },
        )


@pytest.mark.parametrize(
    "content",
    ["", " ", "\n\t"],
)
def test_empty_generated_file_rejected(
    builder,
    content,
):
    with pytest.raises(
        CodeGenerationContextError,
        match="Empty generated file",
    ):
        builder.build(
            "main.py",
            {
                "custom_logic.py": content,
            },
        )


def test_oversized_file_rejected(builder):
    with pytest.raises(
        CodeGenerationContextError,
        match="Generated file exceeds size limit",
    ):
        builder.build(
            "main.py",
            {
                "custom_logic.py": ("x" * (MAX_FILE_BYTES + 1)),
            },
        )


def test_oversized_dependency_context_rejected(builder):
    with pytest.raises(
        CodeGenerationContextError,
        match="Dependency source context exceeds",
    ):
        builder.build(
            "main.py",
            {
                "custom_logic.py": ("x" * (MAX_DEPENDENCY_CONTEXT_BYTES + 1)),
            },
        )


def test_only_direct_dependency_source_included(
    builder,
):
    context = builder.build(
        "main.py",
        {
            "custom_logic.py": "def run(): pass\n",
            "README.md": "# Custom Agent\n",
        },
    )

    assert set(context.dependency_files) == {"custom_logic.py"}


def test_generated_files_are_not_mutated(builder):
    files = {
        "custom_logic.py": "def run(): pass\n",
    }

    original = deepcopy(files)

    builder.build(
        "main.py",
        files,
    )

    assert files == original


def test_payload_mutation_does_not_change_context(
    builder,
):
    context = builder.build(
        "main.py",
        {
            "custom_logic.py": "pass\n",
        },
    )

    payload = context.to_payload()

    payload["dependency_files"]["custom_logic.py"] = "modified"

    payload["project_plan"]["files"].clear()

    assert context.dependency_files["custom_logic.py"] == "pass\n"

    assert context.project_plan.file_count == 4


def test_builder_returns_independent_plan(builder):
    plan = builder.project_plan

    plan.files.clear()

    assert builder.project_plan.file_count == 4


def test_context_mutation_does_not_change_builder(
    builder,
):
    first = builder.build(
        "custom_logic.py",
        {},
    )

    first.project_plan.files.clear()

    second = builder.build(
        "custom_logic.py",
        {},
    )

    assert second.project_plan.file_count == 4


@pytest.mark.parametrize(
    "request_text",
    ["", " ", "\n"],
)
def test_empty_request_rejected(
    agent_spec,
    development_plan,
    project_plan,
    request_text,
):
    with pytest.raises(
        CodeGenerationContextError,
        match="User request cannot be empty",
    ):
        CodeGenerationContextBuilder(
            request=request_text,
            development_plan=development_plan,
            agent_spec=agent_spec,
            project_plan=project_plan,
        )


def test_invalid_generated_files_type(builder):
    with pytest.raises(TypeError):
        builder.build(
            "custom_logic.py",
            [],
        )


def test_non_json_development_plan_rejected(
    agent_spec,
    project_plan,
):
    with pytest.raises(
        CodeGenerationContextError,
        match="JSON serializable",
    ):
        CodeGenerationContextBuilder(
            request="Build an Agent.",
            development_plan={
                "invalid": object(),
            },
            agent_spec=agent_spec,
            project_plan=project_plan,
        )


def test_oversized_base_context_rejected(
    agent_spec,
    project_plan,
):
    with pytest.raises(
        CodeGenerationContextError,
        match="context exceeds",
    ):
        CodeGenerationContextBuilder(
            request="Build an Agent.",
            development_plan={
                "description": "x" * (MAX_CONTEXT_BYTES + 1),
            },
            agent_spec=agent_spec,
            project_plan=project_plan,
        )


def test_generated_source_is_not_executed(builder):
    source = "raise RuntimeError('Generated code must not execute')\n"

    context = builder.build(
        "main.py",
        {
            "custom_logic.py": source,
        },
    )

    assert context.dependency_files["custom_logic.py"] == source
