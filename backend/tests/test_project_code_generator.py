from __future__ import annotations

import json
from copy import deepcopy

import pytest

from backend.app.agents.generator import (
    project_code_generator as generator_module,
)
from backend.app.agents.generator.file_code_generator import (
    GeneratedFile,
)
from backend.app.agents.generator.project_code_generator import (
    FileGenerationRecord,
    GeneratedProject,
    ProjectCodeGenerator,
    ProjectGenerationError,
)
from backend.app.agents.generator.project_dependency_graph import (
    ProjectDependencyGraph,
)
from backend.app.schemas.project_plan import ProjectPlan
from backend.tests.test_project_planning_service import (
    FakeLLMClient,
)
from backend.tests.test_project_planning_service import (
    agent_spec as agent_spec,
)
from backend.tests.test_project_planning_service import (
    development_plan as development_plan,
)
from backend.tests.test_project_planning_service import (
    model_project_plan as model_project_plan,
)

REQUEST = "Build a standalone Agent that converts user input to uppercase."

SOURCES = {
    "custom_logic.py": ("def run(user_input: str) -> str:\n    return user_input.upper()\n"),
    "main.py": (
        "from custom_logic import run\n\n"
        "def main():\n"
        "    print(run(input()))\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    ),
    "tests/test_custom_logic.py": (
        "from custom_logic import run\n\ndef test_run():\n    assert run('hello') == 'HELLO'\n"
    ),
    "README.md": ("# Custom Agent\n\nRun `python main.py`.\n"),
}


@pytest.fixture
def project_plan(model_project_plan):
    return ProjectPlan.model_validate(model_project_plan)


@pytest.fixture
def generation_kwargs(
    project_plan,
    development_plan,
    agent_spec,
):
    return {
        "request": REQUEST,
        "development_plan": development_plan,
        "agent_spec": agent_spec,
        "project_plan": project_plan,
    }


def response(path, content=None):
    return {
        "path": path,
        "content": (SOURCES[path] if content is None else content),
    }


def ordered_responses(project_plan):
    graph = ProjectDependencyGraph(project_plan)

    return [response(path) for path in graph.generation_order]


def payload(client, index):
    return json.loads(client.calls[index]["messages"][-1]["content"])


def generate_project(
    project_plan,
    generation_kwargs,
):
    client = FakeLLMClient(ordered_responses(project_plan))

    generator = ProjectCodeGenerator(client)

    return generator.generate(**generation_kwargs), client


def test_generate_complete_project(
    project_plan,
    generation_kwargs,
):
    result, client = generate_project(
        project_plan,
        generation_kwargs,
    )

    assert isinstance(result, GeneratedProject)
    assert result.is_complete
    assert result.file_count == 4
    assert result.files == SOURCES
    assert len(client.calls) == 4


def test_generation_order(
    project_plan,
    generation_kwargs,
):
    result, client = generate_project(
        project_plan,
        generation_kwargs,
    )

    expected = tuple(ProjectDependencyGraph(project_plan).generation_order)

    assert result.generation_order == expected
    assert tuple(result.files) == expected

    actual = tuple(payload(client, i)["target_file"]["path"] for i in range(len(client.calls)))

    assert actual == expected


def test_dependencies_generated_first(
    project_plan,
    generation_kwargs,
):
    result, _ = generate_project(
        project_plan,
        generation_kwargs,
    )

    positions = {path: index for index, path in enumerate(result.generation_order)}

    for file in project_plan.files:
        for dependency in file.depends_on:
            assert positions[dependency] < positions[file.path]


def test_actual_dependency_source_provided(
    project_plan,
    generation_kwargs,
):
    _, client = generate_project(
        project_plan,
        generation_kwargs,
    )

    for index in range(len(client.calls)):
        data = payload(client, index)

        if data["target_file"]["path"] == "main.py":
            assert data["dependency_files"] == {"custom_logic.py": (SOURCES["custom_logic.py"])}

            return

    pytest.fail("main.py was not generated")


def test_only_direct_dependencies_provided(
    project_plan,
    generation_kwargs,
):
    _, client = generate_project(
        project_plan,
        generation_kwargs,
    )

    for index in range(len(client.calls)):
        data = payload(client, index)

        expected = set(data["target_file"]["depends_on"])

        assert set(data["dependency_files"]) == expected


def test_original_request_preserved(
    project_plan,
    generation_kwargs,
):
    _, client = generate_project(
        project_plan,
        generation_kwargs,
    )

    for index in range(len(client.calls)):
        assert payload(client, index)["user_request"] == REQUEST


def test_complete_project_plan_provided(
    project_plan,
    generation_kwargs,
):
    _, client = generate_project(
        project_plan,
        generation_kwargs,
    )

    for index in range(len(client.calls)):
        assert payload(client, index)["project_plan"] == project_plan.model_dump(mode="json")


def test_project_statistics(
    project_plan,
    generation_kwargs,
):
    result, _ = generate_project(
        project_plan,
        generation_kwargs,
    )

    assert result.total_attempts == 4
    assert result.total_retries == 0

    assert result.total_bytes == sum(len(source.encode("utf-8")) for source in SOURCES.values())

    assert result.elapsed_seconds >= 0


def test_file_generation_records(
    project_plan,
    generation_kwargs,
):
    result, _ = generate_project(
        project_plan,
        generation_kwargs,
    )

    assert len(result.records) == 4

    for record in result.records:
        assert isinstance(
            record,
            FileGenerationRecord,
        )

        assert record.attempts == 1
        assert record.retry_count == 0
        assert record.elapsed_seconds >= 0

        assert record.size_bytes == len(result.files[record.path].encode("utf-8"))


def test_project_identity(
    project_plan,
    generation_kwargs,
):
    result, _ = generate_project(
        project_plan,
        generation_kwargs,
    )

    assert result.project_name == project_plan.project_name

    assert result.entrypoint == project_plan.entrypoint


def test_advanced_validation_always_enabled():
    generator = ProjectCodeGenerator(FakeLLMClient([]))

    assert generator._file_generator.advanced_validation_enabled


def test_automatic_file_repair(
    project_plan,
    generation_kwargs,
):
    responses = ordered_responses(project_plan)

    index = next(i for i, item in enumerate(responses) if item["path"] == "custom_logic.py")

    invalid_source = "import main\n\n" + SOURCES["custom_logic.py"]

    responses.insert(
        index,
        response(
            "custom_logic.py",
            invalid_source,
        ),
    )

    client = FakeLLMClient(responses)

    generator = ProjectCodeGenerator(client)

    result = generator.generate(**generation_kwargs)

    assert result.is_complete
    assert result.total_attempts == 5
    assert result.total_retries == 1

    repaired_record = next(record for record in result.records if record.path == "custom_logic.py")

    assert repaired_record.attempts == 2

    feedback = payload(
        client,
        index + 1,
    )

    assert "UNDECLARED_LOCAL_IMPORT" in (feedback["previous_validation_feedback"])

    assert feedback["previous_file_content"] == invalid_source


def test_only_repaired_source_used_as_dependency(
    project_plan,
    generation_kwargs,
):
    responses = ordered_responses(project_plan)

    index = next(i for i, item in enumerate(responses) if item["path"] == "custom_logic.py")

    responses.insert(
        index,
        response(
            "custom_logic.py",
            "import main\n\n" + SOURCES["custom_logic.py"],
        ),
    )

    client = FakeLLMClient(responses)

    generator = ProjectCodeGenerator(client)

    generator.generate(**generation_kwargs)

    for i in range(len(client.calls)):
        data = payload(client, i)

        if "custom_logic.py" in data["dependency_files"]:
            assert data["dependency_files"]["custom_logic.py"] == SOURCES["custom_logic.py"]


def test_unrecoverable_file_continues_independent_siblings(
    project_plan,
    generation_kwargs,
):
    order = tuple(ProjectDependencyGraph(project_plan).generation_order)
    assert order[0] == "custom_logic.py"
    assert "README.md" in order

    responses = [
        response(
            "custom_logic.py",
            "def run(user_input):\n    pass\n",
        ),
        response(
            "custom_logic.py",
            "def run(user_input):\n    pass\n",
        ),
        response("README.md"),
    ]

    client = FakeLLMClient(responses)

    generator = ProjectCodeGenerator(
        client,
        max_attempts_per_file=2,
    )

    with pytest.raises(ProjectGenerationError) as exc:
        generator.generate(**generation_kwargs)

    assert exc.value.failed_path == "custom_logic.py"
    assert exc.value.completed_files == ("README.md",)
    assert "main.py" not in exc.value.completed_files
    assert "tests/test_custom_logic.py" not in exc.value.completed_files
    assert len(client.calls) == 3


def test_model_request_failure(
    project_plan,
    generation_kwargs,
):
    client = FakeLLMClient(
        [
            RuntimeError("Model unavailable"),
            response("README.md"),
        ]
    )

    generator = ProjectCodeGenerator(client, max_attempts_per_file=1)

    with pytest.raises(ProjectGenerationError) as exc:
        generator.generate(**generation_kwargs)

    assert exc.value.failed_path == "custom_logic.py"
    assert exc.value.completed_files == ("README.md",)
    assert len(client.calls) == 2
    assert exc.value.__cause__ is not None


def test_wrong_generated_path_rejected(
    generation_kwargs,
):
    client = FakeLLMClient(
        [
            {
                "path": "unexpected.py",
                "content": "print('hello')",
            },
            response("README.md"),
        ]
    )

    generator = ProjectCodeGenerator(
        client,
        max_attempts_per_file=1,
    )

    with pytest.raises(ProjectGenerationError) as exc:
        generator.generate(**generation_kwargs)

    assert exc.value.failed_path == "custom_logic.py"
    assert exc.value.completed_files == ("README.md",)
    assert len(client.calls) == 2


def test_total_project_size_limit(
    project_plan,
    generation_kwargs,
    monkeypatch,
):
    monkeypatch.setattr(
        generator_module,
        "MAX_PROJECT_BYTES",
        1,
    )

    client = FakeLLMClient(ordered_responses(project_plan))

    generator = ProjectCodeGenerator(client)

    with pytest.raises(ProjectGenerationError) as exc:
        generator.generate(**generation_kwargs)

    assert "total size limit" in str(exc.value)
    assert len(client.calls) >= 1


def test_project_context_not_mutated(
    project_plan,
    generation_kwargs,
):
    original = deepcopy(generation_kwargs)

    generate_project(
        project_plan,
        generation_kwargs,
    )

    assert generation_kwargs == original


def test_generated_code_not_executed(
    project_plan,
    generation_kwargs,
):
    responses = ordered_responses(project_plan)

    for item in responses:
        if item["path"] == "custom_logic.py":
            item["content"] = "raise RuntimeError('Do not execute')\n" + item["content"]

    client = FakeLLMClient(responses)

    generator = ProjectCodeGenerator(client)

    result = generator.generate(**generation_kwargs)

    assert result.is_complete

    assert "Do not execute" in (result.files["custom_logic.py"])


def test_independent_generation_runs(
    project_plan,
    generation_kwargs,
):
    client = FakeLLMClient(ordered_responses(project_plan) + ordered_responses(project_plan))

    generator = ProjectCodeGenerator(client)

    first = generator.generate(**generation_kwargs)

    second = generator.generate(**generation_kwargs)

    assert first.files == second.files
    assert first.files is not second.files

    assert len(client.calls) == 8


@pytest.mark.parametrize(
    "attempts",
    [0, 6, True, 1.5],
)
def test_invalid_attempt_configuration(attempts):
    with pytest.raises(ValueError):
        ProjectCodeGenerator(
            FakeLLMClient([]),
            max_attempts_per_file=attempts,
        )


@pytest.mark.parametrize(
    "tokens",
    [0, 255, 32769, True],
)
def test_invalid_token_configuration(tokens):
    with pytest.raises(ValueError):
        ProjectCodeGenerator(
            FakeLLMClient([]),
            max_output_tokens=tokens,
        )


def test_invalid_client():
    with pytest.raises(TypeError):
        ProjectCodeGenerator(object())


def test_missing_project_file(project_plan):
    files = dict(SOURCES)

    files.pop("main.py")

    with pytest.raises(
        ProjectGenerationError,
        match="integrity validation",
    ):
        ProjectCodeGenerator._validate_project_integrity(
            project_plan,
            files,
            tuple(files),
        )


def test_unexpected_project_file(project_plan):
    files = dict(SOURCES)

    files["unexpected.py"] = "print('hello')"

    with pytest.raises(
        ProjectGenerationError,
        match="integrity validation",
    ):
        ProjectCodeGenerator._validate_project_integrity(
            project_plan,
            files,
            tuple(files),
        )


def test_wrong_project_order(project_plan):
    files = dict(SOURCES)

    wrong_order = tuple(reversed(tuple(files)))

    with pytest.raises(
        ProjectGenerationError,
        match="generation order",
    ):
        ProjectCodeGenerator._validate_project_integrity(
            project_plan,
            files,
            wrong_order,
        )


def test_duplicate_generated_file():
    result = GeneratedFile(
        path="custom_logic.py",
        content=SOURCES["custom_logic.py"],
        attempts=1,
    )

    with pytest.raises(
        ProjectGenerationError,
        match="already exists",
    ):
        ProjectCodeGenerator._validate_generated_result(
            result,
            expected_path="custom_logic.py",
            generated_files={
                "custom_logic.py": result.content,
            },
        )


def test_invalid_generated_result():
    with pytest.raises(
        ProjectGenerationError,
        match="Invalid generated file result",
    ):
        ProjectCodeGenerator._validate_generated_result(
            {},
            expected_path="main.py",
            generated_files={},
        )


def test_generated_result_allows_zero_attempts_for_templates():
    """25afaa: KB-QA contract templates return attempts=0 (no LLM call)."""
    result = GeneratedFile(
        path="tests/test_vectorstore.py",
        content="def test_ok():\n    assert True\n",
        attempts=0,
    )
    ProjectCodeGenerator._validate_generated_result(
        result,
        expected_path="tests/test_vectorstore.py",
        generated_files={},
    )


def test_generated_result_rejects_negative_attempts():
    result = GeneratedFile(
        path="main.py",
        content="print('ok')\n",
        attempts=-1,
    )
    with pytest.raises(
        ProjectGenerationError,
        match="attempt count",
    ):
        ProjectCodeGenerator._validate_generated_result(
            result,
            expected_path="main.py",
            generated_files={},
        )


def test_generated_result_path_mismatch():
    result = GeneratedFile(
        path="unexpected.py",
        content="print('hello')",
        attempts=1,
    )

    with pytest.raises(
        ProjectGenerationError,
        match="does not match",
    ):
        ProjectCodeGenerator._validate_generated_result(
            result,
            expected_path="main.py",
            generated_files={},
        )


def test_generated_project_incomplete():
    result = GeneratedProject(
        project_name="custom_agent",
        entrypoint="main.py",
        files={
            "custom_logic.py": (SOURCES["custom_logic.py"]),
        },
        generation_order=(
            "custom_logic.py",
            "main.py",
        ),
        records=(),
        elapsed_seconds=0.0,
    )

    assert not result.is_complete


def test_file_record_retry_count():
    record = FileGenerationRecord(
        path="main.py",
        size_bytes=100,
        attempts=3,
        elapsed_seconds=1.0,
    )

    assert record.retry_count == 2
