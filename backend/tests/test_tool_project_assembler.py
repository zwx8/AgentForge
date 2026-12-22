from __future__ import annotations

import json
from copy import deepcopy

import pytest

from backend.app.agents.generator.capabilities import (
    GenerationCapability,
)
from backend.app.agents.generator.context import (
    GenerationContext,
)
from backend.app.agents.generator.orchestrator import (
    GenerationError,
    GeneratorOrchestrator,
)
from backend.app.agents.generator.service import (
    generate_project_files,
)
from backend.app.agents.generator.tool_loop_generator import (
    ToolLoopGenerator,
)
from backend.app.agents.generator.tool_project_assembler import (
    ToolAssemblyError,
    ToolProjectAssembler,
)
from backend.app.agents.generator.tool_runtime_generator import (
    ToolRuntimeGenerator,
)


@pytest.fixture
def spec():
    return {
        "schema_version": "1.1",
        "name": "statistics_agent",
        "goal": "Calculate numerical statistics.",
        "model": {
            "provider": "ollama",
            "model": "qwen3:4b-instruct",
            "temperature": 0.2,
            "max_output_tokens": 2048,
        },
        "tools": [
            {
                "name": "numerical_statistics",
                "description": "Calculate numerical mean.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "numbers": {
                            "type": "array",
                            "items": {
                                "type": "number",
                            },
                            "minItems": 1,
                        }
                    },
                    "required": ["numbers"],
                    "additionalProperties": False,
                },
                "status": "available",
                "requires_approval": False,
            }
        ],
        "retrieval": {
            "enabled": False,
            "top_k": 5,
            "rerank": False,
        },
        "memory": {
            "conversation_memory": False,
            "long_term_memory": False,
        },
        "runtime": {
            "max_steps": 20,
            "max_tool_calls": 5,
            "timeout_seconds": 30,
            "require_approval_for_side_effects": True,
        },
    }


class FakeToolProjectGenerator:
    def generate(self, context):
        tool = context.tools[0]
        name = tool["name"]

        manifest = [
            {
                "name": name,
                "description": tool["description"],
                "input_schema": tool["input_schema"],
                "requires_approval": (tool["requires_approval"]),
                "module": f"tools.{name}",
                "entry_point": "execute",
                "generation_status": "generated",
                "execution_enabled": False,
            }
        ]

        files = {
            "tools/__init__.py": "",
            f"tools/{name}.py": (
                "def execute(arguments):\n"
                "    numbers = arguments['numbers']\n"
                "    return {'mean': "
                "sum(numbers) / len(numbers)}\n"
            ),
            "tools/manifest.json": json.dumps(manifest),
        }

        files.update(ToolRuntimeGenerator().generate(context))

        files.update(ToolLoopGenerator().generate(context))

        return files


@pytest.fixture
def context(spec):
    return GenerationContext.create(spec)


@pytest.fixture
def project_files(context):
    files = generate_project_files(context.spec)

    files.update(FakeToolProjectGenerator().generate(context))

    return files


def test_assemble_tool_project(
    context,
    project_files,
):
    result = ToolProjectAssembler().assemble(
        context,
        project_files,
    )

    assert len(result) == 14
    assert "chat_client.py" in result
    assert "ToolCallingLoop" in result["agent.py"]
    assert "ToolRegistry" in result["agent.py"]
    assert "max_tool_calls" in result["config.py"]
    assert "max_steps" in result["config.py"]


def test_assembler_does_not_mutate_input(
    context,
    project_files,
):
    original = deepcopy(project_files)

    ToolProjectAssembler().assemble(
        context,
        project_files,
    )

    assert project_files == original


def test_business_source_is_preserved(
    context,
    project_files,
):
    result = ToolProjectAssembler().assemble(
        context,
        project_files,
    )

    path = "tools/numerical_statistics.py"

    assert result[path] == project_files[path]


def test_manifest_is_preserved(
    context,
    project_files,
):
    result = ToolProjectAssembler().assemble(
        context,
        project_files,
    )

    assert result["tools/manifest.json"] == project_files["tools/manifest.json"]


def test_dependencies_are_merged(
    context,
    project_files,
):
    result = ToolProjectAssembler().assemble(
        context,
        project_files,
    )

    dependencies = result["requirements.txt"].splitlines()

    assert "python-dotenv>=1.0,<2.0" in dependencies
    assert "jsonschema>=4.23,<5.0" in dependencies


def test_dependency_not_duplicated(
    context,
    project_files,
):
    project_files["requirements.txt"] += "\njsonschema>=4.23,<5.0\n"

    result = ToolProjectAssembler().assemble(
        context,
        project_files,
    )

    assert result["requirements.txt"].splitlines().count("jsonschema>=4.23,<5.0") == 1


def test_readme_documents_execution_boundary(
    context,
    project_files,
):
    result = ToolProjectAssembler().assemble(
        context,
        project_files,
    )

    readme = result["README.md"]

    assert "Tool Runtime" in readme
    assert "disabled by default" in readme
    assert "trusted executor" in readme


@pytest.mark.parametrize(
    "path",
    [
        "agent.py",
        "config.py",
        "tools/manifest.json",
        "tool_runtime.py",
        "tool_loop.py",
        "tools/numerical_statistics.py",
    ],
)
def test_missing_required_file_rejected(
    context,
    project_files,
    path,
):
    del project_files[path]

    with pytest.raises(
        ToolAssemblyError,
        match="Missing required",
    ):
        ToolProjectAssembler().assemble(
            context,
            project_files,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("module", "os"),
        ("entry_point", "other"),
        ("execution_enabled", True),
        ("requires_approval", True),
        ("input_schema", {}),
        ("generation_status", "failed"),
        ("name", "unknown_tool"),
    ],
)
def test_manifest_tampering_rejected(
    context,
    project_files,
    field,
    value,
):
    manifest = json.loads(project_files["tools/manifest.json"])

    manifest[0][field] = value

    project_files["tools/manifest.json"] = json.dumps(manifest)

    with pytest.raises(ToolAssemblyError):
        ToolProjectAssembler().assemble(
            context,
            project_files,
        )


def test_invalid_manifest_json_rejected(
    context,
    project_files,
):
    project_files["tools/manifest.json"] = "{"

    with pytest.raises(ToolAssemblyError):
        ToolProjectAssembler().assemble(
            context,
            project_files,
        )


def test_reserved_file_conflict_rejected(
    context,
    project_files,
):
    project_files["CHAT_CLIENT.PY"] = "pass\n"

    with pytest.raises(
        ToolAssemblyError,
        match="Reserved file conflict",
    ):
        ToolProjectAssembler().assemble(
            context,
            project_files,
        )


def test_generated_python_compiles(
    context,
    project_files,
):
    result = ToolProjectAssembler().assemble(
        context,
        project_files,
    )

    for path, source in result.items():
        if path.endswith(".py"):
            compile(source, path, "exec")


def test_no_tool_project_unchanged(spec):
    spec["tools"] = []
    spec["runtime"]["max_tool_calls"] = 0

    context = GenerationContext.create(spec)
    files = generate_project_files(context.spec)

    result = ToolProjectAssembler().assemble(
        context,
        files,
    )

    assert result == files
    assert len(result) == 8


def test_orchestrator_assembles_tool_project(spec):
    orchestrator = GeneratorOrchestrator(
        tool_assembler=ToolProjectAssembler(),
    )

    orchestrator.register(
        GenerationCapability.TOOL_EXECUTION,
        FakeToolProjectGenerator(),
    )

    result = orchestrator.generate(spec)

    assert result.is_complete
    assert result.file_count == 14
    assert "chat_client.py" in result.files


def test_orchestrator_without_assembler(spec):
    orchestrator = GeneratorOrchestrator()

    orchestrator.register(
        GenerationCapability.TOOL_EXECUTION,
        FakeToolProjectGenerator(),
    )

    result = orchestrator.generate(spec)

    assert "chat_client.py" not in result.files


def test_assembly_error_is_wrapped(spec):
    class IncompleteGenerator:
        def generate(self, context):
            return {
                "tools/example.py": "pass\n",
            }

    orchestrator = GeneratorOrchestrator(
        tool_assembler=ToolProjectAssembler(),
    )

    orchestrator.register(
        GenerationCapability.TOOL_EXECUTION,
        IncompleteGenerator(),
    )

    with pytest.raises(
        GenerationError,
        match="Tool project assembly failed",
    ):
        orchestrator.generate(spec)
