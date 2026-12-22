from __future__ import annotations

from typing import Any

import pytest

from backend.app.agents.generator import (
    GenerationCapability,
    GenerationContext,
    GenerationError,
    GeneratorOrchestrator,
    analyze_capabilities,
    generate_project_files,
)


@pytest.fixture
def spec() -> dict[str, Any]:
    return {
        "schema_version": "1.1",
        "name": "text_summarization_agent",
        "goal": "Generate a concise structured summary.",
        "model": {
            "provider": "ollama",
            "model": "qwen3:4b-instruct",
            "base_url": None,
            "temperature": 0.2,
            "max_output_tokens": 2048,
        },
        "tools": [],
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
            "max_tool_calls": 0,
            "timeout_seconds": 30,
            "require_approval_for_side_effects": True,
        },
    }


class FakeGenerator:
    def __init__(
        self,
        files: dict[str, str],
    ) -> None:
        self.files = files
        self.calls = 0
        self.context: GenerationContext | None = None

    def generate(
        self,
        context: GenerationContext,
    ) -> dict[str, str]:
        self.calls += 1
        self.context = context
        return self.files.copy()


class FailingGenerator:
    def generate(
        self,
        context: GenerationContext,
    ) -> dict[str, str]:
        raise RuntimeError("Generation failed.")


def test_analyze_core_capability(spec):
    profile = analyze_capabilities(spec)

    assert profile.capabilities == (GenerationCapability.CORE,)
    assert profile.tool_names == ()
    assert profile.requires(GenerationCapability.CORE)


def test_analyze_conversation_memory(spec):
    spec["memory"]["conversation_memory"] = True

    profile = analyze_capabilities(spec)

    assert profile.requires(GenerationCapability.CONVERSATION_MEMORY)


def test_analyze_retrieval(spec):
    spec["retrieval"]["enabled"] = True

    profile = analyze_capabilities(spec)

    assert profile.requires(GenerationCapability.RETRIEVAL)


def test_analyze_reranking(spec):
    spec["retrieval"]["enabled"] = True
    spec["retrieval"]["rerank"] = True

    profile = analyze_capabilities(spec)

    assert profile.requires(GenerationCapability.RERANKING)


def test_analyze_long_term_memory(spec):
    spec["memory"]["conversation_memory"] = True
    spec["memory"]["long_term_memory"] = True

    profile = analyze_capabilities(spec)

    assert profile.requires(GenerationCapability.LONG_TERM_MEMORY)


def test_context_preserves_request_and_plan(spec):
    plan = {"steps": ["Analyze input", "Generate summary"]}

    context = GenerationContext.create(
        spec,
        plan,
        request="  Build a summary Agent.  ",
    )

    assert context.request == "Build a summary Agent."
    assert context.plan == plan
    assert context.agent_name == spec["name"]
    assert context.goal == spec["goal"]


def test_context_isolated_from_original_inputs(spec):
    plan = {"steps": ["Original step"]}

    context = GenerationContext.create(spec, plan)

    spec["goal"] = "Modified goal."
    plan["steps"].append("Modified step")

    assert context.goal != spec["goal"]
    assert context.plan["steps"] == ["Original step"]


def test_context_rejects_invalid_request(spec):
    with pytest.raises(TypeError):
        GenerationContext.create(
            spec,
            request=None,
        )


def test_orchestrator_preserves_baseline_project(spec):
    orchestrator = GeneratorOrchestrator()

    result = orchestrator.generate(spec)

    assert result.files == generate_project_files(spec)
    assert result.file_count == 8
    assert result.is_complete
    assert result.pending_capabilities == ()
    assert result.implemented_capabilities == (GenerationCapability.CORE,)


def test_orchestrator_supports_baseline_memory(spec):
    spec["memory"]["conversation_memory"] = True

    result = GeneratorOrchestrator().generate(spec)

    assert result.is_complete
    assert GenerationCapability.CONVERSATION_MEMORY in result.implemented_capabilities


def test_strict_mode_rejects_missing_capability(spec):
    spec["retrieval"]["enabled"] = True

    with pytest.raises(
        GenerationError,
        match="retrieval",
    ):
        GeneratorOrchestrator().generate(spec)


def test_non_strict_mode_reports_pending_capability(spec):
    spec["retrieval"]["enabled"] = True

    result = GeneratorOrchestrator().generate(
        spec,
        strict=False,
    )

    assert not result.is_complete
    assert result.pending_capabilities == (GenerationCapability.RETRIEVAL,)
    assert result.file_count == 8


def test_registered_generator_is_dispatched(spec):
    spec["retrieval"]["enabled"] = True

    generator = FakeGenerator({"retrieval.py": ("def retrieve(query):\n    return []\n")})

    orchestrator = GeneratorOrchestrator()

    orchestrator.register(
        GenerationCapability.RETRIEVAL,
        generator,
    )

    result = orchestrator.generate(
        spec,
        request="Build a knowledge Agent.",
    )

    assert generator.calls == 1
    assert generator.context is not None
    assert generator.context.request == ("Build a knowledge Agent.")
    assert "retrieval.py" in result.files
    assert result.file_count == 9
    assert result.is_complete


def test_unused_generator_is_not_dispatched(spec):
    generator = FakeGenerator({"retrieval.py": "pass\n"})

    orchestrator = GeneratorOrchestrator()

    orchestrator.register(
        GenerationCapability.RETRIEVAL,
        generator,
    )

    result = orchestrator.generate(spec)

    assert generator.calls == 0
    assert result.file_count == 8


def test_duplicate_registration_is_rejected():
    orchestrator = GeneratorOrchestrator()
    generator = FakeGenerator({"retrieval.py": "pass\n"})

    orchestrator.register(
        GenerationCapability.RETRIEVAL,
        generator,
    )

    with pytest.raises(
        ValueError,
        match="already registered",
    ):
        orchestrator.register(
            GenerationCapability.RETRIEVAL,
            generator,
        )


def test_baseline_registration_is_rejected():
    orchestrator = GeneratorOrchestrator()

    with pytest.raises(
        ValueError,
        match="Baseline capability",
    ):
        orchestrator.register(
            GenerationCapability.CORE,
            FakeGenerator({"core.py": "pass\n"}),
        )


@pytest.mark.parametrize(
    "path",
    [
        "agent.py",
        "AGENT.PY",
        "./agent.py",
        "../unsafe.py",
    ],
)
def test_unsafe_or_conflicting_files_are_rejected(
    spec,
    path,
):
    spec["retrieval"]["enabled"] = True

    orchestrator = GeneratorOrchestrator()

    orchestrator.register(
        GenerationCapability.RETRIEVAL,
        FakeGenerator({path: "pass\n"}),
    )

    with pytest.raises(GenerationError):
        orchestrator.generate(spec)


def test_invalid_python_is_rejected(spec):
    spec["retrieval"]["enabled"] = True

    orchestrator = GeneratorOrchestrator()

    orchestrator.register(
        GenerationCapability.RETRIEVAL,
        FakeGenerator({"retrieval.py": "def invalid("}),
    )

    with pytest.raises(GenerationError):
        orchestrator.generate(spec)


def test_empty_generator_output_is_rejected(spec):
    spec["retrieval"]["enabled"] = True

    orchestrator = GeneratorOrchestrator()

    orchestrator.register(
        GenerationCapability.RETRIEVAL,
        FakeGenerator({}),
    )

    with pytest.raises(GenerationError):
        orchestrator.generate(spec)


def test_generator_exception_is_wrapped(spec):
    spec["retrieval"]["enabled"] = True

    orchestrator = GeneratorOrchestrator()

    orchestrator.register(
        GenerationCapability.RETRIEVAL,
        FailingGenerator(),
    )

    with pytest.raises(
        GenerationError,
        match="Capability generation failed",
    ) as exc_info:
        orchestrator.generate(spec)

    assert isinstance(
        exc_info.value.__cause__,
        RuntimeError,
    )


def test_total_project_size_limit(spec):
    spec["retrieval"]["enabled"] = True

    orchestrator = GeneratorOrchestrator()

    files = {f"data/file_{index}.txt": "x" * (512 * 1024) for index in range(11)}

    orchestrator.register(
        GenerationCapability.RETRIEVAL,
        FakeGenerator(files),
    )

    with pytest.raises(
        GenerationError,
        match="validation failed",
    ):
        orchestrator.generate(spec)
