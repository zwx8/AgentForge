from __future__ import annotations

import json
from typing import Any

import pytest

from backend.app.agents.generator import (
    GenerationCapability,
    GenerationContext,
    GeneratorOrchestrator,
)
from backend.app.agents.generator.tool_generator import (
    ToolCodeGenerator,
    ToolGenerationError,
)

VALID_SOURCE = """
def execute(arguments: dict) -> dict:
    text = arguments.get("text")

    if not isinstance(text, str):
        raise ValueError("text must be a string")

    return {"word_count": len(text.split())}
""".strip()


class FakeLLMClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat_json(
        self,
        messages,
        *,
        temperature=None,
        max_tokens=None,
    ):
        self.calls.append(
            {
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )

        if not self.responses:
            raise RuntimeError("No response available.")

        response = self.responses.pop(0)

        if isinstance(response, Exception):
            raise response

        return response


@pytest.fixture
def spec() -> dict[str, Any]:
    return {
        "schema_version": "1.1",
        "name": "text_analysis_agent",
        "goal": "Analyze text and calculate statistics.",
        "model": {
            "provider": "ollama",
            "model": "qwen3:4b-instruct",
            "temperature": 0.2,
            "max_output_tokens": 2048,
        },
        "tools": [
            {
                "name": "word_counter",
                "description": "Count words in text.",
                "input_schema": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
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


@pytest.fixture
def context(spec):
    return GenerationContext.create(
        spec,
        plan={"steps": ["Analyze text", "Count words"]},
        request="Build a text statistics Agent.",
    )


def test_generate_tool_files(context):
    llm = FakeLLMClient([{"source_code": VALID_SOURCE}])

    generator = ToolCodeGenerator(llm)
    files = generator.generate(context)

    assert set(files) == {
        "tools/__init__.py",
        "tools/word_counter.py",
        "tools/manifest.json",
    }

    assert "def execute" in files["tools/word_counter.py"]

    assert len(llm.calls) == 1


def test_manifest_contains_tool_metadata(context):
    llm = FakeLLMClient([{"source_code": VALID_SOURCE}])

    files = ToolCodeGenerator(llm).generate(context)

    manifest = json.loads(files["tools/manifest.json"])

    assert len(manifest) == 1
    assert manifest[0]["name"] == "word_counter"
    assert manifest[0]["module"] == "tools.word_counter"
    assert manifest[0]["entry_point"] == "execute"
    assert manifest[0]["execution_enabled"] is False
    assert manifest[0]["requires_approval"] is False


def test_prompt_contains_generation_context(context):
    llm = FakeLLMClient([{"source_code": VALID_SOURCE}])

    ToolCodeGenerator(llm).generate(context)

    prompt = llm.calls[0]["messages"][1]["content"]

    assert context.request in prompt
    assert context.goal in prompt
    assert "Count words" in prompt
    assert "word_counter" in prompt
    assert "input_schema" in prompt


def test_no_tools_does_not_call_llm(spec):
    spec["tools"] = []
    spec["runtime"]["max_tool_calls"] = 0

    llm = FakeLLMClient([])
    context = GenerationContext.create(spec)

    files = ToolCodeGenerator(llm).generate(context)

    assert files == {}
    assert llm.calls == []


def test_generate_multiple_tools(spec):
    second_tool = dict(spec["tools"][0])
    second_tool["name"] = "text_counter"

    spec["tools"].append(second_tool)

    llm = FakeLLMClient(
        [
            {"source_code": VALID_SOURCE},
            {"source_code": VALID_SOURCE},
        ]
    )

    files = ToolCodeGenerator(llm).generate(GenerationContext.create(spec))

    assert "tools/word_counter.py" in files
    assert "tools/text_counter.py" in files
    assert len(llm.calls) == 2


def test_approval_requirement_is_preserved(spec):
    spec["tools"][0]["requires_approval"] = True

    llm = FakeLLMClient([{"source_code": VALID_SOURCE}])

    files = ToolCodeGenerator(llm).generate(GenerationContext.create(spec))

    manifest = json.loads(files["tools/manifest.json"])

    assert manifest[0]["requires_approval"] is True
    assert manifest[0]["execution_enabled"] is False


def test_invalid_source_is_retried(context):
    llm = FakeLLMClient(
        [
            {"source_code": "def invalid("},
            {"source_code": VALID_SOURCE},
        ]
    )

    files = ToolCodeGenerator(llm).generate(context)

    assert "tools/word_counter.py" in files
    assert len(llm.calls) == 2

    second_prompt = llm.calls[1]["messages"][1]["content"]

    assert "failed validation" in second_prompt


def test_missing_source_is_retried(context):
    llm = FakeLLMClient(
        [
            {"unexpected": "value"},
            {"source_code": VALID_SOURCE},
        ]
    )

    ToolCodeGenerator(llm).generate(context)

    assert len(llm.calls) == 2


def test_generation_fails_after_max_attempts(context):
    llm = FakeLLMClient(
        [
            {"source_code": ""},
            {"source_code": ""},
        ]
    )

    with pytest.raises(
        ToolGenerationError,
        match="Unable to generate tool",
    ):
        ToolCodeGenerator(llm).generate(context)

    assert len(llm.calls) == 2


def test_provider_error_is_wrapped(context):
    llm = FakeLLMClient(
        [
            RuntimeError("Provider unavailable"),
            RuntimeError("Provider unavailable"),
        ]
    )

    with pytest.raises(ToolGenerationError) as exc:
        ToolCodeGenerator(llm).generate(context)

    assert isinstance(
        exc.value.__cause__,
        RuntimeError,
    )


@pytest.mark.parametrize(
    "source",
    [
        "",
        "def execute(",
        "def other(arguments):\n    return {}",
        "def execute():\n    return {}",
        "def execute(value):\n    return {}",
        "def execute(arguments, extra):\n    return {}",
        "def execute(arguments):\n    pass",
        "import subprocess\n" + VALID_SOURCE,
        "import requests\n" + VALID_SOURCE,
        "from .helper import run\n" + VALID_SOURCE,
        "print('import side effect')\n" + VALID_SOURCE,
        "def execute(arguments):\n    return eval('1')",
        "def execute(arguments):\n    return open('a.txt')",
        "def execute(arguments):\n    return arguments.__class__",
        "@decorator\n" + VALID_SOURCE,
        "def execute(arguments={}):\n    return {}",
    ],
)
def test_invalid_source_is_rejected(source):
    with pytest.raises(ToolGenerationError):
        ToolCodeGenerator.validate_source(source)


def test_valid_standard_library_import():
    source = """
import statistics

def execute(arguments):
    values = arguments["values"]
    return {"mean": statistics.mean(values)}
"""

    ToolCodeGenerator.validate_source(source)


@pytest.mark.parametrize(
    "name",
    [
        "../unsafe",
        "invalid-name",
        "class",
        "con",
        "com1",
        "UPPERCASE",
    ],
)
def test_invalid_tool_name_is_rejected(name):
    with pytest.raises(ToolGenerationError):
        ToolCodeGenerator._validate_tool_name(name)


def test_source_size_limit():
    source = "# " + "x" * (64 * 1024) + "\n" + VALID_SOURCE

    with pytest.raises(
        ToolGenerationError,
        match="size limit",
    ):
        ToolCodeGenerator.validate_source(source)


def test_orchestrator_integration(spec):
    llm = FakeLLMClient([{"source_code": VALID_SOURCE}])

    orchestrator = GeneratorOrchestrator()

    orchestrator.register(
        GenerationCapability.TOOL_EXECUTION,
        ToolCodeGenerator(llm),
    )

    result = orchestrator.generate(
        spec,
        request="Build a text analysis Agent.",
    )

    assert result.file_count == 11
    assert "tools/word_counter.py" in result.files
    assert "tools/manifest.json" in result.files
    assert len(llm.calls) == 1


def test_generator_requires_llm():
    with pytest.raises(ValueError):
        ToolCodeGenerator(None)


def test_invalid_retry_configuration():
    with pytest.raises(ValueError):
        ToolCodeGenerator(
            FakeLLMClient([]),
            max_attempts=0,
        )
