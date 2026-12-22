import json

import pytest
from pydantic import ValidationError

from backend.app.agents.generator.service import (
    _validate_generated_files,
    generate_project_files,
)
from backend.app.agents.nodes import generator_node


@pytest.fixture
def valid_spec():
    return {
        "schema_version": "1.0",
        "name": "knowledge_agent",
        "goal": "Answer user questions using enterprise knowledge.",
        "model": {
            "provider": "ollama",
            "model": "qwen3:4b-instruct",
            "base_url": "http://localhost:11434/v1",
            "temperature": 0.2,
            "max_output_tokens": 2048,
        },
        "tools": [
            {
                "name": "pdf_parser",
                "description": "Parse PDF documents.",
                "input_schema": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
                "status": "planned",
                "requires_approval": True,
            }
        ],
        "retrieval": {
            "enabled": True,
            "top_k": 5,
            "rerank": False,
        },
        "memory": {
            "conversation_memory": True,
            "long_term_memory": True,
        },
        "runtime": {
            "max_steps": 8,
            "max_tool_calls": 8,
            "timeout_seconds": 120,
            "require_approval_for_side_effects": True,
        },
    }


def test_generator_creates_complete_project(valid_spec):
    files = generate_project_files(valid_spec)

    expected_files = {
        "agent_spec.json",
        "README.md",
        "main.py",
        "agent.py",
        "config.py",
        "requirements.txt",
        ".env.example",
        ".gitignore",
    }

    assert expected_files.issubset(files.keys())


def test_generator_preserves_agent_spec(valid_spec):
    files = generate_project_files(valid_spec)

    generated_spec = json.loads(files["agent_spec.json"])

    assert generated_spec["name"] == valid_spec["name"]
    assert generated_spec["goal"] == valid_spec["goal"]
    assert generated_spec["tools"] == valid_spec["tools"]
    assert generated_spec["retrieval"] == valid_spec["retrieval"]
    assert generated_spec["memory"] == valid_spec["memory"]


def test_generator_preserves_explicit_tool_metadata(valid_spec):
    valid_spec["tools"][0].update(
        {
            "purpose": "Extract text from PDF files.",
            "output_requirements": ["text", "page_count"],
            "side_effects": False,
        }
    )

    files = generate_project_files(valid_spec)
    generated_spec = json.loads(files["agent_spec.json"])

    assert generated_spec["tools"] == valid_spec["tools"]


def test_generator_produces_valid_python_files(valid_spec):
    files = generate_project_files(valid_spec)

    python_files = [
        "main.py",
        "agent.py",
        "config.py",
    ]

    for filename in python_files:
        compile(
            files[filename],
            filename,
            "exec",
        )


def test_generator_documents_unimplemented_features(valid_spec):
    files = generate_project_files(valid_spec)

    readme = files["README.md"]

    assert "Tool execution" in readme
    assert "Retrieval" in readme
    assert "Long-term memory" in readme
    assert "implementation pending" in readme


def test_generator_rejects_invalid_agent_spec():
    with pytest.raises(ValidationError):
        generate_project_files(
            {
                "name": "x",
                "goal": "Invalid",
            }
        )


def test_generator_rejects_path_traversal():
    with pytest.raises(ValueError):
        _validate_generated_files(
            {
                "../outside.py": "print('unsafe')",
            }
        )


def test_generator_rejects_invalid_python_syntax():
    with pytest.raises(ValueError):
        _validate_generated_files(
            {
                "main.py": "def invalid(:\n    pass\n",
            }
        )


def test_generator_node_updates_workflow_state(valid_spec):
    state = {
        "agent_spec": valid_spec,
        "plan": {
            "features": {
                "retrieval_enabled": True,
                "rerank_enabled": False,
                "long_term_memory": True,
            }
        },
    }

    result = generator_node(state)

    assert "generated_files" in result
    assert "main.py" in result["generated_files"]
    assert "agent.py" in result["generated_files"]
    assert "agent_spec.json" in result["generated_files"]
