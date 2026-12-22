from __future__ import annotations

import json
from copy import deepcopy

import pytest

from backend.app.agents.generator.code_generation_context import (
    MAX_FILE_BYTES,
    CodeGenerationContextBuilder,
)
from backend.app.agents.generator.code_generation_prompt import (
    CODE_GENERATION_SYSTEM_PROMPT,
    build_code_generation_messages,
)
from backend.app.agents.generator.file_code_generator import (
    FileCodeGenerationError,
    FileCodeGenerator,
    GeneratedContentError,
    GeneratedFile,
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

VALID_SOURCE = "def run(user_input: str) -> str:\n    return user_input.upper()\n"


@pytest.fixture
def builder(
    agent_spec,
    development_plan,
    model_project_plan,
):
    return CodeGenerationContextBuilder(
        request="Build a custom text processing Agent.",
        development_plan=development_plan,
        agent_spec=agent_spec,
        project_plan=ProjectPlan.model_validate(model_project_plan),
    )


@pytest.fixture
def context(builder):
    return builder.build(
        "custom_logic.py",
        {},
    )


@pytest.fixture
def valid_response():
    return {
        "path": "custom_logic.py",
        "content": VALID_SOURCE,
    }


def test_prompt_contains_original_request(context):
    messages = build_code_generation_messages(context)

    payload = json.loads(messages[1]["content"])

    assert payload["user_request"] == context.request


def test_prompt_contains_target_file(context):
    messages = build_code_generation_messages(context)

    payload = json.loads(messages[1]["content"])

    assert payload["target_file"]["path"] == "custom_logic.py"

    assert payload["target_file"]["interfaces"]


def test_prompt_contains_project_plan(context):
    messages = build_code_generation_messages(context)

    payload = json.loads(messages[1]["content"])

    assert len(payload["project_plan"]["files"]) == 4


def test_prompt_contains_dependency_source(builder):
    context = builder.build(
        "main.py",
        {
            "custom_logic.py": VALID_SOURCE,
        },
    )

    messages = build_code_generation_messages(context)

    payload = json.loads(messages[1]["content"])

    assert payload["dependency_files"] == {
        "custom_logic.py": VALID_SOURCE,
    }


def test_prompt_is_not_template_based():
    assert "NOT a template selection system" in CODE_GENERATION_SYSTEM_PROMPT


def test_initial_prompt_has_no_repair_data(context):
    messages = build_code_generation_messages(context)

    payload = json.loads(messages[1]["content"])

    assert "previous_validation_feedback" not in payload

    assert "previous_file_content" not in payload


def test_repair_prompt_contains_feedback(context):
    messages = build_code_generation_messages(
        context,
        validation_feedback="Invalid Python syntax.",
        previous_content="def broken(",
    )

    payload = json.loads(messages[1]["content"])

    assert payload["previous_validation_feedback"] == "Invalid Python syntax."

    assert payload["previous_file_content"] == "def broken("


def test_generate_valid_python(
    context,
    valid_response,
):
    client = FakeLLMClient([valid_response])

    generator = FileCodeGenerator(client)

    result = generator.generate(context)

    assert isinstance(result, GeneratedFile)
    assert result.path == "custom_logic.py"
    assert result.content == VALID_SOURCE
    assert result.attempts == 1
    assert len(client.calls) == 1


def test_generated_file_size():
    result = GeneratedFile(
        path="example.txt",
        content="中文",
        attempts=1,
    )

    assert result.size_bytes == 6


def test_model_call_parameters(
    context,
    valid_response,
):
    client = FakeLLMClient([valid_response])

    generator = FileCodeGenerator(
        client,
        max_output_tokens=2048,
    )

    generator.generate(context)

    assert client.calls[0]["temperature"] == 0.1
    assert client.calls[0]["max_tokens"] == 2048


@pytest.mark.parametrize(
    "response",
    [
        None,
        [],
        "invalid",
        {},
        {"path": "custom_logic.py"},
        {"content": "pass"},
        {
            "path": "custom_logic.py",
            "content": "pass",
            "extra": True,
        },
    ],
)
def test_invalid_response_rejected(
    context,
    response,
):
    client = FakeLLMClient([response])

    generator = FileCodeGenerator(
        client,
        max_attempts=1,
    )

    with pytest.raises(FileCodeGenerationError) as exc:
        generator.generate(context)

    assert isinstance(
        exc.value.__cause__,
        GeneratedContentError,
    )


@pytest.mark.parametrize(
    "path",
    [
        "../custom_logic.py",
        "/custom_logic.py",
        "unexpected.py",
        "CUSTOM_LOGIC.py",
    ],
)
def test_wrong_target_path_rejected(
    context,
    path,
):
    client = FakeLLMClient(
        [
            {
                "path": path,
                "content": VALID_SOURCE,
            }
        ]
    )

    generator = FileCodeGenerator(
        client,
        max_attempts=1,
    )

    with pytest.raises(FileCodeGenerationError):
        generator.generate(context)


@pytest.mark.parametrize(
    "content",
    [
        "",
        " ",
        "\n",
        None,
        123,
        [],
        "abc\x00def",
    ],
)
def test_invalid_content_rejected(
    context,
    content,
):
    client = FakeLLMClient(
        [
            {
                "path": "custom_logic.py",
                "content": content,
            }
        ]
    )

    generator = FileCodeGenerator(
        client,
        max_attempts=1,
    )

    with pytest.raises(FileCodeGenerationError):
        generator.generate(context)


def test_oversized_content_rejected(context):
    client = FakeLLMClient(
        [
            {
                "path": "custom_logic.py",
                "content": "x" * (MAX_FILE_BYTES + 1),
            }
        ]
    )

    generator = FileCodeGenerator(
        client,
        max_attempts=1,
    )

    with pytest.raises(FileCodeGenerationError):
        generator.generate(context)


def test_python_syntax_repair(
    context,
    valid_response,
):
    invalid = {
        "path": "custom_logic.py",
        "content": "def broken(",
    }

    client = FakeLLMClient(
        [
            invalid,
            valid_response,
        ]
    )

    generator = FileCodeGenerator(client)

    result = generator.generate(context)

    assert result.attempts == 2
    assert result.content == VALID_SOURCE

    payload = json.loads(client.calls[1]["messages"][1]["content"])

    assert "Invalid Python syntax" in (payload["previous_validation_feedback"])

    assert payload["previous_file_content"] == invalid["content"]


def test_response_format_repair(
    context,
    valid_response,
):
    client = FakeLLMClient(
        [
            {"source_code": VALID_SOURCE},
            valid_response,
        ]
    )

    generator = FileCodeGenerator(client)

    result = generator.generate(context)

    assert result.attempts == 2

    payload = json.loads(client.calls[1]["messages"][1]["content"])

    assert "previous_validation_feedback" in payload


def test_unresolved_syntax_error(
    context,
):
    invalid = {
        "path": "custom_logic.py",
        "content": "def broken(",
    }

    client = FakeLLMClient(
        [
            invalid,
            invalid,
        ]
    )

    generator = FileCodeGenerator(
        client,
        max_attempts=2,
    )

    with pytest.raises(
        FileCodeGenerationError,
        match=r"after 2 attempt",
    ):
        generator.generate(context)

    assert len(client.calls) == 2


def test_model_error_does_not_retry(context):
    error = RuntimeError("Model context size exceeded.")

    client = FakeLLMClient([error])

    generator = FileCodeGenerator(
        client,
        max_attempts=3,
    )

    with pytest.raises(FileCodeGenerationError) as exc:
        generator.generate(context)

    assert exc.value.__cause__ is error
    assert len(client.calls) == 1


def test_python_code_fences_rejected(context):
    client = FakeLLMClient(
        [
            {
                "path": "custom_logic.py",
                "content": ("```python\n" + VALID_SOURCE + "```"),
            }
        ]
    )

    generator = FileCodeGenerator(
        client,
        max_attempts=1,
    )

    with pytest.raises(FileCodeGenerationError):
        generator.generate(context)


def test_generate_markdown(builder):
    context = builder.build(
        "README.md",
        {},
    )

    content = "# Custom Agent\n\n```powershell\npython main.py\n```\n"

    client = FakeLLMClient(
        [
            {
                "path": "README.md",
                "content": content,
            }
        ]
    )

    result = FileCodeGenerator(client).generate(context)

    assert result.content == content


@pytest.mark.parametrize(
    "content",
    [
        '{"enabled":true}',
        '{"name":"测试"}',
        "[1,2,3]",
    ],
)
def test_valid_json_content(content):
    FileCodeGenerator._validate_content(
        "config/settings.json",
        content,
    )


@pytest.mark.parametrize(
    "content",
    [
        '{"enabled":}',
        '{"value":NaN}',
        '{"value":Infinity}',
        '{"value":-Infinity}',
        '{"name":"a","name":"b"}',
        "```json\n{}\n```",
    ],
)
def test_invalid_json_content(content):
    with pytest.raises(GeneratedContentError):
        FileCodeGenerator._validate_content(
            "config/settings.json",
            content,
        )


def test_generated_code_is_not_executed(context):
    source = "raise RuntimeError('Generated code must not execute')\n"

    client = FakeLLMClient(
        [
            {
                "path": "custom_logic.py",
                "content": source,
            }
        ]
    )

    result = FileCodeGenerator(client).generate(context)

    assert result.content == source


def test_generation_does_not_mutate_context(
    context,
    valid_response,
):
    original = deepcopy(context.to_payload())

    client = FakeLLMClient([valid_response])

    FileCodeGenerator(client).generate(context)

    assert context.to_payload() == original


@pytest.mark.parametrize(
    "value",
    [0, 6, True, "2"],
)
def test_invalid_max_attempts(value):
    with pytest.raises(ValueError):
        FileCodeGenerator(
            FakeLLMClient([]),
            max_attempts=value,
        )


@pytest.mark.parametrize(
    "value",
    [255, 32769, True, "4096"],
)
def test_invalid_max_output_tokens(value):
    with pytest.raises(ValueError):
        FileCodeGenerator(
            FakeLLMClient([]),
            max_output_tokens=value,
        )


def test_truncated_output_retries_with_higher_token_budget(context, valid_response):
    from backend.app.llm.base import LLMResponseError

    client = FakeLLMClient(
        [
            LLMResponseError("JSON output truncated (finish_reason=length; max_tokens=2048)."),
            valid_response,
        ]
    )
    generator = FileCodeGenerator(client, max_attempts=2, max_output_tokens=2048)
    result = generator.generate(context)
    assert result.attempts == 2
    assert client.calls[0]["max_tokens"] == 2048
    assert client.calls[1]["max_tokens"] >= 4096


def test_invalid_client_rejected():
    with pytest.raises(TypeError):
        FileCodeGenerator(object())


def test_invalid_context_rejected():
    generator = FileCodeGenerator(FakeLLMClient([]))

    with pytest.raises(TypeError):
        generator.generate({})


def test_kb_qa_test_template_skips_llm(
    agent_spec,
    development_plan,
    model_project_plan,
):
    """Contract test skeletons land without calling the model (fd416ada follow-up)."""
    plan = deepcopy(model_project_plan)
    plan["files"].append(
        {
            "path": "tests/test_vectorstore.py",
            "kind": "test",
            "purpose": "Vector store contract tests.",
            "implementation_requirements": [
                "Seed before dimension-mismatch ValueError.",
            ],
            "depends_on": [],
        }
    )
    builder = CodeGenerationContextBuilder(
        request=(
            "研发一个可独立运行的本地知识库问答 Agent：支持加载本地文档并回答；"
            "命令行入口；自动化测试。"
        ),
        development_plan=development_plan,
        agent_spec=agent_spec,
        project_plan=ProjectPlan.model_validate(plan),
    )
    context = builder.build("tests/test_vectorstore.py", {})
    client = FakeLLMClient([])  # would raise if LLM were called
    result = FileCodeGenerator(client).generate(context)
    assert result.attempts == 0
    assert len(client.calls) == 0
    assert "test_contract_dimension_mismatch_requires_seeded_store" in result.content
    compile(result.content, "tests/test_vectorstore.py", "exec")


def test_kb_qa_repair_does_not_wipe_existing_with_template(
    agent_spec,
    development_plan,
    model_project_plan,
):
    """Repair must keep existing tests; templates are generate-only."""
    from backend.app.agents.generator.generated_file_validator import (
        GeneratedFileValidator,
    )

    plan = deepcopy(model_project_plan)
    plan["files"].extend(
        [
            {
                "path": "vectorstore.py",
                "kind": "source",
                "purpose": "Vector store.",
                "implementation_requirements": ["class VectorStore"],
                "depends_on": [],
            },
            {
                "path": "tests/test_vectorstore.py",
                "kind": "test",
                "purpose": "Vector store contract tests.",
                "implementation_requirements": [
                    "Seed before dimension-mismatch ValueError.",
                ],
                "depends_on": [],
            },
        ]
    )
    plan["dependencies"] = [
        {
            "name": "pytest",
            "version_constraint": ">=7.0",
            "purpose": "tests",
        }
    ]
    builder = CodeGenerationContextBuilder(
        request=(
            "研发一个可独立运行的本地知识库问答 Agent：支持加载本地文档并回答；"
            "命令行入口；自动化测试。"
        ),
        development_plan=development_plan,
        agent_spec=agent_spec,
        project_plan=ProjectPlan.model_validate(plan),
    )
    context = builder.build(
        "tests/test_vectorstore.py",
        {"vectorstore.py": "class VectorStore:\n    pass\n"},
    )
    existing = (
        "import pytest\n\n"
        "def test_project_specific_behavior():\n"
        "    assert True\n"
    )
    client = FakeLLMClient([])
    repaired = FileCodeGenerator(
        client,
        validator=GeneratedFileValidator(),
    ).repair(context, existing)
    assert "test_project_specific_behavior" in repaired.content
    assert len(client.calls) == 0
    # Heal may append contract stubs, but must not replace the whole module.
    assert "test_contract_dimension_mismatch_requires_seeded_store" in repaired.content


def _kb_qa_template_plan(model_project_plan):
    plan = deepcopy(model_project_plan)
    plan["files"] = [
        {
            "path": "main.py",
            "kind": "source",
            "purpose": "CLI",
            "implementation_requirements": ["argparse load ask"],
            "depends_on": [],
        },
        {
            "path": "document_loader.py",
            "kind": "source",
            "purpose": "Loader",
            "implementation_requirements": ["chunk_text"],
            "depends_on": [],
        },
        {
            "path": "vectorstore.py",
            "kind": "source",
            "purpose": "Store",
            "implementation_requirements": ["class VectorStore"],
            "depends_on": [],
        },
        {
            "path": "tools.py",
            "kind": "source",
            "purpose": "Tools",
            "implementation_requirements": ["load_local_documents"],
            "depends_on": [],
        },
        {
            "path": "agent.py",
            "kind": "source",
            "purpose": "Agent",
            "implementation_requirements": ["ask -> str"],
            "depends_on": [],
        },
        {
            "path": "tests/test_document_loader.py",
            "kind": "test",
            "purpose": "loader tests",
            "implementation_requirements": ["clamp overlap"],
            "depends_on": [],
        },
        {
            "path": "tests/test_vectorstore.py",
            "kind": "test",
            "purpose": "store tests",
            "implementation_requirements": ["seed then ValueError"],
            "depends_on": [],
        },
        {
            "path": "tests/test_agent.py",
            "kind": "test",
            "purpose": "agent tests",
            "implementation_requirements": ["ask returns str"],
            "depends_on": [],
        },
        {
            "path": "tests/test_tools.py",
            "kind": "test",
            "purpose": "tools tests",
            "implementation_requirements": ["empty dir"],
            "depends_on": [],
        },
    ]
    plan["dependencies"] = [
        {"name": "pytest", "version_constraint": ">=7.0", "purpose": "tests"}
    ]
    plan["entrypoint"] = "main.py"
    return plan


@pytest.mark.parametrize(
    "target_path",
    [
        "tests/test_document_loader.py",
        "tests/test_vectorstore.py",
        "tests/test_agent.py",
        "tests/test_tools.py",
    ],
)
def test_kb_qa_test_templates_pass_advanced_validator(
    target_path,
    agent_spec,
    development_plan,
    model_project_plan,
):
    """Production codegen enables GeneratedFileValidator; all templates must pass it."""
    from backend.app.agents.generator.generated_file_validator import (
        GeneratedFileValidator,
    )

    plan = _kb_qa_template_plan(model_project_plan)
    builder = CodeGenerationContextBuilder(
        request=(
            "研发一个可独立运行的本地知识库问答 Agent：支持加载本地文档并回答；"
            "命令行入口；自动化测试。"
        ),
        development_plan=development_plan,
        agent_spec=agent_spec,
        project_plan=ProjectPlan.model_validate(plan),
    )
    generated = {
        "main.py": "def main():\n    return 0\n",
        "document_loader.py": "def chunk_text(text, chunk_size=10, overlap=0):\n    return [text]\n",
        "vectorstore.py": "class VectorStore:\n    pass\n",
        "tools.py": "def load_local_documents(path):\n    return []\n",
        "agent.py": "class Agent:\n    def ask(self, q):\n        return 'x'\n",
    }
    context = builder.build(target_path, generated)
    client = FakeLLMClient([])
    result = FileCodeGenerator(
        client,
        validator=GeneratedFileValidator(),
    ).generate(context)
    assert result.attempts == 0
    assert len(client.calls) == 0
    compile(result.content, target_path, "exec")
