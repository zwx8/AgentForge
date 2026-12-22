from __future__ import annotations

import ast
from copy import deepcopy

import pytest

from backend.app.agents.generator.code_generation_context import (
    CodeGenerationContextBuilder,
)
from backend.app.agents.generator.generated_file_validator import (
    GeneratedFileValidationError,
    GeneratedFileValidator,
    align_imports_with_declared_dependencies,
    heal_chunk_overlap_clamp,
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

VALID_SOURCE = "def run(user_input: str) -> str:\n    return user_input.upper()\n"


@pytest.fixture
def builder(
    agent_spec,
    development_plan,
    model_project_plan,
):
    return CodeGenerationContextBuilder(
        request="Build a custom Agent.",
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
def validator():
    return GeneratedFileValidator()


def issue_codes(result):
    return {issue.code for issue in result.issues}


def test_valid_source(
    validator,
    context,
):
    result = validator.validate(
        context,
        VALID_SOURCE,
    )

    assert result.passed
    assert result.issue_count == 0
    assert result.path == "custom_logic.py"


def test_invalid_syntax(
    validator,
    context,
):
    result = validator.validate(
        context,
        "def broken(",
    )

    assert not result.passed
    assert "INVALID_SYNTAX" in issue_codes(result)


def test_empty_content(
    validator,
    context,
):
    result = validator.validate(
        context,
        " \n",
    )

    assert "EMPTY_CONTENT" in issue_codes(result)


def test_missing_interface(
    validator,
    context,
):
    result = validator.validate(
        context,
        "def other():\n    return 1\n",
    )

    assert "MISSING_INTERFACE" in issue_codes(result)


@pytest.mark.parametrize(
    "signature",
    [
        "def run():",
        "def run(value):",
        "def run(user_input, extra):",
        "def run(user_input='default'):",
        "def run(*args):",
        "def run(*, user_input):",
    ],
)
def test_signature_mismatch(
    validator,
    context,
    signature,
):
    source = signature + "\n    return 'result'\n"

    result = validator.validate(
        context,
        source,
    )

    assert "SIGNATURE_MISMATCH" in issue_codes(result)


def test_async_interface_mismatch(
    validator,
    context,
):
    result = validator.validate(
        context,
        "async def run(user_input):\n    return user_input\n",
    )

    assert "INTERFACE_KIND_MISMATCH" in issue_codes(result)


def test_annotations_not_required_to_match(
    validator,
    context,
):
    result = validator.validate(
        context,
        "def run(user_input):\n    return user_input\n",
    )

    assert result.passed


@pytest.mark.parametrize(
    "statement",
    [
        "import json",
        "import pathlib",
        "from typing import Any",
        "from collections import Counter",
        "import math",
    ],
)
def test_standard_library_imports(
    validator,
    context,
    statement,
):
    result = validator.validate(
        context,
        statement + "\n" + VALID_SOURCE,
    )

    assert result.passed


def test_undeclared_local_import(
    validator,
    context,
):
    result = validator.validate(
        context,
        "import main\n" + VALID_SOURCE,
    )

    assert "UNDECLARED_LOCAL_IMPORT" in issue_codes(result)


def test_test_file_may_import_undeclared_project_modules(
    validator,
    builder,
):
    """e39980: tests import config/engine without listing every depends_on."""
    context = builder.build(
        "tests/test_custom_logic.py",
        {"custom_logic.py": VALID_SOURCE, "main.py": "print('ok')\n"},
    )
    # depends_on only lists custom_logic.py; importing main must still be allowed.
    result = validator.validate(
        context,
        "import main\nfrom custom_logic import run\n\ndef test_run():\n    assert run('a') == 'A'\n",
    )
    assert "UNDECLARED_LOCAL_IMPORT" not in issue_codes(result)


def test_declared_local_import(
    validator,
    builder,
):
    context = builder.build(
        "main.py",
        {
            "custom_logic.py": VALID_SOURCE,
        },
    )

    result = validator.validate(
        context,
        "from custom_logic import run\nprint(run('hello'))\n",
    )

    assert "UNDECLARED_LOCAL_IMPORT" not in issue_codes(result)

    assert "UNDECLARED_EXTERNAL_IMPORT" not in issue_codes(result)


def test_unknown_external_import(
    validator,
    context,
):
    result = validator.validate(
        context,
        "import imaginary_package\n" + VALID_SOURCE,
    )

    assert "UNDECLARED_EXTERNAL_IMPORT" in issue_codes(result)


def test_align_pypdf_import_to_declared_pypdf2():
    """90c515: codegen wrote pypdf while the plan only declared PyPDF2."""
    deps = [
        {
            "name": "PyPDF2",
            "version_constraint": ">=3.0.0",
            "purpose": "PDF text extraction",
        }
    ]
    source = (
        "from pypdf import PdfReader\n"
        "import pypdf\n"
        "def load(path: str) -> str:\n"
        "    return path\n"
    )
    aligned = align_imports_with_declared_dependencies(source, deps)
    assert "from PyPDF2 import PdfReader" in aligned
    assert "import PyPDF2" in aligned
    assert "import pypdf" not in aligned
    assert "from pypdf" not in aligned


def test_align_pypdf2_import_to_declared_pypdf():
    deps = [
        {
            "name": "pypdf",
            "version_constraint": ">=4.0.0",
            "purpose": "PDF text extraction",
        }
    ]
    source = "import PyPDF2\nfrom PyPDF2 import PdfReader\n"
    aligned = align_imports_with_declared_dependencies(source, deps)
    assert "import pypdf" in aligned
    assert "from pypdf import PdfReader" in aligned
    assert "PyPDF2" not in aligned


@pytest.mark.parametrize(
    "statement",
    [
        "from backend.app.llm.base import LLMClient",
        "import backend.app.schemas",
        "import agentforge",
    ],
)
def test_platform_import_rejected(
    validator,
    context,
    statement,
):
    result = validator.validate(
        context,
        statement + "\n" + VALID_SOURCE,
    )

    assert "PLATFORM_IMPORT" in issue_codes(result)


@pytest.mark.parametrize(
    ("package", "statement"),
    [
        ("requests", "import requests"),
        ("python-dotenv", "import dotenv"),
        ("pillow", "from PIL import Image"),
        ("scikit-learn", "import sklearn"),
        ("faiss-cpu", "import faiss"),
        ("pyyaml", "import yaml"),
        # 90c515: plan declares PyPDF2, codegen often imports pypdf (or vice versa).
        ("PyPDF2", "import pypdf"),
        ("PyPDF2", "import PyPDF2"),
        ("pypdf", "import PyPDF2"),
        ("pypdf", "from pypdf import PdfReader"),
    ],
)
def test_declared_external_import(
    validator,
    agent_spec,
    development_plan,
    model_project_plan,
    package,
    statement,
):
    plan_data = deepcopy(model_project_plan)

    plan_data["dependencies"] = [
        {
            "name": package,
            "version_constraint": "",
            "purpose": "Required application dependency.",
        }
    ]

    builder = CodeGenerationContextBuilder(
        request="Build a custom Agent.",
        development_plan=development_plan,
        agent_spec=agent_spec,
        project_plan=ProjectPlan.model_validate(plan_data),
    )

    context = builder.build(
        "custom_logic.py",
        {},
    )

    result = validator.validate(
        context,
        statement + "\n" + VALID_SOURCE,
    )

    assert result.passed


@pytest.mark.parametrize(
    "body",
    [
        "pass",
        "...",
        "raise NotImplementedError",
        "raise NotImplementedError('TODO')",
        '"""Implementation pending."""',
    ],
)
def test_placeholder_implementation(
    validator,
    context,
    body,
):
    source = f"def run(user_input):\n    {body}\n"

    result = validator.validate(
        context,
        source,
    )

    assert "PLACEHOLDER_IMPLEMENTATION" in issue_codes(result)


def test_abstract_method_allowed(
    validator,
    context,
):
    source = (
        "from abc import ABC, abstractmethod\n"
        "class Base(ABC):\n"
        "    @abstractmethod\n"
        "    def execute(self):\n"
        "        pass\n\n" + VALID_SOURCE
    )

    result = validator.validate(
        context,
        source,
    )

    assert result.passed


def test_multiple_issues_collected(
    validator,
    context,
):
    result = validator.validate(
        context,
        "import imaginary_package\ndef run():\n    pass\n",
    )

    assert issue_codes(result) == {
        "SIGNATURE_MISMATCH",
        "UNDECLARED_EXTERNAL_IMPORT",
        "PLACEHOLDER_IMPLEMENTATION",
    }


def test_feedback_contains_issue_codes(
    validator,
    context,
):
    result = validator.validate(
        context,
        "def run():\n    pass\n",
    )

    feedback = result.to_feedback()

    assert "SIGNATURE_MISMATCH" in feedback
    assert "PLACEHOLDER_IMPLEMENTATION" in feedback


def test_require_valid_passes(
    validator,
    context,
):
    result = validator.require_valid(
        context,
        VALID_SOURCE,
    )

    assert result.passed


def test_require_valid_raises(
    validator,
    context,
):
    with pytest.raises(GeneratedFileValidationError) as exc:
        validator.require_valid(
            context,
            "def run():\n    pass\n",
        )

    assert not exc.value.result.passed


def test_non_python_file(
    validator,
    builder,
):
    context = builder.build(
        "README.md",
        {},
    )

    result = validator.validate(
        context,
        "# Custom Agent\n",
    )

    assert result.passed


def test_generated_code_not_executed(
    validator,
    context,
):
    source = "raise RuntimeError('Do not execute')\n" + VALID_SOURCE

    result = validator.validate(
        context,
        source,
    )

    assert result.passed


def test_context_not_mutated(
    validator,
    context,
):
    original = deepcopy(context.to_payload())

    validator.validate(
        context,
        VALID_SOURCE,
    )

    assert context.to_payload() == original


def test_invalid_relative_import(
    validator,
    context,
):
    result = validator.validate(
        context,
        "from ..unknown import run\n" + VALID_SOURCE,
    )

    assert "INVALID_RELATIVE_IMPORT" in issue_codes(result)


def test_heal_top_level_relative_imports_rewrites_flat_modules():
    """b0f098: vectorstore.py `from .config` escapes the package; heal to absolute."""
    from backend.app.agents.generator.generated_file_validator import (
        heal_top_level_relative_imports,
    )

    source = (
        "from __future__ import annotations\n"
        "from .config import VECTOR_STORE_PATH\n"
        "from . import llm_client\n"
        "class VectorStore:\n"
        "    pass\n"
    )
    healed = heal_top_level_relative_imports(source, path="vectorstore.py")
    assert "from .config" not in healed
    assert "from config import VECTOR_STORE_PATH" in healed
    assert "import llm_client" in healed
    # Package layouts keep relative imports.
    pkg = "from .sibling import x\n"
    assert heal_top_level_relative_imports(pkg, path="pkg/mod.py") == pkg


def test_invalid_context(validator):
    with pytest.raises(TypeError):
        validator.validate(
            {},
            VALID_SOURCE,
        )


def test_invalid_content_type(
    validator,
    context,
):
    with pytest.raises(TypeError):
        validator.validate(
            context,
            None,
        )


@pytest.mark.parametrize(
    ("signature", "expected_type", "expected_name"),
    [
        (
            "run(value: str) -> str",
            ast.FunctionDef,
            "run",
        ),
        (
            "def run(value: str) -> str",
            ast.FunctionDef,
            "run",
        ),
        (
            "def run(value: str) -> str:",
            ast.FunctionDef,
            "run",
        ),
        (
            "def run(value: str) -> str: ...",
            ast.FunctionDef,
            "run",
        ),
        (
            "async run(value: str) -> str",
            ast.AsyncFunctionDef,
            "run",
        ),
        (
            "async def run(value: str) -> str",
            ast.AsyncFunctionDef,
            "run",
        ),
        (
            "async def run(value: str) -> str:",
            ast.AsyncFunctionDef,
            "run",
        ),
        (
            "class Agent",
            ast.ClassDef,
            "Agent",
        ),
        (
            "class Agent:",
            ast.ClassDef,
            "Agent",
        ),
        (
            "class Agent: ...",
            ast.ClassDef,
            "Agent",
        ),
        (
            "def run(value):\n    return value",
            ast.FunctionDef,
            "run",
        ),
        (
            "  run(value: str) -> str  ",
            ast.FunctionDef,
            "run",
        ),
    ],
)
def test_parse_interface_supported_formats(
    signature,
    expected_type,
    expected_name,
):
    result = GeneratedFileValidator._parse_interface(signature)

    assert isinstance(result, expected_type)
    assert result.name == expected_name


@pytest.mark.parametrize(
    "signature",
    [
        "",
        "   ",
        "Process user input and return a result.",
        "def broken(",
        "123",
    ],
)
def test_parse_interface_unsupported_formats(
    signature,
):
    result = GeneratedFileValidator._parse_interface(signature)

    assert result is None


def test_parse_interface_preserves_parameters():
    result = GeneratedFileValidator._parse_interface(
        "run(value: str, limit: int = 10, *, strict: bool = True) -> str"
    )

    assert isinstance(result, ast.FunctionDef)

    assert [argument.arg for argument in result.args.args] == ["value", "limit"]

    assert len(result.args.defaults) == 1

    assert [argument.arg for argument in result.args.kwonlyargs] == ["strict"]

    assert result.args.kw_defaults[0] is not None


def test_parse_interface_does_not_execute_code():
    result = GeneratedFileValidator._parse_interface("def run(value=undefined_function()): ...")

    assert isinstance(result, ast.FunctionDef)
    assert result.name == "run"


@pytest.mark.parametrize(
    ("statement", "declared", "expected"),
    [
        ("from sample_pkg.logic import run", True, None),
        ("import sample_pkg.logic", True, None),
        ("from sample_pkg import logic", True, None),
        ("from sample_pkg.logic import run", False, "UNDECLARED_LOCAL_IMPORT"),
        ("import sample_pkg.missing", True, "UNKNOWN_LOCAL_MODULE"),
        ("import imaginary_package", True, "UNDECLARED_EXTERNAL_IMPORT"),
    ],
)
def test_src_layout_imports(
    validator,
    agent_spec,
    development_plan,
    model_project_plan,
    statement,
    declared,
    expected,
):
    plan = deepcopy(model_project_plan)
    for file in plan["files"]:
        if file["path"] == "custom_logic.py":
            file["path"] = "src/sample_pkg/logic.py"
        file["depends_on"] = [
            "src/sample_pkg/logic.py" if path == "custom_logic.py" else path
            for path in file.get("depends_on", [])
        ]
        if file["path"] == "main.py" and not declared:
            file["depends_on"] = []
    builder = CodeGenerationContextBuilder(
        request="Build a custom Agent.",
        development_plan=development_plan,
        agent_spec=agent_spec,
        project_plan=ProjectPlan.model_validate(plan),
    )
    sources = {"src/sample_pkg/logic.py": VALID_SOURCE} if declared else {}
    context = builder.build("main.py", sources)
    result = validator.validate(context, statement + "\n")
    if expected is None:
        assert result.passed
    else:
        assert expected in issue_codes(result)


def test_src_layout_relative_imports():
    modules = {"sample_pkg.logic": "src/sample_pkg/logic.py"}
    node = ast.parse("from .logic import run").body[0]
    assert GeneratedFileValidator._import_names(node, "src/sample_pkg/main.py", modules) == [
        "sample_pkg.logic"
    ]
    node = ast.parse("from ..logic import run").body[0]
    assert GeneratedFileValidator._import_names(node, "src/sample_pkg/main.py", modules) == [
        "<invalid-relative-import>"
    ]


@pytest.mark.parametrize(
    "source,expected",
    [
        ("class Engine:\n    def run(self, value):\n        return value\n", None),
        ("class Engine:\n    def other(self, value):\n        return value\n", "MISSING_INTERFACE"),
        (
            "class Engine:\n    @staticmethod\n    def run(self, value):\n        return value\n",
            "SIGNATURE_MISMATCH",
        ),
    ],
)
def test_owned_method_source(validator, context, source, expected):
    from dataclasses import replace

    from backend.app.schemas.project_plan import ProjectInterface

    target = context.target_file.model_copy(
        update={
            "interfaces": [
                ProjectInterface(name="Engine", signature="class Engine", description="Engine"),
                ProjectInterface(
                    name="Engine.run", signature="def run(self, value)", description="Run"
                ),
            ]
        }
    )
    result = validator.validate(replace(context, target_file=target), source)
    if expected is None:
        assert result.passed
    else:
        assert expected in issue_codes(result)


def test_heal_brittle_sliding_window_handles_nested_expected_window_count():
    """174ab7: ``_expected_window_count(len(...), ...)`` has nested parens."""
    from backend.app.agents.generator.generated_file_validator import (
        heal_brittle_sliding_window_count_tests,
    )

    source = (
        "    def test_negative_overlap_is_treated_as_zero(self) -> None:\n"
        "        chunks = chunker.chunk_text(text, chunk_size=10, overlap=-5)\n"
        "        assert len(chunks) == _expected_window_count(len(NO_WHITESPACE_TEXT), 10, 10)\n"
        "        assert all(len(chunk) <= 10 for chunk in chunks)\n"
    )
    healed = heal_brittle_sliding_window_count_tests(source)
    assert "_expected_window_count" not in healed
    assert "assert len(chunks) >= 1" in healed


def test_heal_brittle_sliding_window_preserves_method_indent():
    """174ab7 follow-up: brittle-count heal must not emit IndentationError."""
    from backend.app.agents.generator.generated_file_validator import (
        heal_brittle_sliding_window_count_tests,
        heal_kb_qa_generated_content,
    )

    source = (
        "class TestSliding:\n"
        "    def test_effective_overlap_never_reaches_chunk_size(self) -> None:\n"
        "        chunks = chunker.chunk_text(text, chunk_size=10, overlap=50)\n"
        "        assert len(chunks) == len(text) - 10 + 1\n"
        "        for index in range(len(chunks) - 1):\n"
        "            assert chunks[index + 1]\n"
    )
    healed = heal_brittle_sliding_window_count_tests(source)
    compile(healed, "<heal>", "exec")
    assert "assert len(chunks) >= 1" in healed
    assert "        assert all(len(chunk) <= 10 for chunk in chunks)" in healed

    via_bundle = heal_kb_qa_generated_content(
        source, path="tests/test_document_loader.py"
    )
    compile(via_bundle, "<heal_bundle>", "exec")


def test_heals_fix_174ab7_history_and_chunk_assertion_patterns():
    """174ab7: history window + brittle chunk counts must be rewritten before pytest."""
    from backend.app.agents.generator.generated_file_validator import (
        heal_kb_qa_generated_content,
    )

    history = '''
def test_history_keeps_only_most_recent_turns(retrieval, chat_double):
    agent = Agent(history_turns=2)
    agent.ask("q1")
    agent.ask("q2")
    agent.ask("q3")
    assert len(agent.history) == 4
    assert agent.history[0]["content"] == "q1"

def test_history_window_of_one_keeps_latest_pair(retrieval, chat_double):
    agent = Agent(history_turns=1)
    agent.ask("q1")
    agent.ask("q2")
    agent.ask("q3")
    assert len(chat_double["messages"]) == 1
    messages = chat_double["messages"][0]
    assert messages[0]["role"] == "system"

def test_history_trims_to_max_messages(retrieval, chat_double):
    agent = Agent(history_turns=3)
    for index in range(1, 8):
        agent.ask(f"q{index}")
    assert len(agent.history) == 6
    assert agent.history[0]["content"] == "q2"
'''
    healed_h = heal_kb_qa_generated_content(history, path="tests/test_agent.py")
    assert 'history[0]["content"] == "q2"' in healed_h
    assert 'history[0]["content"] == "q5"' in healed_h
    assert 'len(chat_double["messages"]) == 1' not in healed_h
    assert 'chat_double["messages"][-1]' in healed_h

    chunker = '''
def test_step_one_window_count_formula_for_long_paragraph() -> None:
    chunks = chunk_text(text, chunk_size=10, overlap=9)
    assert len(chunks) == len(text) - 10 + 1
    assert len(chunks) == 51
    assert all(len(chunk) == 10 for chunk in chunks)
'''
    healed_c = heal_kb_qa_generated_content(chunker, path="tests/test_chunker.py")
    assert "len(chunks) == 51" not in healed_c
    assert "len(chunk) == 10" not in healed_c
    assert "len(chunk) <= 10" in healed_c


def test_heal_vectorstore_dimension_mismatch_seeds_before_validate():
    """a818e286: LLM kept emitting empty-store dimension tests; heal before gate."""
    from backend.app.agents.generator.generated_file_validator import (
        heal_kb_qa_generated_content,
        validate_kb_qa_codegen_contract,
    )

    kb_request = (
        "研发一个可独立运行的本地知识库问答 Agent：支持加载本地文档并回答；命令行入口。"
    )
    bad = (
        "def test_cosine_similarity_rejects_dimension_mismatch(store):\n"
        "    with pytest.raises(ValueError):\n"
        "        store.search([1.0, 0.0, 0.0], top_k=1)\n"
    )
    assert validate_kb_qa_codegen_contract(
        bad, path="tests/test_vectorstore.py", request=kb_request
    )
    healed = heal_kb_qa_generated_content(bad, path="tests/test_vectorstore.py")
    assert "store.add" in healed or "add_chunks" in healed
    # Canonical seed: chunks= before embeddings=.
    assert "chunks=" in healed and "embeddings=" in healed
    assert healed.index("chunks=") < healed.index("embeddings=")
    assert not validate_kb_qa_codegen_contract(
        healed, path="tests/test_vectorstore.py", request=kb_request
    )


def test_heal_store_save_after_index_inserts_before_return():
    """01f7b7: missing store.save() after add must be healed before the gate."""
    from backend.app.agents.generator.generated_file_validator import (
        heal_kb_qa_generated_content,
        heal_store_save_after_index,
        validate_kb_qa_codegen_contract,
    )

    kb_request = (
        "研发一个可独立运行的本地知识库问答 Agent：支持加载本地文档并回答；命令行入口。"
    )
    bad = (
        "from config import get_vector_store_path\n"
        "from vectorstore import VectorStore\n"
        "\n"
        "def load_local_documents(path):\n"
        "    store = VectorStore(get_vector_store_path())\n"
        "    store.add(chunks=[{'text': 'a'}], embeddings=[[1.0]])\n"
        "    return {'index_status': 'success', 'chunk_count': 1}\n"
        "\n"
        "def search_knowledge_base(query, top_k=3):\n"
        "    store = VectorStore(get_vector_store_path())\n"
        "    return {'retrieved_chunks': [], 'source_documents': [], "
        "'relevance_scores': []}\n"
    )
    assert validate_kb_qa_codegen_contract(
        bad, path="tools.py", request=kb_request
    )
    healed = heal_store_save_after_index(bad, path="tools.py")
    assert "store.save()" in healed
    assert healed.index("store.save()") < healed.index(
        "return {'index_status': 'success'"
    )
    again = heal_kb_qa_generated_content(bad, path="tools.py")
    assert "store.save()" in again
    assert not validate_kb_qa_codegen_contract(
        again, path="tools.py", request=kb_request
    )


def test_validate_rejects_embeddings_first_add_and_knowledge_retrieval_only():
    """Single API surface: add(chunks, embeddings) + search_knowledge_base."""
    from backend.app.agents.generator.generated_file_validator import (
        heal_kb_qa_generated_content,
        validate_kb_qa_codegen_contract,
    )

    kb_request = (
        "研发一个可独立运行的本地知识库问答 Agent：支持加载本地文档并回答；命令行入口。"
    )
    bad_vs = (
        "import json\n"
        "from pathlib import Path\n"
        "class VectorStore:\n"
        "    def __init__(self, path):\n"
        "        self.path = path\n"
        "        if Path(path).exists():\n"
        "            json.load(open(path))\n"
        "    def save(self):\n"
        "        Path(self.path).write_text('{}')\n"
        "    def add(self, embeddings, chunks):\n"
        "        self.embeddings = embeddings\n"
        "        self.chunks = chunks\n"
        "    def search(self, q, top_k=1):\n"
        "        return []\n"
    )
    issues = validate_kb_qa_codegen_contract(
        bad_vs, path="vectorstore.py", request=kb_request
    )
    assert any("chunks" in item and "embeddings" in item for item in issues)

    healed_vs = heal_kb_qa_generated_content(bad_vs, path="vectorstore.py")
    assert "def add(self, chunks" in healed_vs
    assert not validate_kb_qa_codegen_contract(
        healed_vs, path="vectorstore.py", request=kb_request
    )

    bad_tools = (
        "def knowledge_retrieval(query, top_k=3):\n"
        "    return {}\n"
        "def load_local_documents(path):\n"
        "    store.add([]); store.save()\n"
    )
    tools_issues = validate_kb_qa_codegen_contract(
        bad_tools, path="tools.py", request=kb_request
    )
    assert any("search_knowledge_base" in item for item in tools_issues)

    healed_tools = heal_kb_qa_generated_content(bad_tools, path="tools.py")
    assert "def search_knowledge_base" in healed_tools

    bad_agent = (
        "import tools\n"
        "class Agent:\n"
        "    def ask(self, question: str) -> str:\n"
        "        tools.knowledge_retrieval(question)\n"
        "        return '无法回答'\n"
    )
    agent_issues = validate_kb_qa_codegen_contract(
        bad_agent, path="agent.py", request=kb_request
    )
    assert any("search_knowledge_base" in item for item in agent_issues)
    healed_agent = heal_kb_qa_generated_content(bad_agent, path="agent.py")
    assert "search_knowledge_base" in healed_agent
    assert not validate_kb_qa_codegen_contract(
        healed_agent, path="agent.py", request=kb_request
    )


def test_validate_rejects_invented_apis_and_heal_bridges_aliases():
    """Invented retrieval/add/chunk signatures: heal when possible, else hard reject."""
    from backend.app.agents.generator.generated_file_validator import (
        heal_kb_qa_generated_content,
        validate_kb_qa_codegen_contract,
    )

    kb_request = (
        "研发一个可独立运行的本地知识库问答 Agent：支持加载本地文档并回答；命令行入口。"
    )

    # 1) chunk_text required source → reject; heal makes source optional.
    bad_chunk = (
        "def chunk_text(text: str, source: str, chunk_size: int = 500, "
        "overlap: int = 50) -> list:\n"
        "    return [{'text': text, 'source': source}]\n"
    )
    chunk_issues = validate_kb_qa_codegen_contract(
        bad_chunk, path="chunker.py", request=kb_request
    )
    assert any("optional" in item.casefold() and "source" in item for item in chunk_issues)
    healed_chunk = heal_kb_qa_generated_content(bad_chunk, path="chunker.py")
    assert 'source: str = ""' in healed_chunk
    assert not validate_kb_qa_codegen_contract(
        healed_chunk, path="chunker.py", request=kb_request
    )

    # 2) Sole query_knowledge_base alias → heal renames; validate rejects unbridged.
    bad_tools = (
        "def query_knowledge_base(query, top_k=3):\n"
        "    store = VectorStore(get_vector_store_path())\n"
        "    return {'retrieved_chunks': [], 'source_documents': [], "
        "'relevance_scores': []}\n"
        "def load_local_documents(path):\n"
        "    store = VectorStore(get_vector_store_path())\n"
        "    store.add(chunks=[], embeddings=[])\n"
        "    store.save()\n"
        "    return {'index_status': 'success'}\n"
    )
    tools_issues = validate_kb_qa_codegen_contract(
        bad_tools, path="tools.py", request=kb_request
    )
    assert any("invented aliases" in item for item in tools_issues)
    healed_tools = heal_kb_qa_generated_content(bad_tools, path="tools.py")
    assert "def search_knowledge_base" in healed_tools
    assert "def query_knowledge_base" not in healed_tools
    assert not validate_kb_qa_codegen_contract(
        healed_tools, path="tools.py", request=kb_request
    )

    # 3) Alias present alongside canonical but not forwarding → reject.
    dual = (
        "def search_knowledge_base(query, top_k=3):\n"
        "    store = VectorStore(get_vector_store_path())\n"
        "    return {'retrieved_chunks': []}\n"
        "def knowledge_retrieval(query, top_k=3):\n"
        "    return {'retrieved_chunks': []}\n"
        "def load_local_documents(path):\n"
        "    store = VectorStore(get_vector_store_path())\n"
        "    store.add(chunks=[], embeddings=[])\n"
        "    store.save()\n"
        "    return {}\n"
    )
    dual_issues = validate_kb_qa_codegen_contract(
        dual, path="tools.py", request=kb_request
    )
    assert any("delegate" in item for item in dual_issues)

    # 4) add_chunks alone → heal renames to add.
    bad_vs = (
        "import json\n"
        "from pathlib import Path\n"
        "class VectorStore:\n"
        "    def __init__(self, path):\n"
        "        self.path = path\n"
        "        if Path(path).exists():\n"
        "            json.load(open(path))\n"
        "    def save(self):\n"
        "        Path(self.path).write_text('{}')\n"
        "    def add_chunks(self, chunks, embeddings):\n"
        "        self.chunks = chunks\n"
        "    def search(self, q, top_k=1):\n"
        "        return []\n"
    )
    vs_issues = validate_kb_qa_codegen_contract(
        bad_vs, path="vectorstore.py", request=kb_request
    )
    assert any("add_chunks alone" in item or "must define" in item for item in vs_issues)
    healed_vs = heal_kb_qa_generated_content(bad_vs, path="vectorstore.py")
    assert "def add(" in healed_vs
    assert not validate_kb_qa_codegen_contract(
        healed_vs, path="vectorstore.py", request=kb_request
    )

    # 5) ask -> dict annotation → hard reject (no silent heal to guess body).
    bad_agent = (
        "import tools\n"
        "class Agent:\n"
        "    def ask(self, question: str) -> dict:\n"
        "        tools.search_knowledge_base(question)\n"
        "        return {'answer': 'x', 'sources': []}\n"
    )
    agent_issues = validate_kb_qa_codegen_contract(
        bad_agent, path="agent.py", request=kb_request
    )
    assert any("return str" in item for item in agent_issues)

    # 6) Expanded aliases: rag_search / split_text → heal + gate.
    bad_rag = (
        "def rag_search(query, top_k=3):\n"
        "    store = VectorStore(get_vector_store_path())\n"
        "    return {'retrieved_chunks': [], 'source_documents': [], "
        "'relevance_scores': []}\n"
        "def load_local_documents(path):\n"
        "    store = VectorStore(get_vector_store_path())\n"
        "    store.add(chunks=[], embeddings=[])\n"
        "    store.save()\n"
        "    return {'index_status': 'success'}\n"
    )
    rag_issues = validate_kb_qa_codegen_contract(
        bad_rag, path="tools.py", request=kb_request
    )
    assert any("invented aliases" in item and "rag_search" in item for item in rag_issues)
    healed_rag = heal_kb_qa_generated_content(bad_rag, path="tools.py")
    assert "def search_knowledge_base" in healed_rag
    assert "def rag_search" not in healed_rag
    assert not validate_kb_qa_codegen_contract(
        healed_rag, path="tools.py", request=kb_request
    )

    bad_split = (
        "def split_text(text: str, chunk_size: int = 500, overlap: int = 50):\n"
        "    return [{'text': text[:chunk_size], 'source': ''}]\n"
    )
    split_issues = validate_kb_qa_codegen_contract(
        bad_split, path="chunker.py", request=kb_request
    )
    assert any("chunk_text" in item and "aliases" in item for item in split_issues)
    healed_split = heal_kb_qa_generated_content(bad_split, path="chunker.py")
    assert "def chunk_text" in healed_split
    assert "def split_text" not in healed_split
    assert not validate_kb_qa_codegen_contract(
        healed_split, path="chunker.py", request=kb_request
    )


def test_heal_vector_store_path_writable_rewrites_cwd_relative_default():
    """0220ff: saving vector_store.json into read-only /workspace fails Errno 30."""
    from backend.app.agents.generator.generated_file_validator import (
        apply_writable_vector_store_heals,
        heal_vector_store_path_writable,
        validate_kb_qa_codegen_contract,
    )

    source = "DEFAULT_VECTOR_STORE_PATH = 'vector_store.json'\n"
    healed = heal_vector_store_path_writable(source)
    assert "/tmp/agentforge_vector_store.json" in healed
    assert "DEFAULT_VECTOR_STORE_PATH = 'vector_store.json'" not in healed

    ctor = 'store = VectorStore("vector_store.json")\n'
    assert "/tmp/agentforge_vector_store.json" in heal_vector_store_path_writable(ctor)

    files, changed = apply_writable_vector_store_heals(
        {"config.py": source, "readme.md": "vector_store.json docs"}
    )
    assert changed == ["config.py"]
    assert "/tmp/" in files["config.py"]

    kb_request = "本地知识库问答 Agent，加载文档并回答，命令行入口。"
    issues = validate_kb_qa_codegen_contract(
        source, path="config.py", request=kb_request
    )
    assert any("/tmp" in item or "read-only" in item.casefold() for item in issues)


def test_heal_chunk_loop_stops_at_end_uses_inferred_bound_not_bare_length():
    """4ca939: injecting ``length`` when the loop uses ``len(text)`` caused UNDEFINED_NAME."""
    from backend.app.agents.generator.generated_file_validator import (
        heal_chunk_loop_stops_at_end,
    )

    source = '''
def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    step = max(1, chunk_size - overlap)
    start = 0
    chunks: list[str] = []
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += step
    return chunks
'''
    healed = heal_chunk_loop_stops_at_end(source)
    assert ">= length" not in healed
    assert "if start + chunk_size >= len(text):" in healed
    namespace: dict = {}
    exec(healed, namespace)
    assert namespace["chunk_text"]("abcdefghij", 5, 4) == [
        "abcde",
        "bcdef",
        "cdefg",
        "defgh",
        "efghi",
        "fghij",
    ]


def test_heal_chunk_overlap_clamp_rewrites_raise_and_callsite():
    """bd06f216: fixed CHUNK_OVERLAP=50 must not hard-fail small chunk_size."""
    source = '''
CHUNK_OVERLAP = 50

def chunk_text(text: str, chunk_size: int = 500, overlap: int = CHUNK_OVERLAP) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")
    step = chunk_size - overlap
    return [text[i:i + chunk_size] for i in range(0, len(text), step)]

def load_and_chunk(file_path: str, chunk_size: int) -> list[dict]:
    text = "x" * 100
    pieces = chunk_text(text, chunk_size=chunk_size, overlap=CHUNK_OVERLAP)
    return [{"text": piece} for piece in pieces]
'''
    healed = heal_chunk_overlap_clamp(source)
    assert 'raise ValueError("overlap must be smaller than chunk_size.")' not in healed
    assert "overlap = max(0, chunk_size - 1)" in healed
    assert "_overlap = min(CHUNK_OVERLAP, max(0, chunk_size - 1))" in healed
    assert "overlap=_overlap" in healed
    namespace: dict = {}
    exec(healed, namespace)
    chunks = namespace["load_and_chunk"]("ignored.txt", 20)
    assert chunks
    assert all(len(item["text"]) <= 20 for item in chunks)


def test_heal_kb_qa_generated_content_covers_3e4b65_patterns():
    from backend.app.agents.generator.generated_file_validator import (
        heal_kb_qa_generated_content,
        validate_kb_qa_codegen_contract,
    )

    kb_request = (
        "研发一个可独立运行的本地知识库问答 Agent：支持加载本地文档、检索相关片段并回答。"
    )

    # Mechanical heal still applies to source modules.
    tools = (
        "VOCAB = ('a', 'b')\n"
        "_UNKNOWN_INDEX = len(VOCAB)\n"
        "def fake_embedding(text):\n"
        "    vector = [float(text.count(term)) for term in VOCAB]\n"
        "    if not any(vector):\n"
        "        vector = [0.0] * len(VOCAB)\n"
        "        vector[_UNKNOWN_INDEX] = 1.0\n"
        "    return vector\n"
    )
    healed_tools = heal_kb_qa_generated_content(tools, path="tools.py")
    assert "len(VOCAB) + 1" in healed_tools

    # Known bad dimension tests are healed before the contract gate (a818e286).
    dim_test = (
        "def test_cosine_similarity_rejects_dimension_mismatch(store: VectorStore) -> None:\n"
        "    with pytest.raises(ValueError):\n"
        "        store.search([1.0, 0.0, 0.0], top_k=1)\n"
    )
    healed_dim = heal_kb_qa_generated_content(
        dim_test, path="tests/test_vectorstore.py"
    )
    assert "store.add" in healed_dim or "add_chunks" in healed_dim
    assert not validate_kb_qa_codegen_contract(
        healed_dim,
        path="tests/test_vectorstore.py",
        request=kb_request,
    )
    issues = validate_kb_qa_codegen_contract(
        dim_test,
        path="tests/test_vectorstore.py",
        request=kb_request,
    )
    assert issues
    assert any("seed" in item.casefold() or "store.add" in item.casefold() for item in issues)


def test_validate_kb_qa_codegen_contract_flags_history_and_chunk_tests():
    from backend.app.agents.generator.generated_file_validator import (
        validate_kb_qa_codegen_contract,
    )

    kb_request = (
        "本地知识库问答 Agent，加载文档并回答，命令行入口。"
    )
    bad_history = (
        'def test_history(max_history_turns=1):\n'
        '    assert messages[1]["content"] == "q3"\n'
        '    assert messages[3]["content"] == "q3"\n'
    )
    issues = validate_kb_qa_codegen_contract(
        bad_history,
        path="tests/test_agent.py",
        request=kb_request,
    )
    assert any("q2" in item for item in issues)

    bad_chunks = (
        "chunk_size = 10\n"
        "assert len(chunks) == 3  # starts 0, 7, 14\n"
    )
    chunk_issues = validate_kb_qa_codegen_contract(
        bad_chunks,
        path="tests/test_document_loader.py",
        request=kb_request,
    )
    assert any("len(chunks)" in item for item in chunk_issues)

    assert (
        validate_kb_qa_codegen_contract(
            bad_chunks,
            path="tests/test_document_loader.py",
            request="build a weather chatbot",
        )
        == []
    )


def test_heal_appends_kb_qa_contract_test_stubs_when_missing():
    """Contract stubs land when LLM omits high-churn assertions (dim seed / ask str)."""
    from backend.app.agents.generator.generated_file_validator import (
        heal_kb_qa_generated_content,
    )
    from backend.app.schemas.kb_qa_test_templates import (
        ensure_kb_qa_contract_test_stubs,
        kb_qa_test_template_for_path,
    )

    vs = "import pytest\n\ndef test_empty_store_returns_empty_list():\n    assert True\n"
    healed_vs = heal_kb_qa_generated_content(vs, path="tests/test_vectorstore.py")
    assert "test_contract_dimension_mismatch_requires_seeded_store" in healed_vs
    # Idempotent: second pass does not duplicate.
    again = ensure_kb_qa_contract_test_stubs(healed_vs, path="tests/test_vectorstore.py")
    assert again.count("test_contract_dimension_mismatch_requires_seeded_store") == 1

    agent = "import pytest\n\ndef test_refusal_phrase():\n    assert True\n"
    healed_agent = heal_kb_qa_generated_content(agent, path="tests/test_agent.py")
    assert "test_contract_ask_returns_str_with_citation_or_refusal" in healed_agent
    compile(healed_vs, "<vs_stub>", "exec")
    compile(healed_agent, "<agent_stub>", "exec")

    kb_request = (
        "研发一个可独立运行的本地知识库问答 Agent：支持加载本地文档并回答；命令行入口。"
    )
    for path in (
        "tests/test_vectorstore.py",
        "tests/test_agent.py",
        "tests/test_document_loader.py",
        "tests/test_tools.py",
    ):
        body = kb_qa_test_template_for_path(path, request=kb_request)
        assert body is not None, path
        compile(body, path, "exec")
        assert kb_qa_test_template_for_path(path, request="weather bot") is None


def test_heal_and_validate_host_scheme_and_relevance_threshold():
    """Batch heals: bare OLLAMA_HOST and high RELEVANCE_THRESHOLD."""
    from backend.app.agents.generator.generated_file_validator import (
        heal_kb_qa_generated_content,
        heal_ollama_host_scheme,
        heal_relevance_threshold_default,
        validate_kb_qa_codegen_contract,
    )

    kb_request = (
        "研发一个可独立运行的本地知识库问答 Agent：支持加载本地文档并回答；命令行入口。"
    )
    config_bad = (
        "OLLAMA_HOST = '127.0.0.1:11434'\n"
        "RELEVANCE_THRESHOLD = 0.8\n"
    )
    issues = validate_kb_qa_codegen_contract(
        config_bad, path="config.py", request=kb_request
    )
    assert any("http://" in item or "scheme" in item.casefold() for item in issues)
    assert any("RELEVANCE_THRESHOLD" in item for item in issues)

    healed = heal_kb_qa_generated_content(config_bad, path="config.py")
    assert "http://127.0.0.1:11434" in healed
    assert "RELEVANCE_THRESHOLD = 0.25" in healed
    assert (
        validate_kb_qa_codegen_contract(healed, path="config.py", request=kb_request)
        == []
    )
    assert "http://127.0.0.1:11434" in heal_ollama_host_scheme(config_bad)
    assert "0.25" in heal_relevance_threshold_default(config_bad)


def test_validate_kb_qa_codegen_flags_missing_cross_process_persist():
    """de2cb4: codegen must reject load-without-save / search-without-shared-path."""
    from backend.app.agents.generator.generated_file_validator import (
        validate_kb_qa_codegen_contract,
    )

    kb_request = (
        "研发一个可独立运行的本地知识库问答 Agent：支持加载本地文档并回答；命令行入口。"
    )
    tools_bad = (
        "def load_local_document(path):\n"
        "    store.add(chunks, embeddings)\n"
        "    return {'status': 'success'}\n"
        "\n"
        "def search_knowledge_base(query):\n"
        "    store = VectorStore('/tmp/other.json')\n"
        "    return store.search([0.0], 3)\n"
    )
    issues = validate_kb_qa_codegen_contract(
        tools_bad, path="tools.py", request=kb_request
    )
    assert any("save" in item.casefold() for item in issues)
    assert any("get_vector_store_path" in item or "VECTOR_STORE_PATH" in item for item in issues)

    store_bad = (
        "class VectorStore:\n"
        "    def __init__(self, path):\n"
        "        self.path = path\n"
        "        self.chunks = []\n"
    )
    store_issues = validate_kb_qa_codegen_contract(
        store_bad, path="vectorstore.py", request=kb_request
    )
    assert any("reload" in item.casefold() or "persist" in item.casefold() for item in store_issues)

    tools_ok = (
        "def load_local_document(path):\n"
        "    store = VectorStore(config.get_vector_store_path())\n"
        "    store.add(chunks, embeddings)\n"
        "    store.save()\n"
        "    return {'status': 'success'}\n"
        "\n"
        "def search_knowledge_base(query):\n"
        "    store = VectorStore(config.get_vector_store_path())\n"
        "    return {'matched_chunks': []}\n"
    )
    assert (
        validate_kb_qa_codegen_contract(tools_ok, path="tools.py", request=kb_request)
        == []
    )
