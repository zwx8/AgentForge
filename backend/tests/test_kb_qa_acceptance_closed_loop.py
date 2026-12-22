"""KB-QA 独立验收闭环：mock chat ↔ 冻结 oracle ↔ 设计契约一次锁死。

覆盖 c8d1 回归：load 成功后 ask/interactive 必须能过 citation / 拒答断言，
不能只回显用户问题。
"""
from __future__ import annotations

import json

from backend.app.sandbox.assertion_evaluator import AssertionEvaluator
from backend.app.sandbox.executor import SandboxExecutionResult
from backend.app.sandbox.model_gateway import build_mock_chat_content
from backend.app.schemas.acceptance_plan import AcceptanceAssertion
from backend.app.schemas.acceptance_report import AcceptanceStatus
from backend.app.schemas.project_design_contract import (
    _CITATION_POSTPROCESS_REQUIREMENT,
    _REFUSAL_WHEN_EMPTY_REQUIREMENT,
    _THRESHOLD_FILTER_BEFORE_LLM_REQUIREMENT,
    apply_kb_qa_project_design_contracts,
)


def _execution(stdout: str, code: int = 0) -> SandboxExecutionResult:
    return SandboxExecutionResult(
        command=("python", "main.py"),
        container_name="test-container",
        exit_code=code,
        stdout=stdout,
        stderr="",
        elapsed_seconds=0.1,
    )


def _contains(expected: str) -> AcceptanceAssertion:
    return AcceptanceAssertion(
        kind="stdout_contains",
        basis="Independent verification.",
        expected=expected,
        pointer=None,
        tolerance=None,
    )


def test_closed_loop_matching_ask_mock_satisfies_citation_oracle():
    """Matching ask: mock sees retrieved source → stdout passes [来源:] oracle."""
    answer = build_mock_chat_content(
        [
            {
                "role": "system",
                "content": (
                    "知识库问答。必须使用 [来源: path] 标注来源。\n"
                    "[1] Source: docs/sample.txt\n"
                    "Python was created by Guido van Rossum in 1991."
                ),
            },
            {"role": "user", "content": "Who created Python?"},
        ]
    )
    stdout = f"{answer}\n"
    result = AssertionEvaluator().evaluate(
        _contains("[来源: sample.txt]"),
        _execution(stdout),
    )
    assert result.status == AcceptanceStatus.PASSED, (stdout, result)


def test_closed_loop_unrelated_ask_mock_satisfies_refusal_oracle():
    """Unrelated ask with empty retrieval context → 无法回答 oracle passes."""
    answer = build_mock_chat_content(
        [
            {
                "role": "system",
                "content": "本地知识库。若无相关上下文请明确无法回答。\n检索为空。",
            },
            {"role": "user", "content": "What is the capital of France?"},
        ]
    )
    stdout = f"{answer}\n"
    result = AssertionEvaluator().evaluate(
        _contains("无法回答"),
        _execution(stdout),
    )
    assert result.status == AcceptanceStatus.PASSED, (stdout, result)
    assert "无法回答" in answer


def test_closed_loop_unrelated_ask_with_spurious_source_still_refuses():
    """Even if agent stuffs a leaf into context, non-overlapping asks refuse."""
    answer = build_mock_chat_content(
        [
            {
                "role": "system",
                "content": (
                    "知识库问答。\n"
                    "[1] Source: docs/sample.txt\n"
                    "Python was created by Guido van Rossum."
                ),
            },
            {"role": "user", "content": "What is the capital of France?"},
        ]
    )
    stdout = f"{answer}\n"
    result = AssertionEvaluator().evaluate(
        _contains("无法回答"),
        _execution(stdout),
    )
    assert result.status == AcceptanceStatus.PASSED, (stdout, result)
    assert "[来源:" not in answer


def test_closed_loop_interactive_stdout_with_prompt_still_has_citation():
    """Interactive banners + mock answer must still satisfy citation contains."""
    answer = build_mock_chat_content(
        [
            {
                "role": "system",
                "content": (
                    "知识库问答，引用 [来源: leaf]。\n"
                    "Source: /fixtures/docs/sample.txt\n"
                    "Guido van Rossum created Python."
                ),
            },
            {"role": "user", "content": "Who created Python?"},
        ]
    )
    stdout = (
        "Interactive mode. Type 'exit' to quit.\n"
        f"> Who created Python?\n{answer}\n> \n"
    )
    result = AssertionEvaluator().evaluate(
        _contains("[来源: sample.txt]"),
        _execution(stdout),
    )
    assert result.status == AcceptanceStatus.PASSED, (stdout, result)


def test_closed_loop_interactive_fixture_word_oracle_rewritten_to_citation():
    """ccb0eee: interactive oracle 'population' must become [来源: sample.txt]."""
    from backend.app.agents.generator.acceptance_planning_service import (
        heal_acceptance_plan,
    )
    from backend.app.schemas.acceptance_plan import AcceptancePlan
    from backend.app.schemas.acceptance_design_contract import (
        acceptance_design_contract_issues,
        is_local_kb_qa_request,
    )

    request = (
        "Build a local knowledge-base Q&A CLI with load/ask/interactive, "
        "citations and refusal."
    )
    assert is_local_kb_qa_request(request)
    # AcceptancePlan uses tuples — validate via JSON like production dumps.
    plan = AcceptancePlan.model_validate_json(
        json.dumps(
            {
                "project_name": "local_knowledge_qa_agent",
                "entrypoint": "main.py",
                "request_digest": "a" * 64,
                "project_plan_digest": "b" * 64,
                "criteria": [
                    "interactive answers with citation and exits",
                ],
                "draft": {
                    "launch": "script",
                    "fixtures": [
                        {
                            "path": "sample.txt",
                            "content": (
                                "The capital of France is Paris. "
                                "The population of Paris is about 2.1 million."
                            ),
                        }
                    ],
                    "cases": [
                        {
                            "case_id": "startup_help",
                            "title": "Help prints usage",
                            "kind": "startup",
                            "criterion_indices": [],
                            "requires_model": False,
                            "steps": [
                                {
                                    "argv": ["--help"],
                                    "assertions": [
                                        {
                                            "kind": "exit_code",
                                            "expected": "0",
                                            "basis": "help",
                                        },
                                        {
                                            "kind": "stdout_contains",
                                            "expected": "usage",
                                            "basis": "usage",
                                        },
                                    ],
                                }
                            ],
                        },
                        {
                            "case_id": "interactive_exit",
                            "title": "Interactive mode accepts question and exits",
                            "kind": "behavior",
                            "criterion_indices": [1],
                            "requires_model": True,
                            "steps": [
                                {
                                    "argv": ["load", "{fixtures}/sample.txt"],
                                    "assertions": [
                                        {
                                            "kind": "exit_code",
                                            "expected": "0",
                                            "basis": "ok",
                                        },
                                        {
                                            "kind": "stdout_contains",
                                            "expected": "index_status: success",
                                            "basis": "load",
                                        },
                                    ],
                                },
                                {
                                    "argv": ["interactive"],
                                    "stdin": "What is the capital of France?\nexit\n",
                                    "assertions": [
                                        {
                                            "kind": "exit_code",
                                            "expected": "0",
                                            "basis": "exit",
                                        },
                                        {
                                            "kind": "stdout_contains",
                                            "expected": "population",
                                            "basis": "weak fixture word",
                                        },
                                    ],
                                },
                            ],
                        }
                    ],
                },
            },
            ensure_ascii=False,
        )
    )
    dirty = acceptance_design_contract_issues(plan, request=request)
    assert any("fixture content word" in item for item in dirty)

    healed = heal_acceptance_plan(plan, request=request)
    interactive = next(
        case for case in healed.draft.cases if case.case_id == "interactive_exit"
    )
    expected = [
        item.expected
        for item in interactive.steps[1].assertions
        if item.kind == "stdout_contains"
    ]
    assert "population" not in expected
    assert any(
        isinstance(value, str) and "来源" in value and "sample.txt" in value
        for value in expected
    )

    # Mock answer with citation must pass the healed oracle.
    answer = build_mock_chat_content(
        [
            {
                "role": "system",
                "content": (
                    "知识库问答。\n"
                    "[1] Source: sample.txt\n"
                    "The capital of France is Paris. The population of Paris is 2.1M."
                ),
            },
            {"role": "user", "content": "What is the capital of France?"},
        ]
    )
    stdout = (
        "Interactive mode. Type 'exit' to quit.\n"
        f"> What is the capital of France? {answer}\n"
        "--------------------\n> \n"
    )
    citation = next(
        value for value in expected if isinstance(value, str) and "来源" in value
    )
    result = AssertionEvaluator().evaluate(_contains(citation), _execution(stdout))
    assert result.status == AcceptanceStatus.PASSED, (stdout, citation, result)


def test_call_chunk_text_supplies_required_source_argument():
    """cb3faf9a: overlap-clamp helper must not TypeError on chunk_text(text, source)."""
    import inspect

    # Mirror the contract-test helper embedded in kb_qa_test_templates.
    def _call_chunk_text(fn, text, *, chunk_size, overlap):
        params = inspect.signature(fn).parameters
        kwargs = {}
        if "chunk_size" in params:
            kwargs["chunk_size"] = chunk_size
        if "overlap" in params:
            kwargs["overlap"] = overlap
        elif "chunk_overlap" in params:
            kwargs["chunk_overlap"] = overlap
        for name, param in params.items():
            if name in {"text", "content", "body", "self", "cls"} or name in kwargs:
                continue
            if param.default is not inspect.Parameter.empty:
                continue
            if name in {
                "source",
                "source_path",
                "source_file",
                "doc_id",
                "document_id",
                "path",
                "filename",
                "name",
            }:
                kwargs[name] = "fixture.txt"
        return fn(text, **kwargs)

    def chunk_text(text, source, chunk_size=500, overlap=50):
        assert source == "fixture.txt"
        effective = min(overlap, max(0, chunk_size - 1))
        step = chunk_size - effective
        return [
            {"text": text[i : i + chunk_size], "source": source, "chunk_index": n}
            for n, i in enumerate(range(0, len(text), step))
        ]

    chunks = _call_chunk_text(
        chunk_text, "abcdefghijklmnopqrstuvwxyz0123456789", chunk_size=10, overlap=50
    )
    assert len(chunks) >= 1
    assert all(len(item["text"]) <= 10 for item in chunks)


def test_heal_chunk_text_source_default_makes_source_optional():
    from backend.app.agents.generator.generated_file_validator import (
        heal_chunk_text_source_default,
    )

    src = (
        "def chunk_text(text: str, source: str, chunk_size: int = 500, "
        "overlap: int = 50) -> list:\n"
        "    return []\n"
    )
    healed = heal_chunk_text_source_default(src)
    assert 'source: str = ""' in healed
    # Template string must also contain the fixed helper (not importable as symbol).
    from backend.app.schemas import kb_qa_test_templates as templates

    assert "fixture.txt" in templates._TEMPLATE_DOCUMENT_LOADER


def test_apply_heals_fixes_cb3faf9a_chunk_text_source_mismatch():
    """Both implementation default and stale test helper must be healed."""
    from backend.app.agents.generator.generated_file_validator import (
        apply_kb_qa_heals_to_project_files,
        heal_call_chunk_text_supplies_source,
    )

    stale_helper = '''def _call_chunk_text(fn, text, *, chunk_size, overlap):
    params = inspect.signature(fn).parameters
    kwargs = {}
    if "chunk_size" in params:
        kwargs["chunk_size"] = chunk_size
    if "overlap" in params:
        kwargs["overlap"] = overlap
    elif "chunk_overlap" in params:
        kwargs["chunk_overlap"] = overlap
    # First positional is the text for chunk_text helpers.
    return fn(text, **kwargs)
'''
    files = {
        "chunker.py": (
            "def chunk_text(\n"
            "    text: str,\n"
            "    source: str,\n"
            "    chunk_size: int = 500,\n"
            "    overlap: int = 50,\n"
            ") -> list:\n"
            "    return [{\"text\": text[:chunk_size], \"source\": source}]\n"
        ),
        "tests/test_chunker.py": (
            "import inspect\n\n" + stale_helper + "\ndef test_dummy():\n    assert True\n"
        ),
    }
    healed_helper = heal_call_chunk_text_supplies_source(files["tests/test_chunker.py"])
    assert 'kwargs[name] = "fixture.txt"' in healed_helper
    healed, paths = apply_kb_qa_heals_to_project_files(files)
    assert "chunker.py" in paths
    assert "tests/test_chunker.py" in paths
    assert 'source: str = ""' in healed["chunker.py"]
    assert 'kwargs[name] = "fixture.txt"' in healed["tests/test_chunker.py"]


def test_heal_drops_fixture_word_oracle_on_load_step_04068():
    """04068f18: load must not keep fixture body word 'simplicity' as contains."""
    from backend.app.agents.generator.acceptance_planning_service import (
        heal_acceptance_plan,
    )
    from backend.app.schemas.acceptance_plan import AcceptancePlan
    from backend.app.schemas.acceptance_design_contract import (
        acceptance_design_contract_issues,
        is_local_kb_qa_request,
    )
    from backend.app.sandbox.assertion_evaluator import AssertionEvaluator
    from backend.app.schemas.acceptance_plan import AcceptanceAssertion
    from backend.app.sandbox.executor import SandboxExecutionResult
    from backend.app.schemas.acceptance_report import AcceptanceStatus

    request = (
        "Build a local knowledge-base Q&A CLI with load/ask/interactive, "
        "citations and refusal."
    )
    assert is_local_kb_qa_request(request)
    plan = AcceptancePlan.model_validate_json(
        json.dumps(
            {
                "project_name": "local_knowledge_qa_agent",
                "entrypoint": "main.py",
                "request_digest": "a" * 64,
                "project_plan_digest": "b" * 64,
                "criteria": [
                    "unrelated ask refuses with 无法回答",
                ],
                "draft": {
                    "launch": "script",
                    "fixtures": [
                        {
                            "path": "sample.txt",
                            "content": (
                                "Python emphasizes code readability and simplicity."
                            ),
                        }
                    ],
                    "cases": [
                        {
                            "case_id": "startup_help",
                            "title": "Help prints usage",
                            "kind": "startup",
                            "criterion_indices": [],
                            "requires_model": False,
                            "steps": [
                                {
                                    "argv": ["--help"],
                                    "assertions": [
                                        {
                                            "kind": "exit_code",
                                            "expected": "0",
                                            "basis": "help",
                                        },
                                        {
                                            "kind": "stdout_contains",
                                            "expected": "usage",
                                            "basis": "usage",
                                        },
                                    ],
                                }
                            ],
                        },
                        {
                            "case_id": "ask_refusal_unrelated",
                            "title": "Ask unrelated question returns explicit refusal",
                            "kind": "behavior",
                            "criterion_indices": [1],
                            "requires_model": True,
                            "steps": [
                                {
                                    "argv": ["load", "{fixtures}/sample.txt"],
                                    "assertions": [
                                        {
                                            "kind": "exit_code",
                                            "expected": "0",
                                            "basis": "ok",
                                        },
                                        {
                                            "kind": "stdout_contains",
                                            "expected": "simplicity",
                                            "basis": (
                                                "load reports success status "
                                                "(normalized weak oracle)"
                                            ),
                                        },
                                        {
                                            "kind": "stdout_contains",
                                            "expected": "index_status: success",
                                            "basis": "load",
                                        },
                                    ],
                                },
                                {
                                    "argv": [
                                        "ask",
                                        "What is the capital of France?",
                                    ],
                                    "assertions": [
                                        {
                                            "kind": "exit_code",
                                            "expected": "0",
                                            "basis": "ok",
                                        },
                                        {
                                            "kind": "stdout_contains",
                                            "expected": "无法回答",
                                            "basis": "refusal",
                                        },
                                    ],
                                },
                            ],
                        },
                    ],
                },
            },
            ensure_ascii=False,
        )
    )
    dirty = acceptance_design_contract_issues(plan, request=request)
    assert any(
        "simplicity" in item and "fixture content word" in item for item in dirty
    ), dirty

    healed = heal_acceptance_plan(plan, request=request)
    refusal = next(
        case for case in healed.draft.cases if case.case_id == "ask_refusal_unrelated"
    )
    load_expected = [
        item.expected
        for item in refusal.steps[0].assertions
        if item.kind == "stdout_contains"
    ]
    assert "simplicity" not in load_expected
    assert any(
        isinstance(value, str) and "success" in value.casefold()
        for value in load_expected
    )
    ask_expected = [
        item.expected
        for item in refusal.steps[1].assertions
        if item.kind == "stdout_contains"
    ]
    assert any(
        isinstance(value, str) and "无法回答" in value for value in ask_expected
    )

    # Real CLI load stdout (no fixture prose) must pass healed load oracle.
    load_stdout = (
        "Status: success\nChunk Count: 1\n"
        "Index Path: /scratch/agentforge_vector_store.json\n"
    )
    oracle = next(
        value
        for value in load_expected
        if isinstance(value, str) and "success" in value.casefold()
    )
    result = AssertionEvaluator().evaluate(
        AcceptanceAssertion(
            kind="stdout_contains",
            basis="load",
            expected=oracle,
            pointer=None,
            tolerance=None,
        ),
        SandboxExecutionResult(
            command=("python", "main.py", "load"),
            container_name="test",
            exit_code=0,
            stdout=load_stdout,
            stderr="",
            elapsed_seconds=0.1,
        ),
    )
    assert result.status == AcceptanceStatus.PASSED, (load_stdout, oracle, result)


def test_agent_design_contract_pins_closed_loop_requirements():
    """Planning must pin threshold-filter + citation post-process + refusal path."""
    plan = {
        "project_name": "local_knowledge_qa_agent",
        "entrypoint": "main.py",
        "files": [
            {
                "path": "agent.py",
                "kind": "source",
                "purpose": "RAG ask",
                "interfaces": [],
                "depends_on": [],
                "implementation_requirements": [
                    "Implement Agent.ask(question) -> str",
                ],
                "exports": ["Agent"],
            }
        ],
        "dependencies": [],
        "acceptance_criteria": [
            "ask includes [来源: …] citation",
            "unrelated ask refuses with 无法回答",
        ],
    }
    apply_kb_qa_project_design_contracts(
        plan,
        request=(
            "Build a local knowledge-base Q&A CLI with load/ask/interactive, "
            "citations and refusal."
        ),
    )
    reqs = "\n".join(plan["files"][0]["implementation_requirements"])
    assert _CITATION_POSTPROCESS_REQUIREMENT in reqs
    assert _THRESHOLD_FILTER_BEFORE_LLM_REQUIREMENT in reqs
    assert _REFUSAL_WHEN_EMPTY_REQUIREMENT in reqs
    assert "RELEVANCE_THRESHOLD" in reqs
    assert "无法回答" in reqs
