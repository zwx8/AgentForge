"""KB-QA 闭环收口：清单完整性 + 离线工程测试快乐路径（不跑完整线上 build）。

覆盖约定的 4 点：
1. 契约清单面齐备且 heal 符号可解析
2. 模板 + 强制 heal 是单点真相
3. 离线 E2E：mismatched chunk_text(source) → heal → pytest 过关
4. 失败分类：契约错配 vs 业务逻辑
"""
from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from backend.app.agents.generator import generated_file_validator as gfv
from backend.app.agents.generator.generated_file_validator import (
    apply_kb_qa_heals_to_project_files,
)
from backend.app.schemas.kb_qa_closed_loop import (
    KB_QA_ALLOWED_CLI_SUBCOMMANDS,
    KB_QA_CITATION_MARKERS,
    KB_QA_CLOSED_LOOP_CHECKLIST,
    KB_QA_DEFAULT_VECTOR_STORE_PATH,
    KB_QA_REFUSAL_PHRASES,
    ClosedLoopSurface,
    EngineeringFailureClass,
    checklist_heal_names,
    classify_engineering_failure,
    is_platform_fixable,
)
from backend.app.schemas.kb_qa_test_templates import (
    kb_qa_test_template_for_path,
)
from backend.app.schemas.project_design_contract import (
    KB_QA_CANONICAL_CHUNK_TEXT_SIGNATURE,
)


_KB_REQUEST = (
    "Build a local knowledge-base Q&A CLI with load/ask/interactive, "
    "citations and refusal."
)


def test_checklist_covers_required_surfaces():
    ids = {row["id"] for row in KB_QA_CLOSED_LOOP_CHECKLIST}
    required = {
        ClosedLoopSurface.CLI_SUBCOMMANDS.value,
        ClosedLoopSurface.CHUNK_TEXT_SIGNATURE.value,
        ClosedLoopSurface.VECTORSTORE_ADD.value,
        ClosedLoopSurface.SEARCH_API.value,
        ClosedLoopSurface.CITATION_OR_REFUSAL.value,
        ClosedLoopSurface.VECTOR_STORE_PATH.value,
        ClosedLoopSurface.REQUIRES_MODEL_GATEWAY.value,
        ClosedLoopSurface.LOAD_SUCCESS_ORACLE.value,
        ClosedLoopSurface.WEAK_FIXTURE_ORACLE.value,
        ClosedLoopSurface.CROSS_PROCESS_PERSIST.value,
    }
    assert required <= ids
    assert KB_QA_ALLOWED_CLI_SUBCOMMANDS == ("load", "ask", "interactive")
    assert "[来源:" in KB_QA_CITATION_MARKERS
    assert "无法回答" in KB_QA_REFUSAL_PHRASES
    assert KB_QA_DEFAULT_VECTOR_STORE_PATH.startswith("/tmp/")
    assert "source: str = \"\"" in KB_QA_CANONICAL_CHUNK_TEXT_SIGNATURE


def test_checklist_heals_are_importable_callables():
    for name in checklist_heal_names():
        fn = getattr(gfv, name, None)
        assert callable(fn), f"missing heal callable: {name}"


def test_checklist_template_paths_resolve_for_kb_request():
    for row in KB_QA_CLOSED_LOOP_CHECKLIST:
        for path in row.get("templates") or ():
            body = kb_qa_test_template_for_path(path, request=_KB_REQUEST)
            assert body is not None and "def test_" in body, path


def test_classify_chunk_text_source_typeerror_as_contract_mismatch():
    stdout = textwrap.dedent(
        """
        ============================= FAILURES =============================
        ________________ test_overlap_ge_chunk_size_is_clamped_not_raised ________________
        E   TypeError: chunk_text() missing 1 required positional argument: 'source'
        FAILED tests/test_chunker.py::test_overlap_ge_chunk_size_is_clamped_not_raised
        """
    )
    result = classify_engineering_failure(stdout)
    assert result["class"] == EngineeringFailureClass.CONTRACT_MISMATCH.value
    assert result["surface"] == ClosedLoopSurface.CHUNK_TEXT_SIGNATURE.value
    assert is_platform_fixable(result)


def test_classify_plain_assertion_as_business_logic():
    stdout = textwrap.dedent(
        """
        ============================= FAILURES =============================
        E   AssertionError: expected 3 chunks, got 2
        FAILED tests/test_chunker.py::test_sliding_window_counts
        """
    )
    result = classify_engineering_failure(stdout)
    assert result["class"] == EngineeringFailureClass.BUSINESS_LOGIC.value
    assert not is_platform_fixable(result)


def test_plan_pins_single_search_key_set_and_chunk_dict_return_c5538():
    """c5538f44: no matched_chunks vs retrieved_chunks / list[str] vs list[dict] fight."""
    from backend.app.agents.generator.approval_scope import align_agent_spec_with_request
    from backend.app.schemas.project_design_contract import (
        KB_QA_SEARCH_RESULT_KEYS,
        apply_kb_qa_project_design_contracts,
    )

    plan = {
        "project_name": "local_knowledge_qa_agent",
        "entrypoint": "main.py",
        "files": [
            {
                "path": "document_loader.py",
                "kind": "source",
                "purpose": "chunk",
                "interfaces": [
                    {
                        "name": "chunk_text",
                        "signature": (
                            'def chunk_text(text: str, source: str = "", '
                            "chunk_size: int = 500, overlap: int = 50) -> list[dict]"
                        ),
                        "description": "chunk",
                    }
                ],
                "depends_on": [],
                "implementation_requirements": [
                    "Return list of chunk strings.",
                    "chunk_text splits text",
                ],
                "exports": [],
            },
            {
                "path": "tools.py",
                "kind": "source",
                "purpose": "tools",
                "interfaces": [
                    {
                        "name": "search_knowledge_base",
                        "signature": "def search_knowledge_base(query: str, top_k: int = 3) -> dict",
                        "description": "return retrieved_chunks / sources / scores",
                    }
                ],
                "depends_on": [],
                "implementation_requirements": [
                    "Return dict with exactly matched_chunks, source_documents, relevance_scores.",
                    "dict with keys such as retrieved_chunks / source_documents / relevance_scores.",
                ],
                "exports": [],
            },
            {
                "path": "agent.py",
                "kind": "source",
                "purpose": "agent",
                "interfaces": [],
                "depends_on": ["tools.py"],
                "implementation_requirements": ["ask returns str"],
                "exports": [],
            },
        ],
        "dependencies": [],
        "acceptance_criteria": [],
    }
    apply_kb_qa_project_design_contracts(plan, request=_KB_REQUEST)
    loader = next(f for f in plan["files"] if f["path"] == "document_loader.py")
    loader_reqs = loader["implementation_requirements"]
    assert "Return list of chunk strings." not in loader_reqs
    loader_blob = "\n".join(loader_reqs).casefold()
    assert "list[dict]" in loader_blob and "source" in loader_blob

    tools = next(f for f in plan["files"] if f["path"] == "tools.py")
    tools_blob = "\n".join(tools["implementation_requirements"])
    assert tools_blob.count("Public retrieval API is exactly search_knowledge_base") == 1
    assert "keys such as" not in tools_blob.casefold()
    assert "exactly matched_chunks" not in tools_blob.casefold()
    assert "retrieved_chunks" in tools_blob and "matched_chunks" in tools_blob
    iface = tools["interfaces"][0]["description"]
    assert "retrieved_chunks" in iface and "matched_chunks" in iface
    assert "sources / scores" not in iface

    agent = next(f for f in plan["files"] if f["path"] == "agent.py")
    agent_blob = "\n".join(agent["implementation_requirements"])
    assert "canonical dict keys" in agent_blob.casefold()
    assert all(k in agent_blob for k in ("retrieved_chunks", "matched_chunks"))

    spec = {
        "name": "kb",
        "tools": [
            {
                "name": "search_knowledge_base",
                "description": "search",
                "output_requirements": [
                    "matched_chunks",
                    "source_documents",
                    "relevance_scores",
                ],
            }
        ],
    }
    aligned = align_agent_spec_with_request(_KB_REQUEST, spec)
    assert aligned["tools"][0]["output_requirements"] == list(KB_QA_SEARCH_RESULT_KEYS)


def test_flatten_src_package_layout_to_flat_modules_c9aa():
    """c9aa4335: src/<pkg>/tools.py must become root tools.py for contract tests."""
    from backend.app.schemas.project_design_contract import (
        apply_kb_qa_project_design_contracts,
    )
    from backend.app.schemas.kb_qa_test_templates import kb_qa_test_template_for_path
    from backend.app.agents.generator.generated_file_validator import (
        validate_kb_qa_codegen_contract,
    )

    plan = {
        "project_name": "local_knowledge_qa_agent",
        "entrypoint": "src/local_knowledge_qa_agent/main.py",
        "files": [
            {
                "path": "src/local_knowledge_qa_agent/__init__.py",
                "kind": "source",
                "purpose": "pkg",
                "interfaces": [],
                "depends_on": [],
                "implementation_requirements": [],
                "exports": [],
            },
            {
                "path": "src/local_knowledge_qa_agent/tools.py",
                "kind": "source",
                "purpose": "tools",
                "interfaces": [],
                "depends_on": ["src/local_knowledge_qa_agent/vectorstore.py"],
                "implementation_requirements": [],
                "exports": [],
            },
            {
                "path": "src/local_knowledge_qa_agent/vectorstore.py",
                "kind": "source",
                "purpose": "vs",
                "interfaces": [],
                "depends_on": [],
                "implementation_requirements": [],
                "exports": [],
            },
            {
                "path": "src/local_knowledge_qa_agent/agent.py",
                "kind": "source",
                "purpose": "agent",
                "interfaces": [],
                "depends_on": ["src/local_knowledge_qa_agent/tools.py"],
                "implementation_requirements": [],
                "exports": [],
            },
            {
                "path": "src/local_knowledge_qa_agent/main.py",
                "kind": "source",
                "purpose": "cli",
                "interfaces": [],
                "depends_on": ["src/local_knowledge_qa_agent/agent.py"],
                "implementation_requirements": [],
                "exports": [],
            },
            {
                "path": "tests/test_agent.py",
                "kind": "test",
                "purpose": "tests",
                "interfaces": [],
                "depends_on": [],
                "implementation_requirements": ["ask returns str"],
                "exports": [],
            },
        ],
        "dependencies": [{"name": "pytest", "version_constraint": ">=7.0"}],
        "acceptance_criteria": [],
    }
    apply_kb_qa_project_design_contracts(plan, request=_KB_REQUEST)
    paths = {f["path"] for f in plan["files"] if isinstance(f, dict)}
    assert "tools.py" in paths
    assert "agent.py" in paths
    assert "vectorstore.py" in paths
    assert "main.py" in paths
    assert plan["entrypoint"] == "main.py"
    assert not any(str(p).startswith("src/") for p in paths)
    tools = next(f for f in plan["files"] if f.get("path") == "tools.py")
    assert "vectorstore.py" in (tools.get("depends_on") or [])

    template = kb_qa_test_template_for_path("tests/test_agent.py", request=_KB_REQUEST)
    assert template is not None
    assert "import tools as" not in template
    assert "importlib.import_module(\"tools\")" in template or "importlib.import_module('tools')" in template
    # Template must not trip undeclared-external on bare import tools.
    assert not validate_kb_qa_codegen_contract(
        template, path="tests/test_agent.py", request=_KB_REQUEST
    )


def test_plan_pins_drop_invented_retrieval_and_chunk_interfaces():
    """Planning must not keep invented public APIs in interfaces."""
    from backend.app.schemas.project_design_contract import (
        apply_kb_qa_project_design_contracts,
    )

    plan = {
        "project_name": "local_knowledge_qa_agent",
        "entrypoint": "main.py",
        "files": [
            {
                "path": "tools.py",
                "kind": "source",
                "purpose": "tools",
                "interfaces": [
                    {
                        "name": "rag_search",
                        "signature": "def rag_search(query: str, top_k: int = 3) -> dict",
                        "description": "invented",
                    }
                ],
                "depends_on": [],
                "implementation_requirements": [],
                "exports": [],
            },
            {
                "path": "chunker.py",
                "kind": "source",
                "purpose": "chunk",
                "interfaces": [
                    {
                        "name": "split_text",
                        "signature": "def split_text(text: str) -> list",
                        "description": "invented",
                    }
                ],
                "depends_on": [],
                "implementation_requirements": [],
                "exports": [],
            },
        ],
        "dependencies": [],
        "acceptance_criteria": [],
    }
    apply_kb_qa_project_design_contracts(plan, request=_KB_REQUEST)
    tools = next(f for f in plan["files"] if f["path"] == "tools.py")
    chunker = next(f for f in plan["files"] if f["path"] == "chunker.py")
    tools_names = [i.get("name") for i in tools["interfaces"] if isinstance(i, dict)]
    chunk_names = [i.get("name") for i in chunker["interfaces"] if isinstance(i, dict)]
    assert "rag_search" not in tools_names
    assert "search_knowledge_base" in tools_names
    assert "split_text" not in chunk_names
    assert "chunk_text" in chunk_names


def _mismatched_chunker_project() -> dict[str, str]:
    """Synthetic project reproducing cb3faf9a: required source + stale helper."""
    chunker = textwrap.dedent(
        '''
        def chunk_text(text: str, source: str, chunk_size: int = 500, overlap: int = 50):
            """Required source — contract tests historically omitted it."""
            if not isinstance(text, str):
                return []
            effective = min(overlap, max(0, chunk_size - 1))
            step = max(1, chunk_size - effective)
            out = []
            for n, i in enumerate(range(0, len(text), step)):
                out.append(
                    {
                        "text": text[i : i + chunk_size],
                        "source": source,
                        "chunk_index": n,
                    }
                )
            return out
        '''
    ).lstrip()
    # Stale helper that does NOT fill required source (pre-cb3faf9a).
    stale_test = textwrap.dedent(
        '''
        """Contract tests for document loading / chunking (KB-QA)."""
        from __future__ import annotations

        import importlib
        import inspect

        import pytest


        def _chunk_text_fn():
            for mod_name, attr in (
                ("chunker", "chunk_text"),
                ("document_loader", "chunk_text"),
            ):
                try:
                    mod = importlib.import_module(mod_name)
                except ImportError:
                    continue
                fn = getattr(mod, attr, None)
                if callable(fn):
                    return fn
            pytest.skip("No chunk_text helper found")


        def _call_chunk_text(fn, text, *, chunk_size, overlap):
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


        def test_overlap_ge_chunk_size_is_clamped_not_raised():
            fn = _chunk_text_fn()
            text = "abcdefghijklmnopqrstuvwxyz0123456789"
            chunks = _call_chunk_text(fn, text, chunk_size=10, overlap=50)
            assert chunks is not None
            assert len(chunks) >= 1
            for item in chunks:
                piece = item.get("text", item) if isinstance(item, dict) else item
                assert len(str(piece)) <= 10
        '''
    ).lstrip()
    return {
        "chunker.py": chunker,
        "tests/test_chunker.py": stale_test,
        "requirements.txt": "pytest>=7.0\n",
    }


def test_offline_engineering_e2e_heal_fixes_chunk_text_source_mismatch(tmp_path: Path):
    """不跑完整线上 build：mismatched 工程 → heal → 本地 pytest 过关。"""
    files = _mismatched_chunker_project()

    # Before heal: TypeError must be classifiable as contract mismatch.
    root_broken = tmp_path / "broken"
    (root_broken / "tests").mkdir(parents=True)
    for rel, body in files.items():
        target = root_broken / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")

    broken_run = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--tb=short",
            "tests/test_chunker.py::test_overlap_ge_chunk_size_is_clamped_not_raised",
        ],
        cwd=root_broken,
        capture_output=True,
        text=True,
        check=False,
    )
    assert broken_run.returncode != 0
    classification = classify_engineering_failure(broken_run.stdout + broken_run.stderr)
    assert classification["class"] == EngineeringFailureClass.CONTRACT_MISMATCH.value
    assert is_platform_fixable(classification)

    healed, changed = apply_kb_qa_heals_to_project_files(files)
    assert "chunker.py" in changed
    assert "tests/test_chunker.py" in changed
    assert 'source: str = ""' in healed["chunker.py"] or 'source=""' in healed["chunker.py"]
    assert 'kwargs[name] = "fixture.txt"' in healed["tests/test_chunker.py"]

    root_fixed = tmp_path / "fixed"
    (root_fixed / "tests").mkdir(parents=True)
    for rel, body in healed.items():
        target = root_fixed / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")

    fixed_run = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--tb=short",
            "tests/test_chunker.py::test_overlap_ge_chunk_size_is_clamped_not_raised",
        ],
        cwd=root_fixed,
        capture_output=True,
        text=True,
        check=False,
    )
    assert fixed_run.returncode == 0, (fixed_run.stdout, fixed_run.stderr)


def test_offline_template_document_loader_runs_against_healed_chunker(tmp_path: Path):
    """模板测试 + heal 后的实现：离线跑完整 document_loader 契约模块。"""
    impl = textwrap.dedent(
        '''
        def chunk_text(
            text: str,
            source: str = "",
            chunk_size: int = 500,
            overlap: int = 50,
        ):
            if not isinstance(text, str):
                return []
            effective = min(overlap, max(0, chunk_size - 1))
            step = max(1, chunk_size - effective)
            return [
                {"text": text[i : i + chunk_size], "source": source, "chunk_index": n}
                for n, i in enumerate(range(0, len(text), step))
            ]


        def load_and_chunk(path, chunk_size=64, overlap=0):
            from pathlib import Path

            p = Path(path)
            if p.is_dir():
                files = sorted(p.glob("*.txt")) + sorted(p.glob("*.md"))
                if not files:
                    return []
                chunks = []
                for f in files:
                    chunks.extend(
                        chunk_text(
                            f.read_text(encoding="utf-8"),
                            source=f.name,
                            chunk_size=chunk_size,
                            overlap=overlap,
                        )
                    )
                return chunks
            if not p.exists():
                return []
            return chunk_text(
                p.read_text(encoding="utf-8"),
                source=p.name,
                chunk_size=chunk_size,
                overlap=overlap,
            )
        '''
    ).lstrip()
    template = kb_qa_test_template_for_path(
        "tests/test_document_loader.py",
        request=_KB_REQUEST,
    )
    assert template is not None
    files = {
        "document_loader.py": impl,
        "tests/test_document_loader.py": template,
    }
    healed, _ = apply_kb_qa_heals_to_project_files(files)

    root = tmp_path / "templated"
    (root / "tests").mkdir(parents=True)
    for rel, body in healed.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")

    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--tb=short",
            "tests/test_document_loader.py",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, (run.stdout, run.stderr)
