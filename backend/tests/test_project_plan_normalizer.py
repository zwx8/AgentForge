from __future__ import annotations

from copy import deepcopy

import pytest
from pydantic import ValidationError

from backend.app.agents.generator.project_plan_normalizer import (
    ProjectPlanNormalizer,
)
from backend.app.agents.generator.project_planning_service import (
    ProjectPlanningError,
    ProjectPlanningService,
)
from backend.app.schemas.project_plan import (
    ProjectDependency,
    ProjectPlan,
)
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


def test_normalize_strips_static_heavy_dependency_acceptance_criteria():
    """Source fix for 47612/6723/ed887: ban-torch / no-approval criteria leave acceptance."""
    response = {
        "acceptance_criteria": [
            "执行 python main.py load <dir> 输出 index_status: success。",
            (
                "项目不依赖 sentence-transformers, torch, tensorflow 等重型 ML 库，"
                "仅使用 httpx, numpy, pypdf 进行核心计算。"
            ),
            "运行 pytest 测试套件，所有测试用例全部通过。",
            (
                "No approval workflow is required; both tools are ungated and "
                "execute immediately."
            ),
            (
                "The project declares only httpx, pypdf, and pytest as third-party "
                "dependencies; no heavy ML stacks (sentence-transformers, torch, "
                "transformers, tensorflow) appear in requirements.txt."
            ),
            (
                "No tool in the project sets requires_approval=true; neither the CLI "
                "nor any source file defines an approval_token field or an approve "
                "subcommand."
            ),
            (
                "The project runs without importing or requiring any heavy ML libraries "
                "such as torch, sentence-transformers, or tensorflow."
            ),
            "ask 回答包含 '[来源: filename]' 引用。",
        ]
    }

    result = ProjectPlanNormalizer.normalize(response)

    assert result["acceptance_criteria"] == [
        "执行 python main.py load <dir> 输出 index_status: success。",
        "ask 回答包含 '[来源: filename]' 引用。",
    ]


def test_normalize_kb_qa_injects_embedding_and_save_contracts():
    """e39980: planner omitted vectorstore.save + EMBEDDING_MODEL — pin at normalize."""
    request = (
        "研发一个可独立运行的本地知识库问答 Agent：支持加载本地文档、检索相关片段并回答；"
        "命令行入口；自动化测试；回答需尽量带来源提示；无法回答时明确拒答。"
    )
    response = {
        "acceptance_criteria": [
            "load indexes documents",
            "ask cites sources",
            "ask refuses",
            "interactive exits",
            "no args usage",
        ],
        "files": [
            {
                "path": "config.py",
                "kind": "source",
                "purpose": "Config",
                "implementation_requirements": [
                    "get_config() -> dict",
                    "OLLAMA_HOST default http://127.0.0.1:11434",
                    "OLLAMA_MODEL default qwen3:4b-instruct",
                ],
                "depends_on": [],
            },
            {
                "path": "vectorstore.py",
                "kind": "source",
                "purpose": "Store",
                "implementation_requirements": [
                    "class VectorStore",
                    "add_chunks stores embeddings in memory",
                    "search by cosine similarity",
                ],
                "depends_on": [],
            },
            {
                "path": "tools.py",
                "kind": "source",
                "purpose": "Tools",
                "implementation_requirements": [
                    "load_local_documents chunks and embeds",
                    "Call vectorstore to add chunks with embeddings",
                    "search_knowledge_base queries the store",
                ],
                "depends_on": ["vectorstore.py"],
            },
            {
                "path": "llm_client.py",
                "kind": "source",
                "purpose": "LLM",
                "implementation_requirements": [
                    "class LLMClient",
                    "get_embedding via Ollama /api/embeddings",
                    "chat via Ollama /api/chat",
                ],
                "depends_on": [],
            },
            {
                "path": "document_loader.py",
                "kind": "source",
                "purpose": "Load",
                "implementation_requirements": [
                    "load_and_chunk(path, chunk_size)",
                    "CHUNK_OVERLAP default 50",
                ],
                "depends_on": [],
            },
            {
                "path": "agent.py",
                "kind": "source",
                "purpose": "Agent",
                "implementation_requirements": [
                    "answer_question(question) -> dict",
                ],
                "depends_on": [],
            },
            {
                "path": "main.py",
                "kind": "source",
                "purpose": "CLI",
                # 7a3977: planner often omits interactive — contract must inject it.
                "implementation_requirements": [
                    "Use argparse to define subcommands load and ask",
                    "The ask subcommand must accept --query (required)",
                ],
                "depends_on": ["tools.py"],
            },
            {
                "path": "requirements.txt",
                "kind": "dependency",
                "purpose": "Deps",
                "implementation_requirements": [
                    "List httpx for HTTP requests to Ollama",
                    "List numpy for efficient vector similarity calculations",
                    "List pypdf for PDF text extraction",
                ],
                "depends_on": [],
            },
            {
                "path": "README.md",
                "kind": "documentation",
                "purpose": "Docs",
                "implementation_requirements": [
                    "Explain how to run the CLI",
                    "Include instructions for running the test suite via pytest",
                ],
                "depends_on": [],
            },
        ],
        "dependencies": [],
        "entrypoint": "main.py",
        "project_name": "kb_qa",
        "description": "KB",
        "architecture_summary": "CLI",
    }
    result = ProjectPlanNormalizer.normalize(response, request=request)
    by_path = {file["path"]: file for file in result["files"]}

    config_blob = "\n".join(by_path["config.py"]["implementation_requirements"]).casefold()
    assert "embedding_model" in config_blob or "nomic-embed" in config_blob

    vs_blob = "\n".join(by_path["vectorstore.py"]["implementation_requirements"]).casefold()
    assert "save" in vs_blob

    tools_blob = "\n".join(by_path["tools.py"]["implementation_requirements"]).casefold()
    assert "save" in tools_blob

    llm_blob = "\n".join(by_path["llm_client.py"]["implementation_requirements"]).casefold()
    assert "embedding_model" in llm_blob or "chat_model" in llm_blob

    main_blob = "\n".join(by_path["main.py"]["implementation_requirements"]).casefold()
    assert "interactive" in main_blob
    assert "stdin" in main_blob

    loader_blob = "\n".join(
        by_path["document_loader.py"]["implementation_requirements"]
    ).casefold()
    assert "overlap" in loader_blob and "chunk_size" in loader_blob

    agent_blob = "\n".join(by_path["agent.py"]["implementation_requirements"]).casefold()
    assert "history" in agent_blob or "max_history" in agent_blob

    req_blob = "\n".join(by_path["requirements.txt"]["implementation_requirements"]).casefold()
    assert "pytest" in req_blob
    assert any(
        str(item.get("name") or "").casefold() == "pytest"
        for item in result["dependencies"]
        if isinstance(item, dict)
    )


def test_normalize_kb_qa_aligns_ask_str_with_agent_tests():
    """fd416ada: test_agent must not require dict shape when ask returns str."""
    request = (
        "研发一个可独立运行的本地知识库问答 Agent：支持加载本地文档、检索相关片段并回答；"
        "命令行入口；自动化测试。"
    )
    response = {
        "acceptance_criteria": [
            "load indexes documents",
            "ask cites sources",
            "ask refuses",
            "interactive exits",
            "no args usage",
        ],
        "files": [
            {
                "path": "agent.py",
                "kind": "source",
                "purpose": "Agent",
                "implementation_requirements": [
                    "answer_question(question) -> dict with answer and citations/refusal.",
                    "Keep conversation history.",
                ],
                "interfaces": [
                    {
                        "name": "Agent.ask",
                        "signature": "def ask(self, question: str, top_k: int = 3) -> dict",
                        "description": "Return a dict with answer and citations.",
                    }
                ],
                "depends_on": [],
            },
            {
                "path": "tests/test_agent.py",
                "kind": "test",
                "purpose": "Agent tests",
                "implementation_requirements": [
                    "Assert answer dict shape (answer text + citations / refusal).",
                ],
                "depends_on": [],
            },
            {
                "path": "main.py",
                "kind": "source",
                "purpose": "CLI",
                "implementation_requirements": [
                    "Use argparse to define subcommands load and ask",
                ],
                "depends_on": [],
            },
        ],
        "dependencies": [],
        "entrypoint": "main.py",
        "project_name": "kb_qa",
        "description": "KB",
        "architecture_summary": "CLI",
    }
    result = ProjectPlanNormalizer.normalize(response, request=request)
    by_path = {file["path"]: file for file in result["files"]}
    agent = "\n".join(by_path["agent.py"]["implementation_requirements"])
    tests = "\n".join(by_path["tests/test_agent.py"]["implementation_requirements"])
    assert "-> str" in agent or "return a str" in agent.casefold() or "returns a str" in agent.casefold()
    assert "answer_question(question) -> dict" not in agent
    assert "dict shape" not in tests.casefold()
    assert "str" in tests.casefold()
    assert "citation" in tests.casefold() or "来源" in tests or "refusal" in tests.casefold()
    ask_iface = by_path["agent.py"]["interfaces"][0]
    assert "-> str" in str(ask_iface.get("signature") or "")
    assert "-> dict" not in str(ask_iface.get("signature") or "").casefold()
    assert "dict" not in str(ask_iface.get("description") or "").casefold()


def test_normalize_kb_qa_pins_single_add_and_search_api_surface():
    """Public APIs must be add(chunks, embeddings) + search_knowledge_base only."""
    request = (
        "研发一个可独立运行的本地知识库问答 Agent：支持加载本地文档、检索相关片段并回答；"
        "命令行入口；自动化测试。"
    )
    response = {
        "acceptance_criteria": [
            "load indexes documents",
            "ask cites sources",
            "ask refuses",
            "interactive exits",
            "no args usage",
        ],
        "files": [
            {
                "path": "vectorstore.py",
                "kind": "source",
                "purpose": "Store",
                "implementation_requirements": [
                    "def add(self, embeddings, chunks) embeddings first.",
                ],
                "interfaces": [
                    {
                        "name": "VectorStore.add",
                        "signature": "def add(self, embeddings: list, chunks: list) -> None",
                        "description": "embeddings first",
                    }
                ],
                "depends_on": [],
            },
            {
                "path": "tools.py",
                "kind": "source",
                "purpose": "Tools",
                "implementation_requirements": [
                    "Expose knowledge_retrieval as the primary search API.",
                ],
                "interfaces": [
                    {
                        "name": "knowledge_retrieval",
                        "signature": "def knowledge_retrieval(query: str) -> dict",
                        "description": "retrieve",
                    }
                ],
                "depends_on": [],
            },
            {
                "path": "agent.py",
                "kind": "source",
                "purpose": "Agent",
                "implementation_requirements": [
                    "ask via knowledge_retrieval or equivalent.",
                ],
                "depends_on": [],
            },
            {
                "path": "main.py",
                "kind": "source",
                "purpose": "CLI",
                "implementation_requirements": [
                    "Use argparse to define subcommands load and ask",
                ],
                "depends_on": [],
            },
        ],
        "dependencies": [],
        "entrypoint": "main.py",
        "project_name": "kb_qa",
        "description": "KB",
        "architecture_summary": "CLI",
    }
    result = ProjectPlanNormalizer.normalize(response, request=request)
    by_path = {file["path"]: file for file in result["files"]}
    vs_reqs = "\n".join(by_path["vectorstore.py"]["implementation_requirements"]).casefold()
    tools_reqs = "\n".join(by_path["tools.py"]["implementation_requirements"]).casefold()
    agent_reqs = "\n".join(by_path["agent.py"]["implementation_requirements"]).casefold()
    assert "chunks" in vs_reqs and "embeddings" in vs_reqs
    assert "embeddings, chunks" not in vs_reqs or "chunks, embeddings" in vs_reqs
    assert "add(self, chunks" in vs_reqs or "chunks first" in vs_reqs or "chunks, embeddings" in vs_reqs
    vs_ifaces = by_path["vectorstore.py"]["interfaces"]
    assert any(
        "chunks" in str(item.get("signature") or "")
        and str(item.get("signature") or "").casefold().index("chunks")
        < str(item.get("signature") or "").casefold().index("embeddings")
        for item in vs_ifaces
        if isinstance(item, dict) and "add(" in str(item.get("signature") or "")
    )
    assert "search_knowledge_base" in tools_reqs
    assert "knowledge_retrieval" not in tools_reqs or "search_knowledge_base" in tools_reqs
    tools_ifaces = "\n".join(
        str(item.get("signature") or "") for item in by_path["tools.py"]["interfaces"]
    )
    assert "search_knowledge_base" in tools_ifaces
    assert "knowledge_retrieval" not in tools_ifaces
    assert "search_knowledge_base" in agent_reqs
    assert "must call tools.search_knowledge_base" in agent_reqs
    # Negative mention of the alias is OK; primary path must not be the alias alone.
    assert "ask via knowledge_retrieval or equivalent" not in agent_reqs


def test_normalize_kb_qa_hard_pins_threshold_host_refusal_and_citation():
    """Batch de2cb4 follow-ups: threshold, host scheme, refusal, citation forms."""
    request = (
        "研发一个可独立运行的本地知识库问答 Agent：支持加载本地文档、检索相关片段并回答；"
        "命令行入口；自动化测试。"
    )
    response = {
        "acceptance_criteria": [
            "load indexes documents",
            "ask cites sources",
            "ask refuses",
            "interactive exits",
            "no args usage",
        ],
        "files": [
            {
                "path": "config.py",
                "kind": "source",
                "purpose": "Config",
                "implementation_requirements": [
                    "RELEVANCE_THRESHOLD default 0.8 so only strong matches pass.",
                    "OLLAMA_HOST may be bare host without scheme.",
                ],
                "depends_on": [],
            },
            {
                "path": "agent.py",
                "kind": "source",
                "purpose": "Agent",
                "implementation_requirements": [
                    "Always refuse even when chunks exist if score looks weak.",
                    "Citations must use XML only; forbid [Source: ...] markers.",
                ],
                "depends_on": [],
            },
            {
                "path": "main.py",
                "kind": "source",
                "purpose": "CLI",
                "implementation_requirements": [
                    "Use argparse to define subcommands load and ask",
                ],
                "depends_on": [],
            },
        ],
        "dependencies": [],
        "entrypoint": "main.py",
        "project_name": "kb_qa",
        "description": "KB",
        "architecture_summary": "CLI",
    }
    result = ProjectPlanNormalizer.normalize(response, request=request)
    by_path = {file["path"]: file for file in result["files"]}
    config = "\n".join(by_path["config.py"]["implementation_requirements"]).casefold()
    agent = "\n".join(by_path["agent.py"]["implementation_requirements"])
    agent_cf = agent.casefold()
    assert "0.8" not in config or "0.25" in config or "<= 0.35" in config
    assert "modest" in config or "0.25" in config or "0.35" in config
    assert "http://" in config or "scheme" in config
    assert "always refuse" not in agent_cf
    assert "only when" in agent_cf or "no usable" in agent_cf
    assert "[source:" in agent_cf or "[来源:" in agent
    tools_test = "\n".join(
        by_path["tests/test_tools.py"]["implementation_requirements"]
    ).casefold()
    assert "reload" in tools_test or "persist" in tools_test


def test_normalize_kb_qa_batch_pins_refusal_threshold_host_citation():
    """Batch acceptance modes: refusal policy, threshold, host scheme, citation."""
    request = (
        "研发一个可独立运行的本地知识库问答 Agent：支持加载本地文档、检索相关片段并回答；"
        "命令行入口；自动化测试。"
    )
    response = {
        "acceptance_criteria": [
            "load indexes documents",
            "ask cites sources",
            "ask refuses",
            "interactive exits",
            "no args usage",
        ],
        "files": [
            {
                "path": "config.py",
                "kind": "source",
                "purpose": "Config",
                "implementation_requirements": [
                    "OLLAMA_HOST may be bare host without scheme.",
                    "RELEVANCE_THRESHOLD default 0.8 at least 0.5.",
                ],
                "depends_on": [],
            },
            {
                "path": "agent.py",
                "kind": "source",
                "purpose": "Agent",
                "implementation_requirements": [
                    "Always refuse even when chunks exist; must refuse if score low.",
                    "Citation must use XML only; forbid [Source and forbid [来源 forms.",
                ],
                "depends_on": [],
            },
            {
                "path": "main.py",
                "kind": "source",
                "purpose": "CLI",
                "implementation_requirements": [
                    "Use argparse to define subcommands load and ask",
                ],
                "depends_on": [],
            },
        ],
        "dependencies": [],
        "entrypoint": "main.py",
        "project_name": "kb_qa",
        "description": "KB",
        "architecture_summary": "CLI",
    }
    result = ProjectPlanNormalizer.normalize(response, request=request)
    by_path = {file["path"]: file for file in result["files"]}
    config = "\n".join(by_path["config.py"]["implementation_requirements"]).casefold()
    agent = "\n".join(by_path["agent.py"]["implementation_requirements"]).casefold()
    assert "http://" in config and "scheme" in config
    assert "without scheme" not in config
    assert "0.25" in config or "0.35" in config or "modest" in config
    assert "0.8" not in config or "<= 0.35" in config
    assert "only when" in agent or "no usable" in agent
    assert "always refuse" not in agent
    assert "[source:" in agent or "[来源:" in agent or "citation markers" in agent
    assert "forbid [source" not in agent
    agent_tests = "\n".join(
        by_path["tests/test_agent.py"]["implementation_requirements"]
    ).casefold()
    assert "must not emit the refusal" in agent_tests or "citation" in agent_tests


def test_normalize_kb_qa_hard_pins_cross_process_persist_contract():
    """de2cb4: load/ask are separate processes — pin save + shared store path."""
    request = (
        "研发一个可独立运行的本地知识库问答 Agent：支持加载本地文档、检索相关片段并回答；"
        "命令行入口；自动化测试。"
    )
    response = {
        "acceptance_criteria": [
            "load indexes documents",
            "ask cites sources",
            "ask refuses",
            "interactive exits",
            "no args usage",
        ],
        "files": [
            {
                "path": "tools.py",
                "kind": "source",
                "purpose": "Tools",
                "implementation_requirements": [
                    "Keep an in-memory only index; no need to persist or save.",
                    "search may reuse process memory and do not reload from disk.",
                ],
                "depends_on": [],
            },
            {
                "path": "vectorstore.py",
                "kind": "source",
                "purpose": "Store",
                "implementation_requirements": [
                    "In-memory only store is fine; skip save.",
                ],
                "depends_on": [],
            },
            {
                "path": "main.py",
                "kind": "source",
                "purpose": "CLI",
                "implementation_requirements": [
                    "Use argparse to define subcommands load and ask",
                ],
                "depends_on": [],
            },
        ],
        "dependencies": [],
        "entrypoint": "main.py",
        "project_name": "kb_qa",
        "description": "KB",
        "architecture_summary": "CLI",
    }
    result = ProjectPlanNormalizer.normalize(response, request=request)
    by_path = {file["path"]: file for file in result["files"]}
    tools = "\n".join(by_path["tools.py"]["implementation_requirements"]).casefold()
    store = "\n".join(by_path["vectorstore.py"]["implementation_requirements"]).casefold()
    assert "in-memory only" not in tools
    assert "no need to persist" not in tools
    assert "save" in tools and ("get_vector_store_path" in tools or "vector_store_path" in tools)
    assert "in-memory only" not in store
    assert "skip save" not in store
    assert "save" in store or "persist" in store or "reload" in store


def test_normalize_kb_qa_hard_pins_sliding_window_drops_paragraph_plans():
    """174ab7: paragraph-aware chunk plans contradict character sliding tests."""
    request = (
        "研发一个可独立运行的本地知识库问答 Agent：支持加载本地文档、检索相关片段并回答；"
        "命令行入口；自动化测试。"
    )
    response = {
        "acceptance_criteria": [
            "load indexes documents",
            "ask cites sources",
            "ask refuses",
            "interactive exits",
            "no args usage",
        ],
        "files": [
            {
                "path": "chunker.py",
                "kind": "source",
                "purpose": "Chunker",
                "implementation_requirements": [
                    "Prefer paragraph-aware boundaries when splitting text.",
                    "Respect sentence boundaries for nicer chunks.",
                ],
                "depends_on": [],
            },
            {
                "path": "tests/test_chunker.py",
                "kind": "test",
                "purpose": "chunk tests",
                "implementation_requirements": [
                    "Assert paragraph-aware boundaries and all(len==chunk_size).",
                ],
                "depends_on": [],
            },
            {
                "path": "main.py",
                "kind": "source",
                "purpose": "CLI",
                "implementation_requirements": [
                    "Use argparse to define subcommands load and ask",
                ],
                "depends_on": [],
            },
        ],
        "dependencies": [],
        "entrypoint": "main.py",
        "project_name": "kb_qa",
        "description": "KB",
        "architecture_summary": "CLI",
    }
    result = ProjectPlanNormalizer.normalize(response, request=request)
    by_path = {file["path"]: file for file in result["files"]}
    chunker = "\n".join(by_path["chunker.py"]["implementation_requirements"]).casefold()
    assert "character-level sliding" in chunker or "sliding window" in chunker
    assert "paragraph-aware" not in chunker
    assert "sentence boundary" not in chunker
    tests = "\n".join(by_path["tests/test_chunker.py"]["implementation_requirements"]).casefold()
    assert "paragraph-aware" not in tests
    assert "len(chunk) <= chunk_size" in tests or "sliding" in tests


def test_normalize_kb_qa_hard_pins_history_window_and_drops_unlimited():
    """History soft-append left 'keep all' next to trim pins; strip-and-pin once."""
    request = (
        "研发一个可独立运行的本地知识库问答 Agent：支持加载本地文档、检索相关片段并回答；"
        "命令行入口；自动化测试。"
    )
    response = {
        "acceptance_criteria": [
            "load indexes documents",
            "ask cites sources",
            "ask refuses",
            "interactive exits",
            "no args usage",
        ],
        "files": [
            {
                "path": "agent.py",
                "kind": "source",
                "purpose": "Agent",
                "implementation_requirements": [
                    "Keep all history forever; never trim conversation turns.",
                    "Unlimited history in outbound chat messages.",
                ],
                "depends_on": [],
            },
            {
                "path": "main.py",
                "kind": "source",
                "purpose": "CLI",
                "implementation_requirements": [
                    "Use argparse to define subcommands load and ask",
                ],
                "depends_on": [],
            },
        ],
        "dependencies": [],
        "entrypoint": "main.py",
        "project_name": "kb_qa",
        "description": "KB",
        "architecture_summary": "CLI",
    }
    result = ProjectPlanNormalizer.normalize(response, request=request)
    by_path = {file["path"]: file for file in result["files"]}
    agent_reqs = by_path["agent.py"]["implementation_requirements"]
    blob = "\n".join(agent_reqs).casefold()
    assert "most recent" in blob or "n=2" in blob or "history_turns" in blob
    assert "keep all history" not in blob
    assert "never trim" not in blob
    assert "unlimited history" not in blob
    # Exactly one canonical history pin (not duplicated soft appends).
    history_pins = [
        item
        for item in agent_reqs
        if "max_history" in item.casefold() or "history_turns" in item.casefold()
    ]
    assert len(history_pins) == 1


def test_normalize_kb_qa_strips_contradictory_dim_mismatch_requirements():
    """27004c: LLM 'return [] on dim mismatch' must not coexist with ValueError tests."""
    request = (
        "研发一个可独立运行的本地知识库问答 Agent：支持加载本地文档、检索相关片段并回答；"
        "命令行入口；自动化测试。"
    )
    response = {
        "acceptance_criteria": [
            "load indexes documents",
            "ask cites sources",
            "ask refuses",
            "interactive exits",
            "no args usage",
        ],
        "files": [
            {
                "path": "src/vectorstore.py",
                "kind": "source",
                "purpose": "Store",
                "implementation_requirements": [
                    "class VectorStore",
                    (
                        "If query_embedding dimension does not match stored dimension, "
                        "return an empty list (no exception)."
                    ),
                    "search returns [] when store is empty",
                ],
                "depends_on": [],
            },
            {
                "path": "main.py",
                "kind": "source",
                "purpose": "CLI",
                "implementation_requirements": [
                    "Use argparse to define subcommands load and ask",
                ],
                "depends_on": [],
            },
        ],
        "dependencies": [],
        "entrypoint": "main.py",
        "project_name": "kb_qa",
        "description": "KB",
        "architecture_summary": "CLI",
    }
    result = ProjectPlanNormalizer.normalize(response, request=request)
    by_path = {file["path"]: file for file in result["files"]}
    # c9aa4335: src/vectorstore.py is flattened to root vectorstore.py for KB-QA.
    assert "src/vectorstore.py" not in by_path
    vs = "\n".join(by_path["vectorstore.py"]["implementation_requirements"])
    assert "ValueError" in vs
    assert "return an empty list (no exception)" not in vs
    assert "empty" in vs.casefold()  # empty store [] still allowed in canonical text
    test_vs = "\n".join(by_path["tests/test_vectorstore.py"]["implementation_requirements"])
    assert "ValueError" in test_vs


def test_normalize_kb_qa_fills_inventory_and_overwrites_test_requirements():
    """Root contract: ensure modules/tests exist and overwrite free-form test plans."""
    request = (
        "研发一个可独立运行的本地知识库问答 Agent：支持加载本地文档、检索相关片段并回答；"
        "命令行入口；自动化测试。"
    )
    response = {
        "acceptance_criteria": [
            "load indexes documents",
            "ask cites sources",
            "ask refuses",
            "interactive exits",
            "no args usage",
        ],
        "files": [
            {
                "path": "main.py",
                "kind": "source",
                "purpose": "CLI",
                "implementation_requirements": [
                    "Use argparse to define subcommands load and ask",
                ],
                "depends_on": [],
            },
            {
                "path": "tests/test_vectorstore.py",
                "kind": "test",
                "purpose": "vector tests",
                "implementation_requirements": [
                    "Search on empty store must raise ValueError for dimension mismatch.",
                ],
                "depends_on": [],
            },
        ],
        "dependencies": [],
        "entrypoint": "main.py",
        "project_name": "kb_qa",
        "description": "KB",
        "architecture_summary": "CLI",
    }
    result = ProjectPlanNormalizer.normalize(response, request=request)
    by_path = {file["path"]: file for file in result["files"]}

    for required in (
        "config.py",
        "document_loader.py",
        "vectorstore.py",
        "llm_client.py",
        "tools.py",
        "agent.py",
        "main.py",
        "tests/test_document_loader.py",
        "tests/test_vectorstore.py",
        "tests/test_agent.py",
        "tests/test_tools.py",
        "requirements.txt",
        "README.md",
    ):
        assert required in by_path, required

    vs_test = "\n".join(by_path["tests/test_vectorstore.py"]["implementation_requirements"])
    assert "seed" in vs_test.casefold() or "store.add" in vs_test.casefold()
    assert "empty store" in vs_test.casefold() or "empty-store" in vs_test.casefold()
    # Free-form planner wording must be replaced, not merely appended.
    assert "Search on empty store must raise" not in vs_test

    agent_test = "\n".join(by_path["tests/test_agent.py"]["implementation_requirements"])
    assert "max_history_turns" in agent_test.casefold() or "history" in agent_test.casefold()


def test_normalize_keeps_criteria_when_all_would_be_stripped():
    """Do not empty acceptance_criteria (schema requires ≥1)."""
    only_static = [
        (
            "项目不依赖 sentence-transformers, torch 等重型 ML 库，"
            "仅使用 httpx 进行核心计算。"
        ),
    ]
    result = ProjectPlanNormalizer.normalize({"acceptance_criteria": only_static})
    assert result["acceptance_criteria"] == only_static


def test_normalize_dependency_description():
    response = {
        "dependencies": [
            {
                "name": "ollama",
                "description": "Connect to the local LLM.",
            }
        ]
    }

    result = ProjectPlanNormalizer.normalize(response)

    assert result == {
        "dependencies": [
            {
                "name": "ollama",
                "purpose": "Connect to the local LLM.",
            }
        ]
    }


def test_canonical_dependency_unchanged():
    response = {
        "dependencies": [
            {
                "name": "ollama",
                "version_constraint": ">=0.4",
                "purpose": "Connect to the local LLM.",
            }
        ]
    }

    assert ProjectPlanNormalizer.normalize(response) == response


def test_multiple_dependencies_normalized():
    response = {
        "dependencies": [
            {
                "name": "ollama",
                "description": "Connect to the local LLM.",
            },
            {
                "name": "pydantic",
                "description": "Validate structured data.",
            },
            {
                "name": "numpy",
                "purpose": "Perform numerical calculations.",
            },
        ]
    }

    result = ProjectPlanNormalizer.normalize(response)

    assert len(result["dependencies"]) == 3

    for dependency in result["dependencies"]:
        assert "purpose" in dependency
        assert "description" not in dependency

        ProjectDependency.model_validate(dependency)


def test_original_response_not_mutated():
    response = {
        "dependencies": [
            {
                "name": "ollama",
                "description": "Connect to the local LLM.",
            }
        ]
    }

    original = deepcopy(response)

    ProjectPlanNormalizer.normalize(response)

    assert response == original


def test_normalized_response_is_independent():
    response = {
        "dependencies": [
            {
                "name": "ollama",
                "purpose": "Connect to the local LLM.",
            }
        ]
    }

    result = ProjectPlanNormalizer.normalize(response)

    result["dependencies"][0]["purpose"] = "Modified."

    assert response["dependencies"][0]["purpose"] == "Connect to the local LLM."


def test_identical_alias_removed():
    response = {
        "dependencies": [
            {
                "name": "ollama",
                "purpose": "Connect to the local LLM.",
                "description": "Connect to the local LLM.",
            }
        ]
    }

    result = ProjectPlanNormalizer.normalize(response)

    dependency = result["dependencies"][0]

    assert "description" not in dependency

    assert dependency["purpose"] == "Connect to the local LLM."


def test_conflicting_alias_preserved():
    response = {
        "dependencies": [
            {
                "name": "ollama",
                "purpose": "Generate answers.",
                "description": "Store documents.",
            }
        ]
    }

    result = ProjectPlanNormalizer.normalize(response)

    assert result == response

    with pytest.raises(ValidationError):
        ProjectDependency.model_validate(result["dependencies"][0])


def test_missing_dependency_name_not_invented():
    response = {
        "dependencies": [
            {
                "description": "Connect to the local LLM.",
            }
        ]
    }

    result = ProjectPlanNormalizer.normalize(response)

    dependency = result["dependencies"][0]

    assert "name" not in dependency

    assert dependency["purpose"] == "Connect to the local LLM."

    with pytest.raises(ValidationError):
        ProjectDependency.model_validate(dependency)


def test_missing_purpose_not_invented():
    response = {
        "dependencies": [
            {
                "name": "ollama",
            }
        ]
    }

    result = ProjectPlanNormalizer.normalize(response)

    assert result == response

    with pytest.raises(ValidationError):
        ProjectDependency.model_validate(result["dependencies"][0])


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "   ",
        123,
        True,
        [],
        {},
    ],
)
def test_invalid_alias_value_not_normalized(value):
    response = {
        "dependencies": [
            {
                "name": "ollama",
                "description": value,
            }
        ]
    }

    result = ProjectPlanNormalizer.normalize(response)

    assert result == response

    with pytest.raises(ValidationError):
        ProjectDependency.model_validate(result["dependencies"][0])


def test_unknown_fields_not_removed():
    response = {
        "dependencies": [
            {
                "name": "ollama",
                "description": "Connect to the local LLM.",
                "unexpected_field": "invalid",
            }
        ]
    }

    result = ProjectPlanNormalizer.normalize(response)

    dependency = result["dependencies"][0]

    assert "unexpected_field" in dependency

    with pytest.raises(ValidationError):
        ProjectDependency.model_validate(dependency)


def test_top_level_description_unchanged():
    response = {
        "description": "An autonomous Agent project.",
        "dependencies": [
            {
                "name": "ollama",
                "description": "Connect to the local LLM.",
            }
        ],
    }

    result = ProjectPlanNormalizer.normalize(response)

    assert result["description"] == "An autonomous Agent project."

    assert "purpose" not in result


def test_interface_description_unchanged():
    response = {
        "files": [
            {
                "path": "agent.py",
                "purpose": "Implement the Agent.",
                "interfaces": [
                    {
                        "name": "run",
                        "signature": "run(query: str) -> str",
                        "description": "Process user queries.",
                    }
                ],
            }
        ],
        "dependencies": [
            {
                "name": "ollama",
                "description": "Connect to the local LLM.",
            }
        ],
    }

    result = ProjectPlanNormalizer.normalize(response)

    assert result["files"] == response["files"]


def test_empty_dependencies_unchanged():
    response = {
        "dependencies": [],
    }

    assert ProjectPlanNormalizer.normalize(response) == response


def test_missing_dependencies_unchanged():
    response = {
        "project_name": "custom_agent",
    }

    assert ProjectPlanNormalizer.normalize(response) == response


@pytest.mark.parametrize(
    "dependencies",
    [
        None,
        "ollama",
        {},
        123,
        True,
    ],
)
def test_invalid_dependencies_container_unchanged(
    dependencies,
):
    response = {
        "dependencies": dependencies,
    }

    assert ProjectPlanNormalizer.normalize(response) == response


def test_invalid_dependency_items_unchanged():
    response = {
        "dependencies": [
            None,
            "ollama",
            123,
        ]
    }

    assert ProjectPlanNormalizer.normalize(response) == response


@pytest.mark.parametrize(
    "response",
    [
        None,
        [],
        "invalid",
        123,
        True,
    ],
)
def test_non_dictionary_response_rejected(response):
    with pytest.raises(TypeError):
        ProjectPlanNormalizer.normalize(response)


def test_normalization_is_idempotent():
    response = {
        "dependencies": [
            {
                "name": "ollama",
                "description": "Connect to the local LLM.",
            }
        ]
    }

    first = ProjectPlanNormalizer.normalize(response)

    second = ProjectPlanNormalizer.normalize(first)

    assert first == second


def test_normalized_plan_passes_strict_schema(
    model_project_plan,
):
    response = deepcopy(model_project_plan)

    response["dependencies"] = [
        {
            "name": "ollama",
            "description": "Connect to the local LLM.",
        },
        {
            "name": "pydantic",
            "description": "Validate structured data.",
        },
    ]

    normalized = ProjectPlanNormalizer.normalize(response)

    result = ProjectPlan.model_validate(normalized)

    assert len(result.dependencies) == 2

    assert result.dependencies[0].purpose == "Connect to the local LLM."


def test_service_accepts_normalized_response(
    agent_spec,
    development_plan,
    model_project_plan,
):
    response = deepcopy(model_project_plan)

    response["dependencies"] = [
        {
            "name": "ollama",
            "description": "Connect to the local LLM.",
        }
    ]

    client = FakeLLMClient([response])

    service = ProjectPlanningService(client)

    result = service.generate(
        request="Build a custom Agent.",
        plan=development_plan,
        agent_spec=agent_spec,
    )

    assert isinstance(result, ProjectPlan)
    assert len(client.calls) == 1

    assert result.dependencies[0].name == "ollama"

    assert result.dependencies[0].purpose == "Connect to the local LLM."


def test_service_retries_missing_dependency_name(
    agent_spec,
    development_plan,
    model_project_plan,
):
    invalid = deepcopy(model_project_plan)

    invalid["dependencies"] = [
        {
            "description": "Connect to the local LLM.",
        }
    ]

    corrected = deepcopy(model_project_plan)

    corrected["dependencies"] = [
        {
            "name": "ollama",
            "description": "Connect to the local LLM.",
        }
    ]

    client = FakeLLMClient(
        [
            invalid,
            corrected,
        ]
    )

    result = ProjectPlanningService(client).generate(
        request="Build a custom Agent.",
        plan=development_plan,
        agent_spec=agent_spec,
    )

    assert len(client.calls) == 2
    assert result.dependencies[0].name == "ollama"


def test_service_rejects_conflicting_dependency_fields(
    agent_spec,
    development_plan,
    model_project_plan,
):
    response = deepcopy(model_project_plan)

    response["dependencies"] = [
        {
            "name": "ollama",
            "purpose": "Generate answers.",
            "description": "Store documents.",
        }
    ]

    client = FakeLLMClient(
        [
            response,
            response,
        ]
    )

    service = ProjectPlanningService(
        client,
        max_attempts=2,
    )

    with pytest.raises(ProjectPlanningError) as exc:
        service.generate(
            request="Build a custom Agent.",
            plan=development_plan,
            agent_spec=agent_spec,
        )

    assert len(client.calls) == 2

    assert isinstance(
        exc.value.__cause__,
        ValidationError,
    )


def test_service_rejects_invalid_package_name(
    agent_spec,
    development_plan,
    model_project_plan,
):
    response = deepcopy(model_project_plan)

    response["dependencies"] = [
        {
            "name": "../invalid-package",
            "description": "Invalid package.",
        }
    ]

    client = FakeLLMClient([response])

    service = ProjectPlanningService(
        client,
        max_attempts=1,
    )

    with pytest.raises(ProjectPlanningError):
        service.generate(
            request="Build a custom Agent.",
            plan=development_plan,
            agent_spec=agent_spec,
        )


def test_service_preserves_cycle_validation(
    agent_spec,
    development_plan,
    model_project_plan,
):
    response = deepcopy(model_project_plan)

    response["dependencies"] = [
        {
            "name": "ollama",
            "description": "Connect to the local LLM.",
        }
    ]

    response["files"][1]["depends_on"] = ["main.py"]

    client = FakeLLMClient([response])

    service = ProjectPlanningService(
        client,
        max_attempts=1,
    )

    with pytest.raises(ProjectPlanningError) as exc:
        service.generate(
            request="Build a custom Agent.",
            plan=development_plan,
            agent_spec=agent_spec,
        )

    assert "Circular file dependency detected" in str(exc.value.__cause__)
