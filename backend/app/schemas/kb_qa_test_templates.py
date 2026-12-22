"""Contract-derived KB-QA test templates and heal stubs.

Templates call the **single** platform API surface only:
``VectorStore.add(chunks, embeddings)`` and ``tools.search_knowledge_base``.
Codegen/heals pin generation to the same shapes — tests must not guess aliases.
"""
from __future__ import annotations

from pathlib import PurePosixPath

from backend.app.schemas.acceptance_design_contract import is_local_kb_qa_request

# Canonical seed: chunks first, embeddings second (matches design contract).
_SEED_STORE_HELPER = '''
def _contract_seed_store(store, embedding):
    pytest = __import__("pytest")
    chunk = {"id": "seed", "text": "seed", "source": "t.txt"}
    emb = list(embedding)
    if not hasattr(store, "add"):
        pytest.skip("VectorStore.add missing")
    store.add(chunks=[chunk], embeddings=[emb])
    return emb
'''

_VECTORSTORE_DIM_STUB = (
    "\n"
    + _SEED_STORE_HELPER
    + '''

def test_contract_dimension_mismatch_requires_seeded_store():
    """Platform contract: empty-store search returns []; seed before ValueError."""
    import importlib

    pytest = __import__("pytest")
    try:
        VectorStore = importlib.import_module("vectorstore").VectorStore
    except ImportError:
        pytest.skip("vectorstore module missing")

    store = VectorStore("/tmp/agentforge_contract_vector_store.json")
    emb = _contract_seed_store(store, [1.0, 0.0])
    mismatch = list(emb) + [0.0]
    with pytest.raises(ValueError):
        store.search(mismatch, top_k=1)
'''
)

_PATCH_RETRIEVAL_HELPER = '''
def _contract_patch_retrieval(monkeypatch, agent_mod, payload):
    """Patch canonical retrieval only: tools.search_knowledge_base.

    Use importlib (not ``import tools``) so static validation does not treat
    ``tools`` as an undeclared third-party dependency (c9aa4335).
    """
    import importlib

    def fake_search(query, top_k=3, **_kwargs):
        return dict(payload)

    if hasattr(agent_mod, "search_knowledge_base"):
        monkeypatch.setattr(agent_mod, "search_knowledge_base", fake_search, raising=False)
    try:
        monkeypatch.setattr("tools.search_knowledge_base", fake_search, raising=False)
    except Exception:
        pass
    try:
        tools_mod = importlib.import_module("tools")
        if hasattr(tools_mod, "search_knowledge_base"):
            monkeypatch.setattr(tools_mod, "search_knowledge_base", fake_search, raising=False)
    except Exception:
        pass
'''

_AGENT_ASK_STR_STUB = (
    "\n"
    + _PATCH_RETRIEVAL_HELPER
    + '''

def test_contract_ask_returns_str_with_citation_or_refusal(monkeypatch):
    """Platform contract: ask returns str (not dict); citation or refusal text."""
    import importlib

    agent_mod = importlib.import_module("agent")
    Agent = getattr(agent_mod, "Agent", None) or getattr(agent_mod, "QAAgent", None)
    if Agent is None:
        __import__("pytest").skip("No Agent class found")

    _contract_patch_retrieval(
        monkeypatch,
        agent_mod,
        {
            "retrieved_chunks": [{"text": "ctx", "source": "doc.txt"}],
            "matched_chunks": ["ctx"],
            "source_documents": ["doc.txt"],
            "source_file_paths": ["doc.txt"],
            "relevance_scores": [0.99],
        },
    )

    def _fake_chat(_messages, **_kwargs):
        return "hello [Source: doc.txt]"

    for name in ("chat", "llm_chat", "complete"):
        if hasattr(agent_mod, name):
            monkeypatch.setattr(agent_mod, name, _fake_chat, raising=False)
    try:
        monkeypatch.setattr("llm_client.chat", _fake_chat, raising=False)
    except Exception:
        pass

    instance = Agent() if callable(Agent) else Agent
    ask = getattr(instance, "ask", None) or getattr(instance, "answer_question", None)
    if ask is None:
        __import__("pytest").skip("Agent has no ask/answer_question")
    result = ask("what?")
    assert isinstance(result, str)
    low = result.casefold()
    assert (
        "[source:" in low
        or "[来源:" in result
        or "cannot answer" in low
        or "无法回答" in result
        or "refuse" in low
    )
'''
)

_TEMPLATE_DOCUMENT_LOADER = '''\
"""Contract tests for document loading / chunking (KB-QA)."""
from __future__ import annotations

import importlib
import inspect

import pytest


def _chunk_text_fn():
    """Prefer pure text chunkers; load_and_chunk expects file paths."""
    for mod_name, attr in (
        ("document_loader", "chunk_text"),
        ("chunker", "chunk_text"),
        ("chunker", "chunk"),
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
    """Invoke chunk_text helpers across common KB-QA signatures.

    Generated APIs may be ``chunk_text(text, chunk_size=..., overlap=...)`` or
    require a document id as the second positional
    (``chunk_text(text, source, ...)``). Contract tests must supply ``source``
    when it is required — otherwise overlap-clamp proofs fail with TypeError
    (cb3faf9a) even though chunking itself is correct.
    """
    params = inspect.signature(fn).parameters
    kwargs = {}
    if "chunk_size" in params:
        kwargs["chunk_size"] = chunk_size
    if "overlap" in params:
        kwargs["overlap"] = overlap
    elif "chunk_overlap" in params:
        kwargs["chunk_overlap"] = overlap
    # Fill required metadata args that are not the text body.
    for name, param in params.items():
        if name in {"text", "content", "body", "self", "cls"}:
            continue
        if name in kwargs:
            continue
        if param.kind not in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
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


def _path_arg_for_param(param, paths):
    """Bind path args by annotation: str APIs want a single path / CSV."""
    ann = str(param.annotation)
    if param.name in {"path", "directory", "data_dir", "root"}:
        return paths[0]
    if "list" in ann.casefold() or "sequence" in ann.casefold() or "iterable" in ann.casefold():
        return list(paths)
    if ann in {"str", "string"} or ann.endswith("str") or "str |" in ann or "Path" in ann:
        return paths[0]
    # Name hints when annotation is missing/Empty.
    if param.name in {"file_paths", "paths"}:
        return list(paths)
    return paths[0]


def _call_load_paths(fn, paths, *, chunk_size=64, overlap=0):
    params = inspect.signature(fn).parameters
    kwargs = {}
    names = [n for n in params if n != "self"]
    first = names[0] if names else ""
    args: list = []
    if first:
        args.append(_path_arg_for_param(params[first], paths))
    else:
        args.append(list(paths))
    if "chunk_size" in params:
        kwargs["chunk_size"] = chunk_size
    if "overlap" in params:
        kwargs["overlap"] = overlap
    elif "chunk_overlap" in params:
        kwargs["chunk_overlap"] = overlap
    try:
        return fn(*args, **kwargs)
    except TypeError:
        # Fallback: flip list <-> str for misannotated file_paths: str APIs.
        alt = paths[0] if isinstance(args[0], list) else list(paths)
        return fn(alt, **kwargs)


def _is_empty_load_result(result) -> bool:
    if result is None:
        return True
    if result == [] or result == ():
        return True
    if isinstance(result, dict):
        total = result.get("total_chunks", result.get("chunk_count"))
        if total is not None:
            return int(total) == 0
        status = str(result.get("ingestion_status") or result.get("status") or "").casefold()
        return "success" in status and not result.get("chunks")
    try:
        return len(result) == 0
    except TypeError:
        return False


def test_overlap_ge_chunk_size_is_clamped_not_raised():
    fn = _chunk_text_fn()
    text = "abcdefghijklmnopqrstuvwxyz0123456789"
    chunks = _call_chunk_text(fn, text, chunk_size=10, overlap=50)
    assert chunks is not None
    assert len(chunks) >= 1
    for item in chunks:
        piece = item.get("text", item) if isinstance(item, dict) else item
        assert len(str(piece)) <= 10


def test_empty_directory_yields_no_chunks(tmp_path):
    empty = tmp_path / "empty_docs"
    empty.mkdir()
    for mod_name, attr in (
        ("document_loader", "load_and_chunk"),
        ("document_loader", "load_documents"),
        ("tools", "ingest_local_documents"),
        ("tools", "load_local_documents"),
    ):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        fn = getattr(mod, attr, None)
        if not callable(fn):
            continue
        try:
            result = _call_load_paths(fn, [str(empty)], chunk_size=64, overlap=0)
        except TypeError:
            continue
        assert _is_empty_load_result(result)
        return
    pytest.skip("No empty-directory load entry found")
'''

_TEMPLATE_VECTORSTORE = '''\
"""Contract tests for VectorStore (KB-QA)."""
from __future__ import annotations

import importlib

import pytest


def _vector_store_cls():
    try:
        return importlib.import_module("vectorstore").VectorStore
    except ImportError:
        pytest.skip("vectorstore module missing")


def _seed(store, embedding):
    """Canonical contract: store.add(chunks, embeddings)."""
    chunk = {"id": "seed", "text": "seed", "source": "t.txt"}
    emb = list(embedding)
    store.add(chunks=[chunk], embeddings=[emb])
    return emb


def test_empty_store_search_returns_empty_list(tmp_path):
    store = _vector_store_cls()(str(tmp_path / "empty.json"))
    assert store.search([1.0, 0.0], top_k=1) == []


def test_add_then_search_happy_path(tmp_path):
    store = _vector_store_cls()(str(tmp_path / "happy.json"))
    emb = _seed(store, [1.0, 0.0])
    results = store.search(emb, top_k=1)
    assert results
    assert len(results) >= 1


def test_contract_dimension_mismatch_requires_seeded_store(tmp_path):
    store = _vector_store_cls()(str(tmp_path / "dim.json"))
    emb = _seed(store, [1.0, 0.0])
    with pytest.raises(ValueError):
        store.search(list(emb) + [0.0], top_k=1)


def test_contract_persist_reload_sees_saved_chunks(tmp_path):
    path = str(tmp_path / "persist.json")
    store = _vector_store_cls()(path)
    emb = _seed(store, [1.0, 0.0])
    if hasattr(store, "save"):
        store.save()
    else:
        pytest.skip("No save()")
    reloaded = _vector_store_cls()(path)
    assert reloaded.search(emb, top_k=1)
'''

_TEMPLATE_AGENT = '''\
"""Contract tests for Agent ask / history window (KB-QA)."""
from __future__ import annotations

import importlib

import pytest


def _agent_module():
    return importlib.import_module("agent")


def _agent_cls():
    mod = _agent_module()
    cls = getattr(mod, "Agent", None) or getattr(mod, "QAAgent", None)
    if cls is None:
        pytest.skip("No Agent class")
    return cls


@pytest.fixture
def retrieval(monkeypatch):
    agent_mod = _agent_module()
    # Canonical retrieval only: tools.search_knowledge_base.
    state = {
        "result": {
            "retrieved_chunks": [
                {"text": "context about cats", "source": "notes.txt"}
            ],
            "matched_chunks": ["context about cats"],
            "source_documents": ["notes.txt"],
            "source_file_paths": ["notes.txt"],
            "relevance_scores": [0.95],
        },
        "calls": [],
    }

    def fake_search(query, top_k=3, **_kwargs):
        state["calls"].append(query)
        return dict(state["result"])

    if hasattr(agent_mod, "search_knowledge_base"):
        monkeypatch.setattr(agent_mod, "search_knowledge_base", fake_search, raising=False)
    try:
        monkeypatch.setattr("tools.search_knowledge_base", fake_search, raising=False)
    except Exception:
        pass
    try:
        # importlib avoids UNDECLARED_EXTERNAL_IMPORT on bare ``import tools``.
        tools_mod = importlib.import_module("tools")
        if hasattr(tools_mod, "search_knowledge_base"):
            monkeypatch.setattr(
                tools_mod, "search_knowledge_base", fake_search, raising=False
            )
    except Exception:
        pass
    return state


@pytest.fixture
def chat_double(monkeypatch):
    agent_mod = _agent_module()
    state = {"messages": [], "reply": "Cats are mammals [Source: notes.txt]."}

    def fake_chat(messages, **_kwargs):
        state["messages"].append([dict(m) for m in messages])
        return state["reply"]

    for name in ("chat", "llm_chat", "complete"):
        if hasattr(agent_mod, name):
            monkeypatch.setattr(agent_mod, name, fake_chat)
    try:
        monkeypatch.setattr("llm_client.chat", fake_chat, raising=False)
    except Exception:
        pass
    return state


def _make_agent(**kwargs):
    Agent = _agent_cls()
    try:
        return Agent(**kwargs)
    except TypeError:
        return Agent()


def _ask(agent, question):
    ask = getattr(agent, "ask", None) or getattr(agent, "answer_question", None)
    if ask is None:
        pytest.skip("Agent has no ask/answer_question")
    return ask(question)


def _history_user_texts(history):
    """Support both role/content messages and {user, assistant} pair dicts."""
    users = []
    for item in history:
        if not isinstance(item, dict):
            users.append(str(item))
            continue
        if "user" in item:
            users.append(str(item.get("user") or ""))
            continue
        role = str(item.get("role") or "").casefold()
        if role == "user":
            users.append(str(item.get("content") or item.get("text") or ""))
            continue
        content = item.get("content") or item.get("text")
        if content is not None and "assistant" not in item:
            users.append(str(content))
    return [u for u in users if u]


def test_contract_ask_returns_str_with_citation_or_refusal(retrieval, chat_double):
    agent = _make_agent()
    result = _ask(agent, "What are cats?")
    assert isinstance(result, str)
    low = result.casefold()
    assert (
        "[source:" in low
        or "[来源:" in result
        or "cannot answer" in low
        or "无法回答" in result
        or "refuse" in low
    )


def test_contract_ask_with_hits_must_cite_not_refuse(retrieval, chat_double):
    """When retrieval returns chunks, ask must cite — not emit the refusal phrase."""
    agent = _make_agent()
    result = _ask(agent, "What are cats?")
    assert isinstance(result, str)
    low = result.casefold()
    assert "无法回答" not in result
    assert "cannot answer" not in low
    assert "[source:" in low or "[来源:" in result


def test_history_window_keeps_most_recent_pairs(retrieval, chat_double):
    agent = None
    for kwargs in (
        {"history_turns": 2},
        {"max_history_turns": 2},
        {},
    ):
        try:
            agent = _make_agent(**kwargs)
            if kwargs or hasattr(agent, "history") or hasattr(agent, "max_history_turns"):
                break
        except TypeError:
            continue
    if agent is None:
        pytest.skip("Cannot construct Agent")
    if hasattr(agent, "max_history_turns"):
        agent.max_history_turns = 2
    elif hasattr(agent, "history_turns"):
        agent.history_turns = 2
    _ask(agent, "q1")
    _ask(agent, "q2")
    _ask(agent, "q3")
    history = getattr(agent, "history", None)
    if not isinstance(history, list) or not history:
        pytest.skip("Agent has no inspectable history list")
    users = _history_user_texts(history)
    # N=2 after q1..q3: window starts at q2 (pair store or message store).
    assert users, "history has no user turns to inspect"
    assert users[0] != "q1"
    assert users[0] in {"q2", "q3"}
    if all(isinstance(item, dict) and "user" in item for item in history):
        assert len(history) <= 2
'''

_TEMPLATE_TOOLS = '''\
"""Contract tests for KB tools / fake embeddings (KB-QA)."""
from __future__ import annotations

import importlib
import inspect

import pytest


def _path_arg_for_param(param, paths):
    ann = str(param.annotation)
    if param.name in {"path", "directory", "data_dir", "root"}:
        return paths[0]
    if "list" in ann.casefold() or "sequence" in ann.casefold() or "iterable" in ann.casefold():
        return list(paths)
    if ann in {"str", "string"} or ann.endswith("str") or "str |" in ann or "Path" in ann:
        return paths[0]
    if param.name in {"file_paths", "paths"}:
        return list(paths)
    return paths[0]


def _call_load_paths(fn, paths, *, chunk_size=64, overlap=0):
    params = inspect.signature(fn).parameters
    kwargs = {}
    names = [n for n in params if n != "self"]
    first = names[0] if names else ""
    args: list = []
    if first:
        args.append(_path_arg_for_param(params[first], paths))
    else:
        args.append(list(paths))
    if "chunk_size" in params:
        kwargs["chunk_size"] = chunk_size
    if "overlap" in params:
        kwargs["overlap"] = overlap
    elif "chunk_overlap" in params:
        kwargs["chunk_overlap"] = overlap
    try:
        return fn(*args, **kwargs)
    except TypeError:
        alt = paths[0] if isinstance(args[0], list) else list(paths)
        return fn(alt, **kwargs)


def _is_empty_load_result(result) -> bool:
    if result is None or result == [] or result == ():
        return True
    if isinstance(result, dict):
        total = result.get("total_chunks", result.get("chunk_count"))
        if total is not None:
            return int(total) == 0
        status = str(result.get("ingestion_status") or result.get("status") or "").casefold()
        return "success" in status and not result.get("chunks")
    try:
        return len(result) == 0
    except TypeError:
        return False


def test_empty_data_directory_load_returns_zero_chunks(tmp_path):
    empty = tmp_path / "empty_kb"
    empty.mkdir()
    for mod_name, attr in (
        ("tools", "ingest_local_documents"),
        ("tools", "load_local_documents"),
        ("document_loader", "load_and_chunk"),
        ("document_loader", "load_documents"),
    ):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        fn = getattr(mod, attr, None)
        if not callable(fn):
            continue
        try:
            result = _call_load_paths(fn, [str(empty)], chunk_size=64, overlap=0)
        except TypeError:
            continue
        assert _is_empty_load_result(result)
        return
    pytest.skip("No load helper found")


def test_fake_embedding_unknown_token_width_stable():
    try:
        tools = importlib.import_module("tools")
    except ImportError:
        pytest.skip("tools module missing")
    vocab = getattr(tools, "VOCAB", None) or getattr(tools, "_VOCAB", None)
    unknown = getattr(tools, "_UNKNOWN_INDEX", None)
    embed = (
        getattr(tools, "fake_embedding", None)
        or getattr(tools, "_fake_embedding", None)
        or getattr(tools, "embed", None)
    )
    if not callable(embed):
        pytest.skip("No fake_embedding surface")
    if not isinstance(vocab, (list, tuple)):
        # Still probe width stability without VOCAB.
        try:
            a = embed("knownish")
            b = embed("zzzz_unknown_token_xyz")
        except TypeError:
            a = embed(["knownish"])
            b = embed(["zzzz_unknown_token_xyz"])
        assert len(a) == len(b)
        return
    vectors = []
    for token in ("knownish", "zzzz_unknown_token_xyz"):
        try:
            vectors.append(embed(token))
        except TypeError:
            vectors.append(embed([token]))
    assert len(vectors) == 2
    assert len(vectors[0]) == len(vectors[1])
    if unknown is not None and unknown == len(vocab):
        assert len(vectors[0]) == len(vocab) + 1


def test_contract_persist_reload_sees_saved_chunks(tmp_path, monkeypatch):
    """Mini load→reload: new VectorStore on same path must see saved chunks."""
    try:
        vs_mod = importlib.import_module("vectorstore")
    except ImportError:
        pytest.skip("vectorstore missing")
    VectorStore = getattr(vs_mod, "VectorStore", None)
    if VectorStore is None:
        pytest.skip("No VectorStore")
    store_path = str(tmp_path / "persist_contract.json")
    try:
        config_mod = importlib.import_module("config")
        monkeypatch.setattr(
            config_mod, "VECTOR_STORE_PATH", store_path, raising=False
        )
        if hasattr(config_mod, "get_vector_store_path"):
            monkeypatch.setattr(
                config_mod, "get_vector_store_path", lambda: store_path, raising=False
            )
    except ImportError:
        pass
    chunk = {"id": "c1", "text": "cats are mammals", "source": "notes.txt"}
    emb = [1.0, 0.0]
    store = VectorStore(store_path)
    store.add(chunks=[chunk], embeddings=[emb])
    if hasattr(store, "save"):
        store.save()
    else:
        pytest.skip("No save()")
    reloaded = VectorStore(store_path)
    results = reloaded.search(emb, top_k=1)
    assert results, "reloaded store must see chunks saved by prior process"
'''

_PATH_TEMPLATES: dict[str, str] = {
    "tests/test_document_loader.py": _TEMPLATE_DOCUMENT_LOADER,
    "tests/test_vectorstore.py": _TEMPLATE_VECTORSTORE,
    "tests/test_agent.py": _TEMPLATE_AGENT,
    "tests/test_tools.py": _TEMPLATE_TOOLS,
}


def kb_qa_test_template_for_path(
    path: str | None,
    *,
    request: str | None = None,
) -> str | None:
    """Return a full contract test module for a KB-QA path, or None."""
    if not is_local_kb_qa_request(request):
        return None
    if not isinstance(path, str) or not path.strip():
        return None
    key = path.replace("\\", "/")
    name = PurePosixPath(key).name.casefold()
    for canonical, body in _PATH_TEMPLATES.items():
        if key.replace("\\", "/").casefold() == canonical.casefold():
            return body
        if PurePosixPath(canonical).name.casefold() == name:
            return body
    # Aliases: chunker / loader tests share document_loader contract.
    if name in {"test_chunker.py", "test_loader.py", "test_document_loader.py"}:
        return _PATH_TEMPLATES["tests/test_document_loader.py"]
    return None


def ensure_kb_qa_contract_test_stubs(content: str, *, path: str | None = None) -> str:
    """Append missing high-churn contract tests to generated test modules."""
    if not isinstance(content, str) or not content.strip():
        return content
    path_key = (path or "").replace("\\", "/").casefold()
    name = PurePosixPath(path_key).name
    if not (name.startswith("test_") or name.endswith("_test.py")):
        return content
    rewritten = content
    if "test_vectorstore" in path_key or name == "test_vectorstore.py":
        if "test_contract_dimension_mismatch_requires_seeded_store" not in rewritten:
            rewritten = rewritten.rstrip() + _VECTORSTORE_DIM_STUB
    if "test_agent" in path_key or name == "test_agent.py":
        if "test_contract_ask_returns_str_with_citation_or_refusal" not in rewritten:
            rewritten = rewritten.rstrip() + _AGENT_ASK_STR_STUB
        if "test_contract_ask_with_hits_must_cite_not_refuse" not in rewritten:
            rewritten = (
                rewritten.rstrip()
                + "\n"
                + _PATCH_RETRIEVAL_HELPER
                + '''

def test_contract_ask_with_hits_must_cite_not_refuse(monkeypatch):
    """When retrieval returns chunks, ask must cite — not refuse."""
    import importlib
    pytest = __import__("pytest")
    agent_mod = importlib.import_module("agent")
    Agent = getattr(agent_mod, "Agent", None) or getattr(agent_mod, "QAAgent", None)
    if Agent is None:
        pytest.skip("No Agent")

    _contract_patch_retrieval(
        monkeypatch,
        agent_mod,
        {
            "retrieved_chunks": [{"text": "ctx", "source": "doc.txt"}],
            "matched_chunks": ["ctx"],
            "source_documents": ["doc.txt"],
            "source_file_paths": ["doc.txt"],
            "relevance_scores": [0.99],
        },
    )

    def _fake_chat(_messages, **_kwargs):
        return "hello [Source: doc.txt]"

    for name in ("chat", "llm_chat", "complete"):
        if hasattr(agent_mod, name):
            monkeypatch.setattr(agent_mod, name, _fake_chat, raising=False)
    try:
        monkeypatch.setattr("llm_client.chat", _fake_chat, raising=False)
    except Exception:
        pass
    instance = Agent() if callable(Agent) else Agent
    ask = getattr(instance, "ask", None) or getattr(instance, "answer_question", None)
    if ask is None:
        pytest.skip("No ask")
    result = ask("what?")
    assert isinstance(result, str)
    low = result.casefold()
    assert "无法回答" not in result
    assert "cannot answer" not in low
    assert "[source:" in low or "[来源:" in result
'''
            )
    if "test_tools" in path_key or name == "test_tools.py":
        if "test_contract_persist_reload_sees_saved_chunks" not in rewritten:
            # Keep stub lean: only the persist probe, not the whole tools template.
            rewritten = (
                rewritten.rstrip()
                + "\n"
                + _SEED_STORE_HELPER
                + '''

def test_contract_persist_reload_sees_saved_chunks(tmp_path, monkeypatch):
    import importlib
    pytest = __import__("pytest")
    try:
        vs_mod = importlib.import_module("vectorstore")
    except ImportError:
        pytest.skip("vectorstore missing")
    VectorStore = getattr(vs_mod, "VectorStore", None)
    if VectorStore is None:
        pytest.skip("No VectorStore")
    store_path = str(tmp_path / "persist_contract.json")
    try:
        config_mod = importlib.import_module("config")
        monkeypatch.setattr(config_mod, "VECTOR_STORE_PATH", store_path, raising=False)
        if hasattr(config_mod, "get_vector_store_path"):
            monkeypatch.setattr(config_mod, "get_vector_store_path", lambda: store_path, raising=False)
    except ImportError:
        pass
    store = VectorStore(store_path)
    emb = _contract_seed_store(store, [1.0, 0.0])
    if not hasattr(store, "save"):
        pytest.skip("No save()")
    store.save()
    reloaded = VectorStore(store_path)
    assert reloaded.search(emb, top_k=1), "reloaded store must see saved chunks"
'''
            )
    return rewritten
