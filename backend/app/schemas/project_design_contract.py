"""Deterministic project-plan contracts for showcase shapes (local KB-QA).

Planner LLM wording for config/tools/vectorstore/CLI drifts every build. Pin the
implementation_requirements that acceptance and codegen both need: durable
vectorstore.save() after indexing, a dedicated embedding model separate from
chat (e39980), CLI ``interactive`` matching criterion #4 (7a3977), and pytest
in requirements when README documents the test suite.

Root control (vs post-codegen string heals): ensure a canonical file inventory
and overwrite ``kind=test`` requirements from the same interface surface so
implementation and unit tests share one contract.
"""
from __future__ import annotations

from typing import Any

from backend.app.schemas.kb_qa_canonical_contract import (
    CHUNK_ALIASES as KB_QA_CHUNK_ALIASES,
    CHUNK_TEXT_SIGNATURE as KB_QA_CANONICAL_CHUNK_TEXT_SIGNATURE,
    FLAT_SOURCE_BASENAMES as KB_QA_FLAT_SOURCE_BASENAMES,
    RETRIEVAL_ALIASES as KB_QA_RETRIEVAL_ALIASES,
    SEARCH_RESULT_KEYS as KB_QA_SEARCH_RESULT_KEYS,
    SEARCH_RESULT_KEYS_PHRASE as _SEARCH_RESULT_KEYS_PHRASE,
    SEARCH_SIGNATURE as KB_QA_CANONICAL_SEARCH_SIGNATURE,
    VECTORSTORE_ADD_SIGNATURE as KB_QA_CANONICAL_VECTORSTORE_ADD_SIGNATURE,
)


def _req_blob(requirements: list | tuple | None) -> str:
    parts: list[str] = []
    for item in requirements or ():
        if isinstance(item, str) and item.strip():
            parts.append(item)
    return "\n".join(parts)


def _ensure_requirement(requirements: list, needle_substrings: tuple[str, ...], text: str) -> bool:
    """Append text when no existing requirement covers the needles. Return changed."""
    blob = _req_blob(requirements).casefold()
    if any(token.casefold() in blob for token in needle_substrings):
        return False
    if len(requirements) >= 30:
        # Prefer replacing a weak trailing line over overflowing the schema.
        requirements[-1] = text
        return True
    requirements.append(text)
    return True


_VECTORSTORE_DIM_MISMATCH_REQUIREMENT = (
    "When the store already holds vectors, search/cosine with a different "
    "embedding width must raise ValueError (empty store may return []). "
    "Do not return [] for dimension mismatch on a non-empty store."
)


def _is_contradictory_dim_mismatch_requirement(text: str) -> bool:
    """True when a requirement says dim-mismatch should return [] / no exception."""
    blob = text.casefold()
    if "dimension" not in blob and "mismatched" not in blob and "width" not in blob:
        return False
    # Empty-store [] is fine and must not be stripped.
    if "empty" in blob and ("[]" in blob or "empty list" in blob or "return []" in blob):
        if "mismatch" not in blob and "dimension" not in blob:
            return False
        # "empty store may return []" style — keep.
        if "empty store" in blob or "when empty" in blob or "store is empty" in blob:
            return False
    says_no_raise = any(
        token in blob
        for token in (
            "no exception",
            "without rais",
            "do not raise",
            "don't raise",
            "return an empty list",
            "return empty list",
            "return []",
            "returns []",
            "returns an empty",
        )
    )
    if not says_no_raise:
        return False
    # Dimension-mismatch + soft failure = contradicts ValueError contract.
    return any(
        token in blob
        for token in ("dimension", "mismatched", "mismatch", "different width", "wrong size")
    )


_AGENT_ASK_RETURNS_STR = (
    "ask(question: str, ...) -> str: return answer text with citation markers "
    "([Source: ...]/ [来源: ...]) or an explicit refusal phrase. CLI prints the "
    "string directly — do not return a dict/answer object from ask."
)


def _is_contradictory_agent_dict_return(text: str) -> bool:
    """True when a requirement says ask/answer returns a dict/object shape."""
    blob = text.casefold()
    if "dict" not in blob and "answer object" not in blob and "answer_dict" not in blob:
        return False
    return any(
        token in blob
        for token in (
            "ask(",
            "answer_question",
            "answer dict",
            "dict shape",
            "return dict",
            "returns dict",
            "-> dict",
            "citation",
            "refusal",
        )
    )


def _pin_agent_ask_returns_str(requirements: list[str]) -> bool:
    """Force Agent.ask -> str so CLI and tests agree (fd416ada)."""
    before = list(requirements)
    kept = [item for item in requirements if not _is_contradictory_agent_dict_return(item)]
    # Drop prior str-ask pins so exactly one canonical line remains.
    final: list[str] = []
    for item in kept:
        blob = item.casefold()
        if "-> str" in blob and ("ask(" in blob or "ask " in blob):
            continue
        if "cli prints the string" in blob:
            continue
        final.append(item)
    final.append(_AGENT_ASK_RETURNS_STR)
    requirements[:] = final[:30]
    return before != requirements


_OVERLAP_CLAMP_REQUIREMENT = (
    "When chunking, never hard-fail when overlap >= chunk_size: clamp "
    "effective_overlap = min(configured_overlap, max(0, chunk_size - 1)) before "
    "splitting. Do not raise ValueError solely because overlap is too large."
)

_EMPTY_DIR_REQUIREMENT = (
    "Empty directories with no supported documents return [] "
    "(do not raise FileNotFoundError for missing documents)."
)

_WRITABLE_STORE_PATH_REQUIREMENT = (
    "Default VECTOR_STORE_PATH / store file to a writable absolute path under /tmp "
    "(e.g. /tmp/agentforge_vector_store.json) for local runs. Never default to "
    "project-relative vector_store.json — acceptance sandboxes mount the workspace "
    "read-only. Acceptance harness injects VECTOR_STORE_PATH=/scratch/... so "
    "load→ask steps share the case volume; honor VECTOR_STORE_PATH / "
    "VECTOR_STORE_FILE / AGENT_VECTOR_STORE_PATH from env. load and "
    "ask/interactive MUST share the same resolved path."
)

_CROSS_PROCESS_PERSIST_REQUIREMENT = (
    "Cross-process CLI contract: after indexing (add/add_chunks) in load/ingest, "
    "call store.save() before returning. VectorStore.__init__ (or explicit load) "
    "MUST reload chunks/embeddings from that same store file when it exists. "
    "search_knowledge_base / ask MUST open the store via the same "
    "get_vector_store_path()/VECTOR_STORE_PATH — never keep an in-memory-only "
    "index that a later ask process cannot see."
)

_TOOLS_SAVE_AFTER_INDEX_REQUIREMENT = (
    "In load_local_document(s) / ingest helpers: after add/add_chunks, always call "
    "store.save() (or vectorstore.save) before returning success so a subsequent "
    "ask process can reload the index."
)

_SEARCH_RELOAD_STORE_REQUIREMENT = (
    "search_knowledge_base must construct VectorStore from "
    "config.get_vector_store_path() / VECTOR_STORE_PATH (same path as load) so "
    "each CLI process reloads persisted chunks; do not search a fresh empty store."
)

_REFUSAL_WHEN_EMPTY_REQUIREMENT = (
    "Refuse (explicit refusal phrase containing 无法回答 or cannot answer) ONLY when "
    "there are no usable chunks AFTER applying RELEVANCE_THRESHOLD to retrieval "
    "scores (or when search returns an empty list). Do NOT call the chat/LLM API "
    "on the refusal path. If one or more chunks remain above the threshold, ask "
    "MUST answer (never refuse) and MUST include citation markers "
    "([Source: …] and/or [来源: …])."
)

_CITATION_POSTPROCESS_REQUIREMENT = (
    "Citation is owned by retrieval, not by free-form LLM text: after chat returns, "
    "if usable chunks/sources exist and the answer string lacks [Source: …] and "
    "[来源: …], append a citation built from the retrieved source leaf "
    "(basename of source_documents / chunk['source'], e.g. '[来源: sample.txt]' "
    "or '[Source: sample.txt]'). Never print only the raw user question as the answer."
)

_THRESHOLD_FILTER_BEFORE_LLM_REQUIREMENT = (
    "Before treating retrieval as usable, filter chunks by RELEVANCE_THRESHOLD "
    "(compare relevance_scores / chunk score fields). Below-threshold-only hits "
    "count as empty → refuse without calling chat. This keeps unrelated asks from "
    "reaching the model just because top_k always returns something."
)

_RELEVANCE_THRESHOLD_REQUIREMENT = (
    "Default RELEVANCE_THRESHOLD must be modest (recommended <= 0.35, e.g. 0.25). "
    "Do not default to a high gate (>= 0.5) that makes freshly indexed fixture docs "
    "look empty and force refusal in acceptance ask/interactive."
)

_HOST_SCHEME_REQUIREMENT = (
    "Normalize OLLAMA_HOST / BASE_URL: if the value has no http:// or https:// "
    "scheme, prepend http:// before building chat/embeddings endpoints "
    "(bare '127.0.0.1:11434' must become 'http://127.0.0.1:11434')."
)

_CITATION_FORMAT_REQUIREMENT = (
    "Citation markers in answers may use [Source: <leaf-or-path>] or "
    "[来源: <leaf-or-path>] (or both). Acceptance treats either form as valid; "
    "do not invent a third incompatible citation syntax."
)

# --- Single public API surface (no dual shapes) ---------------------------------
# Owned by kb_qa_canonical_contract — re-exported here for existing call sites.
# Tests, codegen, and heals all target these signatures only. Do not invent
# embeddings-first add(...) or knowledge_retrieval as the primary retrieval API.
# source must be optional: contract overlap tests call chunk_text(text, chunk_size=...,
# overlap=...) without a source positional (cb3faf9a).
# LLM-invented names that must not be the sole public surface. Heal renames the
# first match to the canonical symbol; validate hard-rejects unbridged leftovers.

_VECTORSTORE_ADD_API_REQUIREMENT = (
    "Public write API is exactly add(self, chunks, embeddings) -> None: "
    "first argument is the chunk list, second is the embedding list "
    "(same length). Do NOT use add(embeddings, chunks) or embeddings-first "
    "positional order. Prefer add(...) over inventing add_chunks as the only "
    "write path; if add_chunks exists it must also be (chunks, embeddings)."
)

_SEARCH_API_REQUIREMENT = (
    "Public retrieval API is exactly search_knowledge_base(query, top_k=3) -> dict "
    f"with exactly these keys: {_SEARCH_RESULT_KEYS_PHRASE}. "
    "Do NOT invent knowledge_retrieval / retrieve as the sole public entrypoint; "
    "agent and tests call search_knowledge_base only. Do not describe an alternate "
    "key set (e.g. only matched_chunks, or only retrieved_chunks)."
)

_SEARCH_INTERFACE_DESCRIPTION = (
    f"Reload VECTOR_STORE_PATH and return dict with exactly: {_SEARCH_RESULT_KEYS_PHRASE}."
)

_CHUNK_TEXT_RETURN_DICTS_REQUIREMENT = (
    "chunk_text returns list[dict] with keys text and source (optional id/chunk_index) "
    "— do not return bare str items. VectorStore.add and citation paths need source "
    "metadata on each chunk dict."
)

_AGENT_USES_SEARCH_API_REQUIREMENT = (
    "ask/run MUST call tools.search_knowledge_base (import or attribute). "
    "Do not call knowledge_retrieval / tools.retrieve as the primary retrieval path."
)

_AGENT_CONSUMES_SEARCH_KEYS_REQUIREMENT = (
    "When reading search_knowledge_base results, expect the canonical dict keys "
    f"({', '.join(KB_QA_SEARCH_RESULT_KEYS)}). Prefer retrieved_chunks (dicts with "
    "text/source) for citation leaves; matched_chunks may mirror texts. Do not "
    "assume a different exclusive key set."
)


def _strip_and_pin(
    requirements: list[str],
    *,
    drop_if,
    canonical: str,
    drop_prior_if=None,
) -> bool:
    """Remove matching lines and append one canonical requirement."""
    before = list(requirements)
    kept = [item for item in requirements if not drop_if(item)]
    final: list[str] = []
    for item in kept:
        if drop_prior_if is not None and drop_prior_if(item):
            continue
        final.append(item)
    final.append(canonical)
    requirements[:] = final[:30]
    return before != requirements


def _pin_overlap_clamp_behavior(requirements: list[str]) -> bool:
    def drop(text: str) -> bool:
        blob = text.casefold()
        if "overlap" not in blob:
            return False
        return any(
            token in blob
            for token in (
                "raise valueerror",
                "must be smaller",
                "overlap >= chunk_size",
                "overlap must be <",
                "hard-fail",
                "hard fail",
            )
        ) and "clamp" not in blob and "min(" not in blob

    def prior(text: str) -> bool:
        blob = text.casefold()
        return "clamp" in blob and "overlap" in blob and "chunk_size" in blob

    return _strip_and_pin(
        requirements,
        drop_if=drop,
        canonical=_OVERLAP_CLAMP_REQUIREMENT,
        drop_prior_if=prior,
    )


def _pin_empty_directory_behavior(requirements: list[str]) -> bool:
    def drop(text: str) -> bool:
        blob = text.casefold()
        if "empty" not in blob and "no supported" not in blob:
            return False
        return "filenotfounderror" in blob or (
            "raise" in blob and ("document" in blob or "empty" in blob)
        )

    def prior(text: str) -> bool:
        blob = text.casefold()
        return "return []" in blob and ("empty" in blob or "no supported" in blob)

    return _strip_and_pin(
        requirements,
        drop_if=drop,
        canonical=_EMPTY_DIR_REQUIREMENT,
        drop_prior_if=prior,
    )


_HISTORY_WINDOW_REQUIREMENT = (
    "If max_history_turns / history_turns = N>0, keep only the most recent N "
    "user+assistant pairs both in stored history and in messages sent to chat. "
    "After three asks with N=2, stored history starts at q2 (not q1). "
    "N=1 must retain the latest user question, not an earlier one. "
    "Do not keep the full unbounded history in outbound chat messages."
)

_SLIDING_WINDOW_REQUIREMENT = (
    "chunk_text must use a character-level sliding window with "
    "step = chunk_size - effective_overlap (no paragraph-boundary / sentence-boundary "
    "heuristics that change window counts or shorten mid-stream chunks)."
)

_CHUNK_TEXT_SOURCE_DEFAULT_REQUIREMENT = (
    "If chunk_text attaches per-chunk source metadata, declare "
    "source: str = \"\" (optional with empty default) after text — never require a "
    "positional source with no default. Contract tests call "
    "chunk_text(text, chunk_size=..., overlap=...) for overlap clamping."
)

_CHUNKER_TEST_REQUIREMENTS: list[str] = [
    (
        "Assert character-level sliding windows: len(chunk) <= chunk_size for every "
        "chunk (final window may be shorter). Do NOT require all(len==chunk_size). "
        "Do NOT hard-code brittle counts like len(chunks) == 3 with chunk_size=10; "
        "prefer a formula (e.g. len(text) - chunk_size + 1 for step=1) or "
        "len(chunks) >= 1 with max-length checks."
    ),
    (
        "Non-string chunk_text inputs may return [] or raise "
        "TypeError/ValueError — accept either; do not require only TypeError."
    ),
    (
        "Assert chunk overlap is clamped: overlap >= chunk_size must NOT raise; "
        "effective_overlap = min(configured_overlap, max(0, chunk_size - 1))."
    ),
]


def _pin_history_window_behavior(requirements: list[str]) -> bool:
    def drop(text: str) -> bool:
        blob = text.casefold()
        if "history" not in blob:
            return False
        # Contradicts bounded window: keep everything / never trim.
        return any(
            token in blob
            for token in (
                "keep all history",
                "retain full history",
                "never trim",
                "do not trim",
                "unlimited history",
                "append only without trim",
                "no history limit",
            )
        )

    def prior(text: str) -> bool:
        blob = text.casefold()
        return (
            ("max_history" in blob or "history_turns" in blob or "trim" in blob)
            and "history" in blob
            and ("recent" in blob or "window" in blob or "n=1" in blob or "n>0" in blob)
        )

    return _strip_and_pin(
        requirements,
        drop_if=drop,
        canonical=_HISTORY_WINDOW_REQUIREMENT,
        drop_prior_if=prior,
    )


def _pin_sliding_window_behavior(requirements: list[str]) -> bool:
    """Force character-level sliding; drop paragraph/sentence boundary plans."""

    def drop(text: str) -> bool:
        blob = text.casefold()
        if "chunk" not in blob and "split" not in blob and "window" not in blob:
            return False
        return any(
            token in blob
            for token in (
                "paragraph-boundary",
                "paragraph boundary",
                "paragraph-aware",
                "paragraph aware",
                "sentence-boundary",
                "sentence boundary",
                "split on paragraph",
                "split by paragraph",
                "prefer paragraph",
                "respect paragraph",
            )
        )

    def prior(text: str) -> bool:
        blob = text.casefold()
        return (
            "sliding" in blob
            and ("character" in blob or "step" in blob or "stride" in blob)
            and "chunk" in blob
        )

    return _strip_and_pin(
        requirements,
        drop_if=drop,
        canonical=_SLIDING_WINDOW_REQUIREMENT,
        drop_prior_if=prior,
    )


def _pin_chunk_text_return_dicts(requirements: list[str]) -> bool:
    """Drop list[str] / 'chunk strings' claims that fight list[dict] signature (c5538)."""

    def drop(text: str) -> bool:
        blob = text.casefold()
        if "chunk_text" not in blob and "chunk" not in blob:
            return False
        return any(
            token in blob
            for token in (
                "list of chunk strings",
                "list of strings",
                "return list[str]",
                "returns list[str]",
                "-> list[str]",
                "bare strings",
                "chunk strings",
            )
        )

    def prior(text: str) -> bool:
        blob = text.casefold()
        return "list[dict]" in blob and "source" in blob and (
            "chunk_text" in blob or "chunk" in blob
        )

    return _strip_and_pin(
        requirements,
        drop_if=drop,
        canonical=_CHUNK_TEXT_RETURN_DICTS_REQUIREMENT,
        drop_prior_if=prior,
    )


def _pin_chunk_text_source_default(requirements: list[str]) -> bool:
    """Prefer optional source=\"\" so contract overlap tests can call text-only."""

    def prior(text: str) -> bool:
        blob = text.casefold()
        return "chunk_text" in blob and "source" in blob and (
            "default" in blob or '""' in text or "optional" in blob
        )

    return _strip_and_pin(
        requirements,
        drop_if=lambda _text: False,
        canonical=_CHUNK_TEXT_SOURCE_DEFAULT_REQUIREMENT,
        drop_prior_if=prior,
    )


def _pin_chunk_text_interfaces(file: dict[str, Any]) -> bool:
    """Force planned chunk_text signature to optional source=\"\" (cb3faf9a).

    Drop invented chunk aliases (split_text / create_chunks / …) so the plan
    only exports the canonical public symbol.
    """
    interfaces = file.get("interfaces")
    if not isinstance(interfaces, list):
        interfaces = []
    before = [dict(item) if isinstance(item, dict) else item for item in interfaces]
    kept: list = []
    found = False
    alias_names = {name.casefold() for name in KB_QA_CHUNK_ALIASES}
    for item in interfaces:
        if not isinstance(item, dict):
            kept.append(item)
            continue
        name_cf = str(item.get("name") or "").casefold().rsplit(".", 1)[-1]
        signature_cf = str(item.get("signature") or "").casefold()
        blob = f"{name_cf} {signature_cf}"
        # Drop invented aliases (name or def <alias>() signature).
        if name_cf in alias_names or any(
            f"def {alias}(" in signature_cf for alias in alias_names
        ):
            continue
        if "chunk_text" in blob or name_cf == "chunk_text":
            kept.append(
                {
                    "name": "chunk_text",
                    "signature": KB_QA_CANONICAL_CHUNK_TEXT_SIGNATURE,
                    "description": (
                        str(item.get("description") or "").strip()
                        or "Split text into overlapping character-level chunks "
                        "with optional source metadata."
                    ),
                }
            )
            found = True
            continue
        kept.append(item)
    if not found:
        kept.append(
            {
                "name": "chunk_text",
                "signature": KB_QA_CANONICAL_CHUNK_TEXT_SIGNATURE,
                "description": (
                    "Split text into overlapping character-level chunks "
                    "with optional source metadata."
                ),
            }
        )
    file["interfaces"] = kept
    return before != kept


def _pin_agent_ask_interfaces(file: dict[str, Any]) -> bool:
    """Force planned Agent.ask / answer interfaces to return str (fd416ada)."""
    interfaces = file.get("interfaces")
    changed = False
    if not isinstance(interfaces, list):
        interfaces = []
        file["interfaces"] = interfaces
        changed = True
    for item in interfaces:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").casefold()
        signature = str(item.get("signature") or "")
        if not any(token in name for token in ("ask", "answer_question", "answer")):
            # Also match signatures that define ask without name hint.
            if "ask(" not in signature.casefold() and "answer_question(" not in signature.casefold():
                continue
        sig_cf = signature.casefold()
        if "-> dict" in sig_cf or "->dict" in sig_cf:
            signature = (
                signature.replace("-> dict", "-> str")
                .replace("->dict", "-> str")
                .replace("-> Dict", "-> str")
            )
            item["signature"] = signature
            changed = True
            sig_cf = signature.casefold()
        if "ask(" in sig_cf and "-> str" not in sig_cf and "->" not in sig_cf:
            signature = signature.rstrip() + " -> str"
            item["signature"] = signature
            changed = True
        desc = str(item.get("description") or "")
        if "dict" in desc.casefold() and (
            "answer" in desc.casefold() or "return" in desc.casefold()
        ):
            item["description"] = (
                "Return answer text as str with citation markers or an explicit "
                "refusal phrase (CLI prints the string)."
            )
            changed = True
    # Ensure at least one ask interface exists when none planned.
    has_ask = any(
        isinstance(item, dict)
        and (
            "ask" in str(item.get("name") or "").casefold()
            or "ask(" in str(item.get("signature") or "").casefold()
        )
        for item in interfaces
    )
    if not has_ask and len(interfaces) < 30:
        interfaces.append(
            {
                "name": "Agent.ask",
                "signature": "def ask(self, question: str) -> str",
                "description": (
                    "Return answer text as str with citation markers or refusal; "
                    "CLI prints the string directly."
                ),
            }
        )
        changed = True
    if changed:
        file["interfaces"] = interfaces
    return changed


def _pin_vectorstore_add_interfaces(file: dict[str, Any]) -> bool:
    """Force planned VectorStore.add to chunks-then-embeddings (single shape)."""
    interfaces = file.get("interfaces")
    if not isinstance(interfaces, list):
        interfaces = []
    before = [dict(item) if isinstance(item, dict) else item for item in interfaces]
    kept: list = []
    for item in interfaces:
        if not isinstance(item, dict):
            kept.append(item)
            continue
        blob = f"{item.get('name') or ''} {item.get('signature') or ''}".casefold()
        if "add_chunks" in blob:
            continue
        if "add(" in blob and (
            "chunk" in blob or "embedding" in blob or "vectorstore.add" in blob
        ):
            continue
        if str(item.get("name") or "").casefold() in {"add", "vectorstore.add"}:
            continue
        kept.append(item)
    kept.append(
        {
            "name": "VectorStore.add",
            "signature": KB_QA_CANONICAL_VECTORSTORE_ADD_SIGNATURE,
            "description": (
                "Index chunk dicts with matching embedding vectors; "
                "chunks first, embeddings second."
            ),
        }
    )
    file["interfaces"] = kept
    return before != kept


def _pin_tools_search_interfaces(file: dict[str, Any]) -> bool:
    """Force planned retrieval API to search_knowledge_base only."""
    interfaces = file.get("interfaces")
    if not isinstance(interfaces, list):
        interfaces = []
    before = [dict(item) if isinstance(item, dict) else item for item in interfaces]
    kept: list = []
    alias_tokens = tuple(
        name.casefold() for name in KB_QA_RETRIEVAL_ALIASES
    ) + (
        "search_knowledge_base",
        "def retrieve(",
        "tools.retrieve",
        "search_knowledge(",
    )
    for item in interfaces:
        if not isinstance(item, dict):
            kept.append(item)
            continue
        blob = f"{item.get('name') or ''} {item.get('signature') or ''}".casefold()
        if any(token in blob for token in alias_tokens):
            continue
        kept.append(item)
    kept.append(
        {
            "name": "search_knowledge_base",
            "signature": KB_QA_CANONICAL_SEARCH_SIGNATURE,
            "description": _SEARCH_INTERFACE_DESCRIPTION,
        }
    )
    file["interfaces"] = kept
    return before != kept


def _pin_vectorstore_add_api(requirements: list[str]) -> bool:
    def drop(text: str) -> bool:
        blob = text.casefold()
        if "add(" not in blob and "add_chunks" not in blob:
            return False
        return any(
            token in blob
            for token in (
                "embeddings, chunks",
                "embeddings first",
                "add(embeddings",
                "vectors then chunks",
            )
        )

    def prior(text: str) -> bool:
        blob = text.casefold()
        return "public write api is exactly add" in blob or (
            "add(self, chunks" in blob and "embeddings" in blob
        )

    return _strip_and_pin(
        requirements,
        drop_if=drop,
        canonical=_VECTORSTORE_ADD_API_REQUIREMENT,
        drop_prior_if=prior,
    )


def _pin_tools_search_api(requirements: list[str]) -> bool:
    def drop(text: str) -> bool:
        blob = text.casefold()
        if "knowledge_retrieval" in blob or "def retrieve" in blob:
            return True
        if "or equivalent" in blob and "search" in blob:
            return True
        # Drop alternate/partial key-set claims so only the canonical line remains.
        mentions_result_keys = any(
            token in blob
            for token in (
                "matched_chunks",
                "retrieved_chunks",
                "relevance_scores",
                "source_documents",
                "source_file_paths",
                "keys such as",
                "exactly matched",
                "return dict with",
            )
        )
        if mentions_result_keys and (
            "search_knowledge_base" in blob
            or "return" in blob
            or "dict with" in blob
            or "keys such as" in blob
            or "exactly" in blob
        ):
            return True
        if "public retrieval api is exactly search_knowledge_base" in blob:
            return True
        return False

    def prior(text: str) -> bool:
        blob = text.casefold()
        return "public retrieval api is exactly search_knowledge_base" in blob

    return _strip_and_pin(
        requirements,
        drop_if=drop,
        canonical=_SEARCH_API_REQUIREMENT,
        drop_prior_if=prior,
    )


def _pin_agent_consumes_search_keys(requirements: list[str]) -> bool:
    """Drop exclusive matched_chunks-only / retrieved_chunks-only consumption claims."""

    def drop(text: str) -> bool:
        blob = text.casefold()
        if "matched_chunks" not in blob and "retrieved_chunks" not in blob:
            return False
        if "canonical dict keys" in blob:
            return False
        return any(
            token in blob
            for token in (
                "only matched_chunks",
                "only retrieved_chunks",
                "exactly matched_chunks",
                "keys such as",
                "output_requirements",
                "must use matched_chunks",
                "must use retrieved_chunks",
            )
        ) or (
            ("return" in blob or "read" in blob or "expect" in blob or "consume" in blob)
            and "canonical dict keys" not in blob
        )

    def prior(text: str) -> bool:
        return "canonical dict keys" in text.casefold()

    return _strip_and_pin(
        requirements,
        drop_if=drop,
        canonical=_AGENT_CONSUMES_SEARCH_KEYS_REQUIREMENT,
        drop_prior_if=prior,
    )


def _pin_agent_uses_search_api(requirements: list[str]) -> bool:
    def drop(text: str) -> bool:
        blob = text.casefold()
        return (
            "knowledge_retrieval" in blob
            or ("or equivalent" in blob and "search_knowledge_base" in blob)
            or ("ask/run must answer via search_knowledge_base" in blob)
        )

    def prior(text: str) -> bool:
        blob = text.casefold()
        return "must call tools.search_knowledge_base" in blob

    return _strip_and_pin(
        requirements,
        drop_if=drop,
        canonical=_AGENT_USES_SEARCH_API_REQUIREMENT,
        drop_prior_if=prior,
    )


def _pin_writable_vector_store_path(requirements: list[str]) -> bool:
    def drop(text: str) -> bool:
        blob = text.casefold()
        if "vector_store.json" not in blob and "store_path" not in blob and "vector store" not in blob:
            return False
        # Relative / cwd defaults contradict /tmp contract.
        return (
            "vector_store.json" in blob
            and "/tmp" not in blob
            and "scratch" not in blob
        ) or ("default" in blob and "vector_store.json" in blob and "/tmp" not in blob)

    def prior(text: str) -> bool:
        blob = text.casefold()
        return "/tmp" in blob and ("vector_store" in blob or "store_path" in blob or "vector store" in blob)

    return _strip_and_pin(
        requirements,
        drop_if=drop,
        canonical=_WRITABLE_STORE_PATH_REQUIREMENT,
        drop_prior_if=prior,
    )


def _pin_cross_process_persist(requirements: list[str]) -> bool:
    def drop(text: str) -> bool:
        blob = text.casefold()
        # Contradicts disk persistence across CLI processes.
        return any(
            token in blob
            for token in (
                "in-memory only",
                "in memory only",
                "no need to persist",
                "do not persist",
                "skip save",
                "memory-only index",
                "keep store only in memory",
            )
        )

    def prior(text: str) -> bool:
        blob = text.casefold()
        return (
            ("save" in blob or "persist" in blob)
            and ("cross-process" in blob or "across cli" in blob or "ask process" in blob
                 or "later ask" in blob or "survives process" in blob)
        )

    return _strip_and_pin(
        requirements,
        drop_if=drop,
        canonical=_CROSS_PROCESS_PERSIST_REQUIREMENT,
        drop_prior_if=prior,
    )


def _pin_tools_save_after_index(requirements: list[str]) -> bool:
    def drop(text: str) -> bool:
        blob = text.casefold()
        return ("save" in blob or "persist" in blob) and any(
            token in blob for token in ("optional", "not required", "skip save", "no save")
        )

    def prior(text: str) -> bool:
        blob = text.casefold()
        return ".save" in blob and ("add" in blob or "index" in blob or "load" in blob)

    return _strip_and_pin(
        requirements,
        drop_if=drop,
        canonical=_TOOLS_SAVE_AFTER_INDEX_REQUIREMENT,
        drop_prior_if=prior,
    )


def _pin_search_reloads_store(requirements: list[str]) -> bool:
    def drop(text: str) -> bool:
        blob = text.casefold()
        return "search" in blob and any(
            token in blob
            for token in ("in-memory cache only", "reuse process memory", "do not reload")
        )

    def prior(text: str) -> bool:
        blob = text.casefold()
        return "search" in blob and (
            "get_vector_store_path" in blob or "vector_store_path" in blob or "reload" in blob
        )

    return _strip_and_pin(
        requirements,
        drop_if=drop,
        canonical=_SEARCH_RELOAD_STORE_REQUIREMENT,
        drop_prior_if=prior,
    )


def _pin_refusal_only_when_empty(requirements: list[str]) -> bool:
    def drop(text: str) -> bool:
        blob = text.casefold()
        return any(
            token in blob
            for token in (
                "always refuse",
                "refuse even when",
                "refuse when chunks exist",
                "must refuse if score",
            )
        ) and "only when" not in blob

    def prior(text: str) -> bool:
        blob = text.casefold()
        return "refus" in blob and (
            "only when" in blob
            or "no usable" in blob
            or "empty" in blob
            or "relevance_threshold" in blob
            or "do not call the chat" in blob
        )

    return _strip_and_pin(
        requirements,
        drop_if=drop,
        canonical=_REFUSAL_WHEN_EMPTY_REQUIREMENT,
        drop_prior_if=prior,
    )


def _pin_citation_postprocess(requirements: list[str]) -> bool:
    def drop(text: str) -> bool:
        blob = text.casefold()
        return "citation" in blob and any(
            token in blob
            for token in ("trust the llm", "model must invent", "no post-process")
        )

    def prior(text: str) -> bool:
        blob = text.casefold()
        return "citation is owned by retrieval" in blob or (
            "append a citation" in blob and "source leaf" in blob
        )

    return _strip_and_pin(
        requirements,
        drop_if=drop,
        canonical=_CITATION_POSTPROCESS_REQUIREMENT,
        drop_prior_if=prior,
    )


def _pin_threshold_filter_before_llm(requirements: list[str]) -> bool:
    def drop(text: str) -> bool:
        blob = text.casefold()
        return "top_k" in blob and "ignore" in blob and "threshold" in blob

    def prior(text: str) -> bool:
        blob = text.casefold()
        return "filter chunks by relevance_threshold" in blob or (
            "below-threshold" in blob and "refuse without calling chat" in blob
        )

    return _strip_and_pin(
        requirements,
        drop_if=drop,
        canonical=_THRESHOLD_FILTER_BEFORE_LLM_REQUIREMENT,
        drop_prior_if=prior,
    )


def _pin_relevance_threshold(requirements: list[str]) -> bool:
    def drop(text: str) -> bool:
        blob = text.casefold()
        if "threshold" not in blob and "relevance" not in blob:
            return False
        return any(
            token in blob
            for token in ("0.5", "0.6", "0.7", "0.8", "0.9", ">= 0.5", "at least 0.5")
        ) and "<= 0.35" not in blob and "0.25" not in blob

    def prior(text: str) -> bool:
        blob = text.casefold()
        return "relevance_threshold" in blob or (
            "threshold" in blob and ("0.25" in blob or "0.35" in blob or "modest" in blob)
        )

    return _strip_and_pin(
        requirements,
        drop_if=drop,
        canonical=_RELEVANCE_THRESHOLD_REQUIREMENT,
        drop_prior_if=prior,
    )


def _pin_host_scheme(requirements: list[str]) -> bool:
    def drop(text: str) -> bool:
        blob = text.casefold()
        return ("ollama_host" in blob or "base_url" in blob) and any(
            token in blob
            for token in ("without scheme", "bare host", "no http", "do not prepend")
        )

    def prior(text: str) -> bool:
        blob = text.casefold()
        return ("http://" in blob or "scheme" in blob) and (
            "ollama_host" in blob or "base_url" in blob
        )

    return _strip_and_pin(
        requirements,
        drop_if=drop,
        canonical=_HOST_SCHEME_REQUIREMENT,
        drop_prior_if=prior,
    )


def _pin_citation_format(requirements: list[str]) -> bool:
    def drop(text: str) -> bool:
        blob = text.casefold()
        return "citation" in blob and any(
            token in blob
            for token in ("only (path)", "must use xml", "forbid [source", "forbid [来源")
        )

    def prior(text: str) -> bool:
        blob = text.casefold()
        # Only replace prior *format* pins — do not strip ask→str / refusal lines
        # that merely mention [Source:]/[来源:] as answer content.
        return (
            "citation markers in answers may use" in blob
            or "incompatible citation syntax" in blob
            or ("either form as valid" in blob and "citation" in blob)
        )

    return _strip_and_pin(
        requirements,
        drop_if=drop,
        canonical=_CITATION_FORMAT_REQUIREMENT,
        drop_prior_if=prior,
    )


def _pin_vectorstore_dimension_mismatch_behavior(requirements: list[str]) -> bool:
    """Force one dim-mismatch policy: non-empty store -> ValueError (27004c).

    LLM often writes 'return [] on dimension mismatch' while test contracts require
    ValueError after seeding. Soft-append cannot fix that — strip contradictions.
    """
    kept: list[str] = []
    removed = False
    for item in requirements:
        if _is_contradictory_dim_mismatch_requirement(item):
            removed = True
            continue
        kept.append(item)
    # Drop prior ValueError dim lines so we land exactly one canonical sentence.
    canonical_needles = ("raise valueerror", "different embedding width", "different-width")
    final: list[str] = []
    had_canonical = False
    for item in kept:
        blob = item.casefold()
        if "dimension" in blob and any(n in blob for n in canonical_needles):
            had_canonical = True
            continue
        final.append(item)
    before = list(requirements)
    final.append(_VECTORSTORE_DIM_MISMATCH_REQUIREMENT)
    requirements[:] = final[:30]
    return before != requirements


def _is_entrypoint_path(path: str, entrypoint: str) -> bool:
    if not path:
        return False
    if path == entrypoint or path.endswith("/" + entrypoint):
        return True
    return path == "main.py" or path.endswith("/main.py")


def _path_key(path: str) -> str:
    return str(path or "").replace("\\", "/").casefold()


def _ensure_pytest_dependency(response: dict[str, Any]) -> None:
    """Declare pytest in the plan dependencies list when missing."""
    dependencies = response.get("dependencies")
    if not isinstance(dependencies, list):
        response["dependencies"] = []
        dependencies = response["dependencies"]
    for item in dependencies:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip().casefold().replace("_", "-")
        if name == "pytest":
            return
    dependencies.append(
        {
            "name": "pytest",
            "version_constraint": ">=7.0",
            "purpose": "Run the engineering test suite documented in README.",
        }
    )


def _is_test_path(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return (
        "/tests/" in f"/{path}/"
        or path.startswith("tests/")
        or name.startswith("test_")
        or name.endswith("_test.py")
    )


def _has_path_matching(files: list, *predicates: Any, include_tests: bool = False) -> bool:
    for file in files:
        if not isinstance(file, dict):
            continue
        path = _path_key(str(file.get("path") or ""))
        if not include_tests and _is_test_path(path):
            continue
        if any(predicate(path) for predicate in predicates):
            return True
    return False


def _append_file_if_missing(
    files: list,
    *,
    path: str,
    kind: str,
    purpose: str,
    requirements: list[str],
    depends_on: list[str] | None = None,
    interfaces: list[dict[str, str]] | None = None,
) -> None:
    target = _path_key(path)
    for file in files:
        if not isinstance(file, dict):
            continue
        if _path_key(str(file.get("path") or "")) == target:
            return
    files.append(
        {
            "path": path,
            "kind": kind,
            "purpose": purpose,
            "implementation_requirements": list(requirements),
            "interfaces": list(interfaces or ()),
            "depends_on": list(depends_on or ()),
        }
    )


# Contract-derived unit-test requirements (overwrite free-form LLM test plans).
KB_QA_TEST_REQUIREMENTS: dict[str, list[str]] = {
    "tests/test_document_loader.py": [
        (
            "Assert chunk overlap is clamped: calling load_and_chunk / chunk_text with "
            "chunk_size smaller than configured CHUNK_OVERLAP must NOT raise; it must "
            "return chunks with len(text) <= chunk_size."
        ),
        (
            "For sliding-window chunking, assert window counts with a formula such as "
            "len(text) - chunk_size + 1 (or equivalent) for step=1; do NOT hard-code "
            "len(chunks) == 3 when fixture text is a long paragraph with chunk_size=10."
        ),
        (
            "Empty document directories must yield [] (or zero chunks), never "
            "FileNotFoundError for 'No supported documents'."
        ),
    ],
    "tests/test_vectorstore.py": [
        (
            "Dimension-mismatch cosine/search tests MUST seed via canonical "
            "store.add(chunks, embeddings) — chunks first, e.g. "
            "store.add([{'id':'seed','text':'seed','source':'t'}], [[1.0, 0.0]]) — "
            "then search with a different-width vector and expect ValueError. "
            "Never call search on an empty store expecting a dimension error; "
            "never call add(embeddings, chunks)."
        ),
        (
            "Cover add(chunks, embeddings)/search happy path and empty-store "
            "search returning []."
        ),
        (
            "Persist reload: after add(chunks, embeddings)+save(), a new VectorStore "
            "on the same path must search-hit the seeded chunk (load/ask are "
            "separate processes)."
        ),
    ],
    "tests/test_agent.py": [
        (
            "History window (outbound vs stored): with window N, after each ask the "
            "stored history keeps only the latest N user+assistant pairs "
            "(e.g. N=2 after q1..q3 starts at q2; N=3 after seven asks starts at q5). "
            "Outbound chat on the third ask may still include earlier pairs that were "
            "in history before the post-ask trim. For N=1 outbound on the third ask, "
            "the retained prior user turn is q2 (not q3). Inspect chat_double['messages'][-1], "
            "not assume len(messages)==1."
        ),
        (
            "Agent.ask / answer helpers return a str (CLI prints it directly). Without a "
            "live LLM, mock tools.search_knowledge_base only (not knowledge_retrieval) "
            "and assert the string contains a citation marker "
            "([Source: ...]/ [来源: ...]) or an explicit refusal phrase — do NOT require "
            "a dict/answer-object shape."
        ),
        (
            "When search_knowledge_base returns matched chunks/sources, ask MUST NOT "
            "emit the refusal phrase; assert [Source:] or [来源:] citation markers. "
            "Refuse only when retrieval returns no usable chunks."
        ),
        (
            "Citation post-process: mock llm_client.chat to return plain text WITHOUT "
            "citation markers while search_knowledge_base returns a source leaf "
            "(e.g. sample.txt); Agent.ask must still return a string containing "
            "[Source: …] or [来源: …] built from that leaf."
        ),
        (
            "Threshold refusal: when search_knowledge_base returns chunks whose "
            "relevance_scores are all below RELEVANCE_THRESHOLD (or an empty list), "
            "Agent.ask must refuse with 无法回答/cannot answer and must NOT call chat."
        ),
    ],
    "tests/test_tools.py": [
        (
            "If fake_embedding / bag-of-words helpers use _UNKNOWN_INDEX = len(VOCAB), "
            "assert unknown tokens do not IndexError and all vectors share the same width "
            "(allocate len(VOCAB)+1 dims)."
        ),
        "Empty data directory load returns zero chunks without raising FileNotFoundError.",
        "After indexing, persistence path calls vectorstore.save (or equivalent).",
        (
            "Mini load→reload integration: after store.add(chunks, embeddings)+save to "
            "get_vector_store_path(), construct a NEW VectorStore on the same path and "
            "search with the same embedding width — results must be non-empty (proves "
            "persist protocol independent of a live LLM)."
        ),
    ],
}


# Showcase KB-QA contract tests import top-level modules (importlib "tools"/"agent").
# Nesting under src/<package>/ makes those imports look like undeclared third-party
# packages (c9aa4335). Flat inventory lives in kb_qa_canonical_contract.

_FLAT_LAYOUT_REQUIREMENT = (
    "Keep showcase modules at the repository root as flat files "
    "(config.py, document_loader.py, vectorstore.py, tools.py, agent.py, main.py). "
    "Do not nest them under src/<package>/ — contract tests import top-level "
    "module names (tools, agent, vectorstore)."
)


def _flatten_kb_qa_src_package_layout(response: dict[str, Any]) -> None:
    """Rewrite src/<pkg>/{tools,agent,…}.py → flat root paths for KB-QA showcase."""
    files = response.get("files")
    if not isinstance(files, list) or not files:
        return

    basename_cf = {name.casefold(): name for name in KB_QA_FLAT_SOURCE_BASENAMES}
    path_map: dict[str, str] = {}  # old casefold path -> new display path
    drop: set[str] = set()
    existing_flat: dict[str, dict[str, Any]] = {}

    for file in files:
        if not isinstance(file, dict):
            continue
        path = str(file.get("path") or "").replace("\\", "/")
        key = path.casefold()
        name = path.rsplit("/", 1)[-1]
        if key == name.casefold() and name.casefold() in basename_cf:
            existing_flat[name.casefold()] = file

    rewritten: list = []
    for file in files:
        if not isinstance(file, dict):
            rewritten.append(file)
            continue
        path = str(file.get("path") or "").replace("\\", "/")
        key = path.casefold()
        name = path.rsplit("/", 1)[-1]
        name_cf = name.casefold()

        # Drop package markers under src/ once we flatten.
        if key.startswith("src/") and name_cf == "__init__.py":
            drop.add(key)
            continue

        if (
            key.startswith("src/")
            and name_cf in basename_cf
            and not _is_test_path(key)
        ):
            target = basename_cf[name_cf]
            target_cf = target.casefold()
            path_map[key] = target
            if target_cf in existing_flat:
                # Merge requirements into the already-flat row; drop nested copy.
                flat = existing_flat[target_cf]
                flat_reqs = flat.get("implementation_requirements")
                nested_reqs = file.get("implementation_requirements")
                if isinstance(flat_reqs, list) and isinstance(nested_reqs, list):
                    for item in nested_reqs:
                        if isinstance(item, str) and item not in flat_reqs:
                            flat_reqs.append(item)
                continue
            file = dict(file)
            file["path"] = target
            existing_flat[target_cf] = file
            rewritten.append(file)
            continue

        rewritten.append(file)

    # Rewrite depends_on / entrypoint to flat paths.
    for file in rewritten:
        if not isinstance(file, dict):
            continue
        depends = file.get("depends_on")
        if isinstance(depends, list):
            new_deps: list = []
            seen: set[str] = set()
            for dep in depends:
                if not isinstance(dep, str):
                    new_deps.append(dep)
                    continue
                dep_path = dep.replace("\\", "/")
                dep_key = dep_path.casefold()
                mapped = path_map.get(dep_key)
                if mapped is None and dep_key.startswith("src/"):
                    leaf = dep_path.rsplit("/", 1)[-1]
                    if leaf.casefold() in basename_cf:
                        mapped = basename_cf[leaf.casefold()]
                final = mapped or dep_path
                final_cf = final.casefold()
                if final_cf in seen:
                    continue
                seen.add(final_cf)
                new_deps.append(final)
            file["depends_on"] = new_deps

    entrypoint = str(response.get("entrypoint") or "main.py").replace("\\", "/")
    ep_key = entrypoint.casefold()
    if ep_key in path_map:
        response["entrypoint"] = path_map[ep_key]
    elif ep_key.startswith("src/") and ep_key.endswith("main.py"):
        response["entrypoint"] = "main.py"

    response["files"] = rewritten

    # Pin flat-layout requirement once on the entrypoint / main.py row.
    for file in rewritten:
        if not isinstance(file, dict):
            continue
        path = _path_key(str(file.get("path") or ""))
        if path in {"main.py", _path_key(str(response.get("entrypoint") or "main.py"))}:
            reqs = file.get("implementation_requirements")
            if not isinstance(reqs, list):
                file["implementation_requirements"] = []
                reqs = file["implementation_requirements"]
            _ensure_requirement(
                reqs,
                ("repository root", "flat files", "src/<package>", "do not nest"),
                _FLAT_LAYOUT_REQUIREMENT,
            )
            break


def _ensure_kb_qa_file_inventory(response: dict[str, Any]) -> None:
    """Insert canonical KB-QA modules/tests when the planner omitted them."""
    files = response.get("files")
    if not isinstance(files, list):
        response["files"] = []
        files = response["files"]

    entrypoint = str(response.get("entrypoint") or "main.py").replace("\\", "/")
    if not entrypoint.strip():
        entrypoint = "main.py"
        response["entrypoint"] = entrypoint
    # Showcase CLI must stay at repo-root main.py after flatten.
    if entrypoint.replace("\\", "/").casefold().startswith("src/"):
        entrypoint = "main.py"
        response["entrypoint"] = entrypoint

    if not _has_path_matching(
        files, lambda p: p == "config.py" or p.endswith("/config.py")
    ):
        _append_file_if_missing(
            files,
            path="config.py",
            kind="source",
            purpose="Runtime configuration for chat and embedding models.",
            requirements=[
                "get_config() -> dict with OLLAMA_HOST, OLLAMA_MODEL, EMBEDDING_MODEL.",
                (
                    "EMBEDDING_MODEL: default nomic-embed-text (distinct from chat "
                    "OLLAMA_MODEL / qwen instruct)."
                ),
                "OLLAMA_MODEL: default qwen3:4b-instruct (chat / instruct only).",
                (
                    "Default VECTOR_STORE_PATH to /tmp/agentforge_vector_store.json "
                    "(writable locally); honor env override (acceptance injects "
                    "/scratch/...). Never project-relative vector_store.json."
                ),
            ],
        )

    if not _has_path_matching(
        files,
        lambda p: (
            "document_loader" in p
            or "text_splitter" in p
            or p.endswith("chunker.py")
            or p.endswith("/chunk.py")
        ),
    ):
        _append_file_if_missing(
            files,
            path="document_loader.py",
            kind="source",
            purpose="Load local documents and split into overlapping chunks.",
            requirements=[
                "load_and_chunk(path, chunk_size) -> list of chunk dicts.",
                _OVERLAP_CLAMP_REQUIREMENT,
                _EMPTY_DIR_REQUIREMENT,
            ],
        )

    if not _has_path_matching(files, lambda p: "vectorstore" in p):
        _append_file_if_missing(
            files,
            path="vectorstore.py",
            kind="source",
            purpose="In-memory / on-disk vector store for chunk embeddings.",
            requirements=[
                "class VectorStore with add/search.",
                _VECTORSTORE_ADD_API_REQUIREMENT,
                (
                    "save(self) -> None: persist chunks/embeddings/metadata to store_path "
                    "so indexed data survives process exit."
                ),
                (
                    "__init__/load restores prior store_path state when the file exists "
                    "so ask/interactive work across CLI invocations."
                ),
                _VECTORSTORE_DIM_MISMATCH_REQUIREMENT,
            ],
            interfaces=[
                {
                    "name": "VectorStore.add",
                    "signature": KB_QA_CANONICAL_VECTORSTORE_ADD_SIGNATURE,
                    "description": (
                        "Index chunk dicts with matching embedding vectors; "
                        "chunks first, embeddings second."
                    ),
                },
            ],
        )

    if not _has_path_matching(files, lambda p: "llm_client" in p):
        _append_file_if_missing(
            files,
            path="llm_client.py",
            kind="source",
            purpose="HTTP client for chat and embeddings against the local model gateway.",
            requirements=[
                "class LLMClient with chat and get_embedding.",
                (
                    "Accept distinct chat_model and embedding_model (or read both from "
                    "config); get_embedding must use EMBEDDING_MODEL, chat uses OLLAMA_MODEL."
                ),
            ],
        )

    if not _has_path_matching(
        files, lambda p: p == "tools.py" or p.endswith("/tools.py")
    ):
        _append_file_if_missing(
            files,
            path="tools.py",
            kind="source",
            purpose="Load/index and search tools for the knowledge base.",
            requirements=[
                "load_local_documents chunks, embeds, and indexes documents.",
                (
                    "After store.add(chunks, embeddings) in load_local_documents, call "
                    "vectorstore.save() so the knowledge base persists for later "
                    "ask/interactive runs."
                ),
                _SEARCH_API_REQUIREMENT,
            ],
            depends_on=["vectorstore.py", "document_loader.py", "llm_client.py"],
            interfaces=[
                {
                    "name": "search_knowledge_base",
                    "signature": KB_QA_CANONICAL_SEARCH_SIGNATURE,
                    "description": _SEARCH_INTERFACE_DESCRIPTION,
                },
            ],
        )

    if not _has_path_matching(
        files,
        lambda p: p.endswith("agent.py") or p.endswith("/qa.py") or p.endswith("/rag_agent.py"),
    ):
        _append_file_if_missing(
            files,
            path="agent.py",
            kind="source",
            purpose="RAG agent that answers with citations and conversation history.",
            requirements=[
                (
                    "ask(question: str, ...) -> str: return answer text with citation "
                    "markers or an explicit refusal phrase (CLI prints the string)."
                ),
                _AGENT_USES_SEARCH_API_REQUIREMENT,
                (
                    "If max_history_turns / history_turns = N>0, keep only the most recent N "
                    "user+assistant pairs in stored history and outbound chat messages. "
                    "N=1 must retain the latest user question, not an earlier one."
                ),
            ],
            depends_on=["tools.py", "llm_client.py"],
        )

    if not _has_path_matching(
        files,
        lambda p: _is_entrypoint_path(p, _path_key(entrypoint)),
    ):
        _append_file_if_missing(
            files,
            path=entrypoint if "/" not in entrypoint else "main.py",
            kind="source",
            purpose="CLI entrypoint with load/ask/interactive subcommands.",
            requirements=[
                "Use argparse to define subcommands load, ask, and interactive.",
                (
                    "Define argparse subcommand 'interactive': read questions from stdin "
                    "in a loop, call the agent answer path for each, print the response, "
                    "and exit cleanly when the user enters 'exit' or sends EOF."
                ),
            ],
            depends_on=["agent.py", "tools.py"],
        )

    for test_path, reqs in KB_QA_TEST_REQUIREMENTS.items():
        if not _has_path_matching(
            files,
            lambda p, tp=test_path: p == _path_key(tp) or p.endswith("/" + _path_key(tp)),
            include_tests=True,
        ):
            _append_file_if_missing(
                files,
                path=test_path,
                kind="test",
                purpose=f"Engineering tests for {test_path.split('/')[-1][5:-3]}.",
                requirements=list(reqs),
            )

    if not _has_path_matching(
        files,
        lambda p: p.endswith("requirements.txt") or p == "requirements.txt",
    ):
        _append_file_if_missing(
            files,
            path="requirements.txt",
            kind="dependency",
            purpose="Third-party dependencies including pytest.",
            requirements=[
                "List httpx for HTTP requests to the model gateway.",
                "List pytest>=7.0 so the README test-suite instructions are installable.",
            ],
        )

    if not _has_path_matching(
        files, lambda p: p.endswith("readme.md") or p == "readme.md"
    ):
        _append_file_if_missing(
            files,
            path="README.md",
            kind="documentation",
            purpose="Operator documentation for CLI, models, and pytest.",
            requirements=[
                "Explain how to run load/ask/interactive.",
                (
                    "Document `ollama pull` for both the chat model and an embedding "
                    "model (e.g. nomic-embed-text)."
                ),
                "Include instructions for running the test suite via pytest.",
            ],
        )


def _overwrite_kb_qa_test_requirements(files: list) -> None:
    """Replace free-form test plans with contract-derived assertion requirements."""
    for file in files:
        if not isinstance(file, dict):
            continue
        path = _path_key(str(file.get("path") or ""))
        matched: list[str] | None = None
        for canonical, reqs in KB_QA_TEST_REQUIREMENTS.items():
            if path == _path_key(canonical) or path.endswith("/" + _path_key(canonical)):
                matched = list(reqs)
                break
        if matched is None:
            # Also match basename aliases planners invent.
            if path.endswith("test_document_loader.py") or "test_document_loader" in path:
                matched = list(KB_QA_TEST_REQUIREMENTS["tests/test_document_loader.py"])
            elif path.endswith("test_vectorstore.py") or "test_vectorstore" in path:
                matched = list(KB_QA_TEST_REQUIREMENTS["tests/test_vectorstore.py"])
            elif path.endswith("test_agent.py") or "test_agent" in path:
                matched = list(KB_QA_TEST_REQUIREMENTS["tests/test_agent.py"])
            elif path.endswith("test_tools.py") or "test_tools" in path:
                matched = list(KB_QA_TEST_REQUIREMENTS["tests/test_tools.py"])
            elif (
                path.endswith("test_chunker.py")
                or "test_chunker" in path
                or path.endswith("test_loader.py")
                or "test_loader" in path
            ):
                # Align with source sliding-window pin (no paragraph-aware oracle).
                matched = list(_CHUNKER_TEST_REQUIREMENTS)
        if matched is None:
            continue
        kind = str(file.get("kind") or "").casefold()
        if kind and kind != "test":
            file["kind"] = "test"
        file["implementation_requirements"] = matched[:30]


def _pin_source_file_requirements(
    file: dict[str, Any],
    *,
    entrypoint: str,
) -> None:
    path = _path_key(str(file.get("path") or ""))
    reqs = file.get("implementation_requirements")
    if not isinstance(reqs, list):
        reqs = []
    working = [str(item) for item in reqs if isinstance(item, str) and item.strip()]
    changed = False

    if path.endswith("config.py") or path == "config.py":
        changed |= _ensure_requirement(
            working,
            (
                "embedding_model",
                "ollama_embedding",
                "nomic-embed",
                "embed model",
                "embedding model",
            ),
            (
                "EMBEDDING_MODEL: default nomic-embed-text (Ollama embedding model; "
                "distinct from chat OLLAMA_MODEL / qwen instruct)."
            ),
        )
        changed |= _ensure_requirement(
            working,
            ("ollama_model", "chat model", "qwen"),
            "OLLAMA_MODEL: default qwen3:4b-instruct (chat / instruct only).",
        )
        # 0220ff: bare vector_store.json in CWD fails acceptance (--read-only workspace).
        changed |= _pin_writable_vector_store_path(working)
        changed |= _pin_host_scheme(working)
        changed |= _pin_relevance_threshold(working)

    if "vectorstore" in path:
        changed |= _pin_cross_process_persist(working)
        changed |= _pin_vectorstore_dimension_mismatch_behavior(working)
        changed |= _pin_writable_vector_store_path(working)
        changed |= _pin_vectorstore_add_api(working)

    if path.endswith("tools.py") or path.endswith("/tools.py") or path == "tools.py":
        changed |= _pin_tools_save_after_index(working)
        changed |= _pin_search_reloads_store(working)
        changed |= _pin_cross_process_persist(working)
        changed |= _pin_relevance_threshold(working)
        changed |= _pin_tools_search_api(working)
        changed |= _ensure_requirement(
            working,
            ("unknown_index", "fake_embedding", "len(vocab)+1", "embedding width"),
            (
                "If bag-of-words / fake_embedding uses _UNKNOWN_INDEX = len(VOCAB), "
                "allocate vectors with width len(VOCAB)+1 so unknown tokens never IndexError."
            ),
        )

    if "llm_client" in path:
        changed |= _ensure_requirement(
            working,
            (
                "embedding_model",
                "chat_model",
                "separate embedding",
                "embed_model",
            ),
            (
                "Accept distinct chat_model and embedding_model (or read both from "
                "config); get_embedding must use EMBEDDING_MODEL, chat uses OLLAMA_MODEL."
            ),
        )
        changed |= _pin_host_scheme(working)

    if (
        "document_loader" in path
        or "text_splitter" in path
        or path.endswith("chunker.py")
        or path.endswith("/chunk.py")
    ):
        changed |= _pin_overlap_clamp_behavior(working)
        # 174ab7: paragraph-boundary chunkers break sliding-window unit tests.
        changed |= _pin_sliding_window_behavior(working)
        changed |= _pin_chunk_text_source_default(working)
        changed |= _pin_chunk_text_return_dicts(working)
        changed |= _pin_chunk_text_interfaces(file)
        changed |= _pin_empty_directory_behavior(working)

    if path.endswith("agent.py") or path.endswith("/qa.py") or path.endswith("/rag_agent.py"):
        changed |= _pin_agent_ask_returns_str(working)
        changed |= _pin_history_window_behavior(working)
        changed |= _pin_refusal_only_when_empty(working)
        changed |= _pin_threshold_filter_before_llm(working)
        changed |= _pin_citation_format(working)
        changed |= _pin_citation_postprocess(working)
        changed |= _pin_agent_uses_search_api(working)
        changed |= _pin_agent_consumes_search_keys(working)
        # ask/run must see chunks saved by a prior load process.
        changed |= _ensure_requirement(
            working,
            (
                "persisted store",
                "vector store path",
                "get_vector_store_path",
                "VECTOR_STORE_PATH",
            ),
            (
                "ask/run must answer via tools.search_knowledge_base that reloads the "
                "persisted VECTOR_STORE_PATH from disk — citations require chunks "
                "saved by a prior load process, not an empty in-memory store."
            ),
        )

    if _is_entrypoint_path(path, entrypoint):
        changed |= _ensure_requirement(
            working,
            (
                "interactive",
                "stdin",
                "repl",
                "chat subcommand",
                "subcommand interactive",
                "subcommand 'interactive'",
                'subcommand "interactive"',
            ),
            (
                "Define argparse subcommand 'interactive': read questions from stdin "
                "in a loop, call the agent answer path for each, print the response, "
                "and exit cleanly when the user enters 'exit' or sends EOF."
            ),
        )
        changed |= _ensure_requirement(
            working,
            ("subcommand load", "subcommands load", "load and ask", "load/ask"),
            "Use argparse to define subcommands load, ask, and interactive.",
        )

    if path.endswith("requirements.txt") or path == "requirements.txt":
        changed |= _ensure_requirement(
            working,
            ("pytest",),
            "List pytest>=7.0 so the README test-suite instructions are installable.",
        )

    if path.endswith("readme.md") or path == "readme.md":
        changed |= _ensure_requirement(
            working,
            ("nomic-embed", "embedding model", "ollama pull"),
            (
                "Document `ollama pull` for both the chat model and an embedding "
                "model (e.g. nomic-embed-text)."
            ),
        )
        changed |= _ensure_requirement(
            working,
            ("interactive", "stdin", "repl"),
            (
                "Document the interactive subcommand: questions on stdin until "
                "'exit' or EOF."
            ),
        )

    if changed or file.get("implementation_requirements") != working:
        file["implementation_requirements"] = working

    path = _path_key(str(file.get("path") or ""))
    if path.endswith("agent.py") or path.endswith("/qa.py") or path.endswith("/rag_agent.py"):
        _pin_agent_ask_interfaces(file)
    if "vectorstore" in path:
        _pin_vectorstore_add_interfaces(file)
    if path.endswith("tools.py") or path.endswith("/tools.py") or path == "tools.py":
        _pin_tools_search_interfaces(file)


def apply_kb_qa_project_design_contracts(
    response: dict[str, Any],
    *,
    request: str | None = None,
) -> dict[str, Any]:
    """Pin KB-QA inventory, source requirements, and contract-derived tests."""
    from backend.app.schemas.acceptance_design_contract import is_local_kb_qa_request

    if not isinstance(response, dict) or not is_local_kb_qa_request(request):
        return response

    # c9aa4335: flatten src/<pkg>/ before ensuring inventory so templates can
    # import top-level tools/agent without UNDECLARED_EXTERNAL_IMPORT.
    _flatten_kb_qa_src_package_layout(response)
    _ensure_kb_qa_file_inventory(response)
    files = response.get("files")
    if not isinstance(files, list) or not files:
        return response

    entrypoint = str(response.get("entrypoint") or "main.py").replace("\\", "/").casefold()
    _overwrite_kb_qa_test_requirements(files)

    for file in files:
        if not isinstance(file, dict):
            continue
        path = _path_key(str(file.get("path") or ""))
        # Test files already overwritten; still allow source pins on non-tests.
        if str(file.get("kind") or "").casefold() == "test":
            continue
        if any(
            path.endswith(name) or name.split("/")[-1] in path
            for name in KB_QA_TEST_REQUIREMENTS
        ):
            continue
        _pin_source_file_requirements(file, entrypoint=entrypoint)

    _ensure_pytest_dependency(response)
    return response
