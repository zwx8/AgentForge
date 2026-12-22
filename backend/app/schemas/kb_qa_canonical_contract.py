"""Local KB-QA showcase — **the** single source of truth.

Every planning / codegen / test-template / acceptance / AgentSpec surface for the
showcase brief must read from this module. Downstream stages overwrite free-form
LLM text to match these constants; they must not invent synonym variants.

Pipeline contract (true alignment):

    request (KB-QA shaped)
      → AgentSpec.tools[search_knowledge_base].output_requirements  == SEARCH_RESULT_KEYS
      → ProjectPlan interfaces/requirements                              == signatures below
      → contract test templates                                         == same keys/APIs
      → acceptance criteria templates                                   == ACCEPTANCE_CRITERIA

Call ``apply_kb_qa_canonical_alignment`` once after every LLM plan emit and
before semantic validation so Spec and Plan never diverge mid-pipeline.
"""
from __future__ import annotations

from typing import Any


# --- Public API signatures ---------------------------------------------------

VECTORSTORE_ADD_SIGNATURE = "def add(self, chunks: list, embeddings: list) -> None"
SEARCH_SIGNATURE = "def search_knowledge_base(query: str, top_k: int = 3) -> dict"
CHUNK_TEXT_SIGNATURE = (
    'def chunk_text(text: str, source: str = "", chunk_size: int = 500, '
    "overlap: int = 50) -> list[dict]"
)

SEARCH_RESULT_KEYS: tuple[str, ...] = (
    "retrieved_chunks",
    "matched_chunks",
    "source_documents",
    "source_file_paths",
    "relevance_scores",
)

SEARCH_RESULT_KEYS_PHRASE = (
    "retrieved_chunks (list[dict] with text/source), matched_chunks (list[str] texts), "
    "source_documents, source_file_paths, relevance_scores"
)

# --- Layout / CLI ------------------------------------------------------------

CLI_SUBCOMMANDS: tuple[str, ...] = ("load", "ask", "interactive")

FLAT_SOURCE_BASENAMES: frozenset[str] = frozenset(
    {
        "config.py",
        "document_loader.py",
        "chunker.py",
        "chunk.py",
        "text_splitter.py",
        "vectorstore.py",
        "vector_store.py",
        "llm_client.py",
        "tools.py",
        "agent.py",
        "qa.py",
        "rag_agent.py",
        "main.py",
    }
)

# --- Aliases (heal → canonical; never sole public API) -----------------------

RETRIEVAL_ALIASES: tuple[str, ...] = (
    "knowledge_retrieval",
    "retrieve_knowledge",
    "query_knowledge_base",
    "knowledge_search",
    "rag_search",
    "retrieve_documents",
    "search_docs",
    "query_kb",
)

CHUNK_ALIASES: tuple[str, ...] = (
    "split_text",
    "split_into_chunks",
    "chunk_document",
    "create_chunks",
    "chunk_string",
)

# --- Runtime / acceptance markers --------------------------------------------

CITATION_MARKERS: tuple[str, ...] = ("[Source:", "[来源:")
REFUSAL_PHRASES: tuple[str, ...] = ("无法回答", "cannot answer")
DEFAULT_VECTOR_STORE_PATH = "/tmp/agentforge_vector_store.json"
SCRATCH_VECTOR_STORE_ENV: tuple[str, ...] = (
    "VECTOR_STORE_PATH",
    "VECTOR_STORE_FILE",
    "AGENT_VECTOR_STORE_PATH",
)
LOAD_SUCCESS_ORACLE = "index_status: success"

ACCEPTANCE_CRITERIA: tuple[str, ...] = (
    (
        "Running the planned CLI load on fixture documents (.txt/.md) exits 0 and "
        "reports successful indexing (index_status success and/or a positive chunk count)."
    ),
    (
        "Running ask with a question matching loaded content exits 0 and includes a "
        "source citation using [Source: …], [来源: …], or [leaf] form with a real fixture leaf."
    ),
    (
        "Running ask with an unrelated question prints an explicit refusal phrase "
        "(e.g. 无法回答 / cannot answer) and does not invent unsupported facts."
    ),
    (
        "Running interactive accepts a matching question on stdin, prints an answer "
        "with a source citation using [Source: …] or [来源: …], and exits cleanly "
        "on 'exit'."
    ),
    (
        "Running the entrypoint with no subcommand / no arguments exits non-zero and "
        "prints usage (or required-arguments) information to stderr."
    ),
)

CONTRACT_VERSION = "kb_qa_canonical_v1"


def canonical_contract_prompt_block() -> str:
    """Frozen block for planner/repair prompts — LLM must not invent variants."""
    keys = ", ".join(SEARCH_RESULT_KEYS)
    return (
        f"KB-QA CANONICAL CONTRACT ({CONTRACT_VERSION}) — MANDATORY, DO NOT VARIANT:\n"
        f"- Flat root modules only ({', '.join(sorted(FLAT_SOURCE_BASENAMES)[:6])}…); "
        "never nest under src/<package>/.\n"
        f"- CLI subcommands exactly: {', '.join(CLI_SUBCOMMANDS)}.\n"
        f"- {CHUNK_TEXT_SIGNATURE}\n"
        f"- {VECTORSTORE_ADD_SIGNATURE}\n"
        f"- {SEARCH_SIGNATURE} returns dict with exactly keys: {keys}.\n"
        f"- Default vector store path: {DEFAULT_VECTOR_STORE_PATH} "
        f"(honor {', '.join(SCRATCH_VECTOR_STORE_ENV)}).\n"
        f"- Citations use {' / '.join(CITATION_MARKERS)}; refusal uses "
        f"{' / '.join(REFUSAL_PHRASES)}.\n"
        f"- Load success oracle: {LOAD_SUCCESS_ORACLE!r} (not fixture prose words).\n"
        "Do not invent knowledge_retrieval / split_text / matched_chunks-only "
        "or retrieved_chunks-only alternate key sets."
    )


def align_agent_spec_to_canonical(request: str | None, agent_spec: dict[str, Any]) -> dict[str, Any]:
    """Overwrite AgentSpec retrieval tool outputs to SEARCH_RESULT_KEYS."""
    from backend.app.schemas.acceptance_design_contract import is_local_kb_qa_request

    if not isinstance(agent_spec, dict) or not is_local_kb_qa_request(request):
        return agent_spec
    tools = agent_spec.get("tools")
    if not isinstance(tools, list):
        return agent_spec
    retrieval_names = {name.casefold() for name in RETRIEVAL_ALIASES} | {
        "search_knowledge_base"
    }
    canonical = list(SEARCH_RESULT_KEYS)
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        name = str(tool.get("name") or "").casefold()
        if name not in retrieval_names:
            continue
        tool["name"] = "search_knowledge_base"
        tool["output_requirements"] = list(canonical)
    return agent_spec


def apply_kb_qa_canonical_alignment(
    *,
    request: str | None,
    agent_spec: dict[str, Any] | None = None,
    project_plan: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Single entry: overwrite Spec + Plan from this contract (true alignment).

    Returns ``(agent_spec, project_plan)`` after alignment. Safe no-op when the
    request is not local KB-QA shaped.
    """
    from backend.app.schemas.acceptance_design_contract import is_local_kb_qa_request
    from backend.app.schemas.project_design_contract import (
        apply_kb_qa_project_design_contracts,
    )

    if not is_local_kb_qa_request(request):
        return agent_spec, project_plan

    aligned_spec = agent_spec
    if isinstance(agent_spec, dict):
        aligned_spec = align_agent_spec_to_canonical(request, dict(agent_spec))

    aligned_plan = project_plan
    if isinstance(project_plan, dict):
        # Overwrite-style: LLM free text loses to these contracts.
        aligned_plan = apply_kb_qa_project_design_contracts(
            dict(project_plan),
            request=request,
        )

    return aligned_spec, aligned_plan
