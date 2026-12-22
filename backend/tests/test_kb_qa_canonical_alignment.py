"""True alignment: Spec + Plan overwrite from kb_qa_canonical_contract only."""
from __future__ import annotations

from backend.app.schemas.kb_qa_canonical_contract import (
    ACCEPTANCE_CRITERIA,
    CHUNK_TEXT_SIGNATURE,
    CONTRACT_VERSION,
    SEARCH_RESULT_KEYS,
    SEARCH_SIGNATURE,
    VECTORSTORE_ADD_SIGNATURE,
    apply_kb_qa_canonical_alignment,
    canonical_contract_prompt_block,
)
from backend.app.schemas.acceptance_design_contract import (
    LOCAL_KB_QA_ACCEPTANCE_TEMPLATES,
)
from backend.app.schemas.kb_qa_closed_loop import (
    KB_QA_ALLOWED_CLI_SUBCOMMANDS,
    KB_QA_CITATION_MARKERS,
    KB_QA_DEFAULT_VECTOR_STORE_PATH,
    KB_QA_REFUSAL_PHRASES,
)
from backend.app.schemas.project_design_contract import (
    KB_QA_CANONICAL_CHUNK_TEXT_SIGNATURE,
    KB_QA_CANONICAL_SEARCH_SIGNATURE,
    KB_QA_CANONICAL_VECTORSTORE_ADD_SIGNATURE,
    KB_QA_SEARCH_RESULT_KEYS,
)


_KB_REQUEST = (
    "Build a local knowledge-base Q&A CLI with load/ask/interactive, "
    "citations and refusal."
)


def test_single_source_constants_agree_across_modules():
    assert KB_QA_SEARCH_RESULT_KEYS is SEARCH_RESULT_KEYS
    assert KB_QA_CANONICAL_CHUNK_TEXT_SIGNATURE is CHUNK_TEXT_SIGNATURE
    assert KB_QA_CANONICAL_SEARCH_SIGNATURE is SEARCH_SIGNATURE
    assert KB_QA_CANONICAL_VECTORSTORE_ADD_SIGNATURE is VECTORSTORE_ADD_SIGNATURE
    assert LOCAL_KB_QA_ACCEPTANCE_TEMPLATES is ACCEPTANCE_CRITERIA
    assert KB_QA_ALLOWED_CLI_SUBCOMMANDS == ("load", "ask", "interactive")
    assert "[来源:" in KB_QA_CITATION_MARKERS
    assert "无法回答" in KB_QA_REFUSAL_PHRASES
    assert KB_QA_DEFAULT_VECTOR_STORE_PATH.startswith("/tmp/")
    assert CONTRACT_VERSION.startswith("kb_qa_canonical_")


def test_apply_canonical_alignment_overwrites_spec_and_plan_together():
    spec = {
        "name": "kb",
        "tools": [
            {
                "name": "knowledge_retrieval",
                "description": "search",
                "output_requirements": ["matched_chunks", "relevance_scores"],
            }
        ],
    }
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
                        "name": "knowledge_retrieval",
                        "signature": "def knowledge_retrieval(q: str) -> dict",
                        "description": "only matched_chunks",
                    }
                ],
                "depends_on": [],
                "implementation_requirements": [
                    "Return dict with exactly matched_chunks, relevance_scores.",
                ],
                "exports": [],
            },
            {
                "path": "document_loader.py",
                "kind": "source",
                "purpose": "chunk",
                "interfaces": [
                    {
                        "name": "chunk_text",
                        "signature": (
                            "def chunk_text(text: str, source: str, "
                            "chunk_size: int = 500, overlap: int = 50) -> list[str]"
                        ),
                        "description": "chunks",
                    }
                ],
                "depends_on": [],
                "implementation_requirements": ["Return list of chunk strings."],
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
        "acceptance_criteria": ["vague load works"],
    }

    aligned_spec, aligned_plan = apply_kb_qa_canonical_alignment(
        request=_KB_REQUEST,
        agent_spec=spec,
        project_plan=plan,
    )
    assert aligned_spec is not None and aligned_plan is not None
    tool = aligned_spec["tools"][0]
    assert tool["name"] == "search_knowledge_base"
    assert tool["output_requirements"] == list(SEARCH_RESULT_KEYS)

    tools_file = next(f for f in aligned_plan["files"] if f["path"] == "tools.py")
    names = {iface["name"] for iface in tools_file["interfaces"]}
    assert "search_knowledge_base" in names
    assert "knowledge_retrieval" not in names
    tools_blob = "\n".join(tools_file["implementation_requirements"])
    assert all(key in tools_blob for key in SEARCH_RESULT_KEYS)
    assert "exactly matched_chunks" not in tools_blob.casefold()

    loader = next(f for f in aligned_plan["files"] if f["path"] == "document_loader.py")
    sig = loader["interfaces"][0]["signature"]
    assert sig == CHUNK_TEXT_SIGNATURE
    assert "Return list of chunk strings." not in loader["implementation_requirements"]

    # Spec keys and plan keys are the same object identity source.
    assert tool["output_requirements"] == list(SEARCH_RESULT_KEYS)


def test_canonical_prompt_block_mentions_frozen_surfaces():
    block = canonical_contract_prompt_block()
    assert CONTRACT_VERSION in block
    assert "search_knowledge_base" in block
    assert "retrieved_chunks" in block
    assert "matched_chunks" in block
    assert "list[dict]" in block
    assert "flat" in block.casefold() or "src/<package>" in block


def test_non_kb_request_is_noop():
    spec = {"name": "x", "tools": [{"name": "other", "output_requirements": ["a"]}]}
    plan = {"project_name": "x", "files": []}
    out_spec, out_plan = apply_kb_qa_canonical_alignment(
        request="Build a CRM ticket router",
        agent_spec=spec,
        project_plan=plan,
    )
    assert out_spec["tools"][0]["output_requirements"] == ["a"]
    assert out_plan == plan
