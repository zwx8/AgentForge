"""KB-QA showcase closed-loop contract checklist (single inventory).

Aligns the multi-stage pipeline so the same brief does not roulette a new
failure surface each build:

    planning oracle → code signature → contract tests → mock/gateway → sandbox path

Use this module as the machine-readable checklist for:
1) allowed CLI / signatures / citation·refusal / store path / requires_model
2) template + forced heal ownership
3) offline regression targets
4) failure classification (contract mismatch → platform; business → generation)
"""
from __future__ import annotations

import re
from enum import StrEnum
from typing import Any

from backend.app.schemas.kb_qa_canonical_contract import (
    CHUNK_TEXT_SIGNATURE as KB_QA_CANONICAL_CHUNK_TEXT_SIGNATURE,
    CITATION_MARKERS as KB_QA_CITATION_MARKERS,
    CLI_SUBCOMMANDS as KB_QA_ALLOWED_CLI_SUBCOMMANDS,
    DEFAULT_VECTOR_STORE_PATH as KB_QA_DEFAULT_VECTOR_STORE_PATH,
    LOAD_SUCCESS_ORACLE as KB_QA_LOAD_SUCCESS_ORACLE,
    REFUSAL_PHRASES as KB_QA_REFUSAL_PHRASES,
    SCRATCH_VECTOR_STORE_ENV as KB_QA_SCRATCH_VECTOR_STORE_ENV,
    SEARCH_SIGNATURE as KB_QA_CANONICAL_SEARCH_SIGNATURE,
    VECTORSTORE_ADD_SIGNATURE as KB_QA_CANONICAL_VECTORSTORE_ADD_SIGNATURE,
)


class ClosedLoopStage(StrEnum):
    PLANNING = "planning"
    CODEGEN = "codegen"
    ENGINEERING_TEST = "engineering_test"
    ACCEPTANCE = "acceptance"
    SANDBOX = "sandbox"


class EngineeringFailureClass(StrEnum):
    """How to treat a testing_and_repair / pytest failure."""

    CONTRACT_MISMATCH = "contract_mismatch"  # fix platform heal/template
    BUSINESS_LOGIC = "business_logic"  # model/generation issue
    INFRASTRUCTURE = "infrastructure"
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# 1) Contract checklist — allowed surfaces for local KB-QA showcase
# ---------------------------------------------------------------------------
# CLI / citation / refusal / store path re-exported from kb_qa_canonical_contract.

# requires_model=true wires ModelGateway mock for ask/interactive with citations.
KB_QA_REQUIRES_MODEL_CASES: tuple[str, ...] = (
    "ask_matching",
    "ask_unrelated_refusal",
    "interactive_citation",
)


class ClosedLoopSurface(StrEnum):
    CLI_SUBCOMMANDS = "cli_subcommands"
    CHUNK_TEXT_SIGNATURE = "chunk_text_signature"
    VECTORSTORE_ADD = "vectorstore_add"
    SEARCH_API = "search_api"
    CITATION_OR_REFUSAL = "citation_or_refusal"
    VECTOR_STORE_PATH = "vector_store_path"
    REQUIRES_MODEL_GATEWAY = "requires_model_gateway"
    LOAD_SUCCESS_ORACLE = "load_success_oracle"
    WEAK_FIXTURE_ORACLE = "weak_fixture_oracle"
    CROSS_PROCESS_PERSIST = "cross_process_persist"


# Each row: ownership of heal/template/regression for one contract surface.
KB_QA_CLOSED_LOOP_CHECKLIST: tuple[dict[str, Any], ...] = (
    {
        "id": ClosedLoopSurface.CLI_SUBCOMMANDS.value,
        "stages": (
            ClosedLoopStage.PLANNING.value,
            ClosedLoopStage.ACCEPTANCE.value,
        ),
        "canonical": (
            "argparse subcommands: load / ask / interactive; "
            "flat root modules (tools.py/agent.py), not src/<pkg>/"
        ),
        "allowed": KB_QA_ALLOWED_CLI_SUBCOMMANDS,
        "owners": (
            "project_design_contract._flatten_kb_qa_src_package_layout",
            "project_design_contract._pin_source_file_requirements",
            "acceptance_design_contract.heal_acceptance_design_contracts",
        ),
        "heals": (),
        "templates": (),
        "regressions": ("7a3977", "c9aa4335", "c5538f44"),
    },
    {
        "id": ClosedLoopSurface.CHUNK_TEXT_SIGNATURE.value,
        "stages": (
            ClosedLoopStage.PLANNING.value,
            ClosedLoopStage.CODEGEN.value,
            ClosedLoopStage.ENGINEERING_TEST.value,
        ),
        "canonical": KB_QA_CANONICAL_CHUNK_TEXT_SIGNATURE,
        "owners": (
            "project_design_contract._pin_chunk_text_interfaces",
            "kb_qa_test_templates._TEMPLATE_DOCUMENT_LOADER",
        ),
        "heals": (
            "heal_canonical_chunk_text",
            "heal_chunk_text_source_default",
            "heal_call_chunk_text_supplies_source",
        ),
        "templates": ("tests/test_document_loader.py", "tests/test_chunker.py"),
        "regressions": ("cb3faf9a",),
    },
    {
        "id": ClosedLoopSurface.VECTORSTORE_ADD.value,
        "stages": (
            ClosedLoopStage.PLANNING.value,
            ClosedLoopStage.CODEGEN.value,
            ClosedLoopStage.ENGINEERING_TEST.value,
        ),
        "canonical": KB_QA_CANONICAL_VECTORSTORE_ADD_SIGNATURE,
        "owners": ("project_design_contract._pin_vectorstore_add_interfaces",),
        "heals": ("heal_vectorstore_canonical_add_signature",),
        "templates": ("tests/test_vectorstore.py",),
        "regressions": ("a818e286",),
    },
    {
        "id": ClosedLoopSurface.SEARCH_API.value,
        "stages": (
            ClosedLoopStage.PLANNING.value,
            ClosedLoopStage.CODEGEN.value,
            ClosedLoopStage.ENGINEERING_TEST.value,
        ),
        "canonical": KB_QA_CANONICAL_SEARCH_SIGNATURE,
        "owners": ("project_design_contract._pin_tools_search_interfaces",),
        "heals": ("heal_canonical_search_knowledge_base",),
        "templates": ("tests/test_agent.py", "tests/test_tools.py"),
        "regressions": ("invented_api_gate",),
    },
    {
        "id": ClosedLoopSurface.CITATION_OR_REFUSAL.value,
        "stages": (
            ClosedLoopStage.PLANNING.value,
            ClosedLoopStage.ACCEPTANCE.value,
            ClosedLoopStage.SANDBOX.value,
        ),
        "canonical": (
            "ask returns str with [Source:]/[来源:] on hits; "
            "refuse with 无法回答/cannot answer when empty after threshold"
        ),
        "markers": KB_QA_CITATION_MARKERS + KB_QA_REFUSAL_PHRASES,
        "owners": (
            "project_design_contract._pin_citation_postprocess",
            "project_design_contract._pin_refusal_only_when_empty",
            "model_gateway.build_mock_chat_content",
        ),
        "heals": (),
        "templates": ("tests/test_agent.py",),
        "regressions": ("c8d1",),
    },
    {
        "id": ClosedLoopSurface.VECTOR_STORE_PATH.value,
        "stages": (
            ClosedLoopStage.PLANNING.value,
            ClosedLoopStage.CODEGEN.value,
            ClosedLoopStage.SANDBOX.value,
        ),
        "canonical": (
            f"default {KB_QA_DEFAULT_VECTOR_STORE_PATH}; honor "
            f"{'/'.join(KB_QA_SCRATCH_VECTOR_STORE_ENV)} from env"
        ),
        "owners": ("project_design_contract._pin_writable_vector_store_path",),
        "heals": ("heal_vector_store_path_writable",),
        "templates": (),
        "regressions": ("174ab7",),
    },
    {
        "id": ClosedLoopSurface.REQUIRES_MODEL_GATEWAY.value,
        "stages": (
            ClosedLoopStage.ACCEPTANCE.value,
            ClosedLoopStage.SANDBOX.value,
        ),
        "canonical": (
            "requires_model=true for ask/interactive; ModelGateway mock "
            "emits citation/refusal aligned with retrieval context; "
            "mock embed tokenizes Latin words + CJK bigrams (b486e_cjk_embed)"
        ),
        "cases": KB_QA_REQUIRES_MODEL_CASES,
        "owners": (
            "acceptance_planning_service.heal_acceptance_plan",
            "model_gateway.build_mock_chat_content",
            "model_gateway.build_mock_embedding",
        ),
        "heals": (),
        "templates": (),
        "regressions": ("c8d1", "b486e_cjk_embed"),
    },
    {
        "id": ClosedLoopSurface.LOAD_SUCCESS_ORACLE.value,
        "stages": (ClosedLoopStage.ACCEPTANCE.value,),
        "canonical": f"{KB_QA_LOAD_SUCCESS_ORACLE} / positive chunk count (text CLI)",
        "owners": ("acceptance_design_contract.heal_acceptance_design_contracts",),
        "heals": (),
        "templates": (),
        "regressions": ("888a5a8", "4165b87", "b486e_cjk_embed"),
    },
    {
        "id": ClosedLoopSurface.WEAK_FIXTURE_ORACLE.value,
        "stages": (ClosedLoopStage.ACCEPTANCE.value,),
        "canonical": (
            "interactive/ask stdout_contains must not use raw fixture words "
            "(e.g. population); rewrite to citation leaf. Load steps must not "
            "keep fixture body words (e.g. simplicity) — only index_status proofs "
            "(04068f18)"
        ),
        "owners": ("acceptance_design_contract.heal_acceptance_design_contracts",),
        "heals": (),
        "templates": (),
        "regressions": ("ccb0eee", "04068f18"),
    },
    {
        "id": ClosedLoopSurface.CROSS_PROCESS_PERSIST.value,
        "stages": (
            ClosedLoopStage.CODEGEN.value,
            ClosedLoopStage.ENGINEERING_TEST.value,
            ClosedLoopStage.ACCEPTANCE.value,
        ),
        "canonical": "load save() → ask reloads same VECTOR_STORE_PATH",
        "owners": (
            "project_design_contract._pin_cross_process_persist",
            "heal_store_save_after_index",
        ),
        "heals": ("heal_store_save_after_index",),
        "templates": ("tests/test_tools.py",),
        "regressions": (),
    },
)


def checklist_by_id(surface_id: str) -> dict[str, Any] | None:
    for row in KB_QA_CLOSED_LOOP_CHECKLIST:
        if row.get("id") == surface_id:
            return row
    return None


def checklist_heal_names() -> tuple[str, ...]:
    names: list[str] = []
    for row in KB_QA_CLOSED_LOOP_CHECKLIST:
        for name in row.get("heals") or ():
            if name not in names:
                names.append(str(name))
    return tuple(names)


# ---------------------------------------------------------------------------
# 4) Failure classification — contract mismatch vs business logic
# ---------------------------------------------------------------------------

# (pattern, surface_id, note) — matched against pytest / repair stdout.
_CONTRACT_MISMATCH_PATTERNS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (
        re.compile(
            r"chunk_text\(\).*missing\s+\d+\s+required\s+positional\s+argument.*"
            r"['\"]source['\"]",
            re.IGNORECASE | re.DOTALL,
        ),
        ClosedLoopSurface.CHUNK_TEXT_SIGNATURE.value,
        "Contract test omitted required source (cb3faf9a)",
    ),
    (
        re.compile(
            r"TypeError:.*chunk_text\(\).*got\s+(an\s+unexpected\s+)?keyword\s+argument.*"
            r"['\"]?(?:chunk_size|overlap|chunk_overlap)['\"]?",
            re.IGNORECASE,
        ),
        ClosedLoopSurface.CHUNK_TEXT_SIGNATURE.value,
        "chunk_text signature drift vs contract kwargs",
    ),
    (
        re.compile(
            r"(PermissionError|Read-only|EROFS).*(vector_store|VECTOR_STORE)",
            re.IGNORECASE,
        ),
        ClosedLoopSurface.VECTOR_STORE_PATH.value,
        "Relative/default store path not writable in sandbox",
    ),
    (
        re.compile(
            r"DEFAULT_VECTOR_STORE_PATH\s*=\s*['\"]vector_store\.json['\"]",
            re.IGNORECASE,
        ),
        ClosedLoopSurface.VECTOR_STORE_PATH.value,
        "Project-relative vector_store.json default",
    ),
    (
        re.compile(
            r"VectorStore\.(add|add_chunks)\(.*missing|"
            r"TypeError:.*add\(\).*embeddings|TypeError:.*add\(\).*chunks",
            re.IGNORECASE,
        ),
        ClosedLoopSurface.VECTORSTORE_ADD.value,
        "VectorStore.add(chunks, embeddings) order/arity mismatch",
    ),
    (
        re.compile(
            r"(AttributeError|ImportError|TypeError).*"
            r"(knowledge_retrieval|search_knowledge_base|retrieve_knowledge|"
            r"query_knowledge_base|rag_search|retrieve_documents|search_docs|query_kb)",
            re.IGNORECASE,
        ),
        ClosedLoopSurface.SEARCH_API.value,
        "Retrieval API not pinned to search_knowledge_base",
    ),
    (
        re.compile(
            r"(AttributeError|NameError|TypeError).*"
            r"(split_text|split_into_chunks|chunk_document|create_chunks|chunk_text)",
            re.IGNORECASE,
        ),
        ClosedLoopSurface.CHUNK_TEXT_SIGNATURE.value,
        "Chunker API not pinned to chunk_text",
    ),
    (
        re.compile(
            r"assert\s+.*(?:\[source:|\[来源:|无法回答|cannot answer)",
            re.IGNORECASE,
        ),
        ClosedLoopSurface.CITATION_OR_REFUSAL.value,
        "Citation/refusal contract assertion failed — check mock↔oracle loop",
    ),
)


def classify_engineering_failure(
    stdout: str | None,
    *,
    stderr: str | None = None,
) -> dict[str, Any]:
    """Classify pytest/repair output for KB-QA engineering failures.

    ``contract_mismatch`` → fix platform heal/template (not another LLM round).
    ``business_logic`` → genuine product assertion / behavior gap.
    """
    blob = f"{stdout or ''}\n{stderr or ''}"
    if not blob.strip():
        return {
            "class": EngineeringFailureClass.UNKNOWN.value,
            "surface": None,
            "note": "empty failure output",
            "matched_patterns": [],
        }

    low = blob.casefold()
    if any(
        token in low
        for token in (
            "connection refused",
            "readtimeout",
            "docker",
            "no such container",
            "wheelhouse",
            "pip install",
            "network is unreachable",
        )
    ) and "failed" in low:
        # Prefer infrastructure when install/runtime transport dominates.
        if "===== failures =====" not in low and "failed " not in low[:500]:
            return {
                "class": EngineeringFailureClass.INFRASTRUCTURE.value,
                "surface": None,
                "note": "sandbox/dependency/transport failure",
                "matched_patterns": [],
            }

    matched: list[dict[str, str]] = []
    for pattern, surface, note in _CONTRACT_MISMATCH_PATTERNS:
        if pattern.search(blob):
            matched.append({"surface": surface, "note": note})

    if matched:
        return {
            "class": EngineeringFailureClass.CONTRACT_MISMATCH.value,
            "surface": matched[0]["surface"],
            "note": matched[0]["note"],
            "matched_patterns": matched,
        }

    if re.search(r"^FAILED\s+\S+", blob, re.MULTILINE) or "AssertionError" in blob:
        return {
            "class": EngineeringFailureClass.BUSINESS_LOGIC.value,
            "surface": None,
            "note": "assertion/behavior failure without known contract pattern",
            "matched_patterns": [],
        }

    return {
        "class": EngineeringFailureClass.UNKNOWN.value,
        "surface": None,
        "note": "unrecognized failure shape",
        "matched_patterns": [],
    }


def is_platform_fixable(classification: dict[str, Any] | None) -> bool:
    """True when heal/template should run before (or instead of) LLM repair."""
    if not isinstance(classification, dict):
        return False
    return classification.get("class") == EngineeringFailureClass.CONTRACT_MISMATCH.value
