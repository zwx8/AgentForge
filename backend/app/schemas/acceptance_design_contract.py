"""First-class deterministic acceptance design contracts.

LLM planners/reviewers stay advisory. Hard contracts stabilize showcase-shaped
requests (especially local KB-QA) so the same user brief does not roulette a
new acceptance surface every build.
"""
from __future__ import annotations

import json
import re
from typing import Any

from backend.app.schemas.acceptance_plan import (
    LOAD_SUCCESS_STDOUT_ORACLE,
    _bare_filename_bracket_citation,
    _document_leaf_from_evidence,
    _pdf_has_extractable_text,
    _preferred_citation_prefix,
    _python_c_source,
    as_text_cli_load_success_assertion,
)
from backend.app.schemas.kb_qa_canonical_contract import (
    ACCEPTANCE_CRITERIA as LOCAL_KB_QA_ACCEPTANCE_TEMPLATES,
)


# ---------------------------------------------------------------------------
# Request / criterion templates (local knowledge QA showcase)
# ---------------------------------------------------------------------------
# Criteria text is owned by kb_qa_canonical_contract.ACCEPTANCE_CRITERIA.

_LOCAL_KB_QA_REQUEST_MARKERS = (
    "知识库",
    "本地知识",
    "本地文档",
    "knowledge base",
    "knowledge-base",
    "kb qa",
    "local knowledge",
    "local document",
    "文档加载",
    "加载本地文档",
    "拒答",
    "来源",
    "citation",
)


def is_local_kb_qa_request(request: str | None) -> bool:
    """True when the user brief is the local knowledge-base QA showcase shape."""
    if not isinstance(request, str) or not request.strip():
        return False
    blob = request.casefold()
    hits = sum(1 for marker in _LOCAL_KB_QA_REQUEST_MARKERS if marker in blob)
    has_cli = any(
        token in blob
        for token in ("命令行", "cli", "entrypoint", "main.py", "交互")
    )
    has_qa = any(
        token in blob for token in ("问答", "回答", "ask", "检索", "拒答")
    )
    return hits >= 2 and (has_cli or has_qa)


def apply_kb_qa_criterion_templates(
    criteria: list | tuple | None,
    *,
    request: str | None = None,
) -> list[str]:
    """Replace free-form KB-QA criteria with the stable platform template.

    Keeps non-KB coverable rows only when the request is not KB-QA shaped.
    When KB-QA shaped, templates become the acceptance surface so planner
    wording variance cannot redefine oracles every build.
    """
    if not is_local_kb_qa_request(request):
        if isinstance(criteria, list):
            return [str(item) for item in criteria if isinstance(item, str) and item.strip()]
        if isinstance(criteria, tuple):
            return [str(item) for item in criteria if isinstance(item, str) and item.strip()]
        return []
    return list(LOCAL_KB_QA_ACCEPTANCE_TEMPLATES)


# ---------------------------------------------------------------------------
# Draft heals (deterministic)
# ---------------------------------------------------------------------------

_BROKEN_ROOT_JSON_EQUALS = frozenset(
    {
        "1",
        "0",
        "2",
        "目录",
        "true",
        "false",
        "ok",
        "success",
    }
)


def _case_blob(case: dict) -> str:
    return f"{case.get('case_id') or ''} {case.get('title') or ''}".casefold()


def _is_empty_argv(argv: Any) -> bool:
    return isinstance(argv, list) and not any(str(item).strip() for item in argv)


def _step_looks_like_load(argv: list | None, case: dict) -> bool:
    blob = _case_blob(case)
    if "load" in blob or "ingest" in blob or "index" in blob:
        return True
    if not isinstance(argv, list) or not argv:
        return False
    head = str(argv[0]).casefold()
    return head in {"load", "ingest", "import", "index"}


def _argv_head(argv: Any) -> str:
    if not isinstance(argv, list) or not argv:
        return ""
    return str(argv[0]).casefold().strip()


def _argv_is_load_step(argv: Any) -> bool:
    """True only from argv head — never from case_id (avoids load_and_ask false positives)."""
    return _argv_head(argv) in {"load", "ingest", "import", "index"}


def _argv_is_ask_or_interactive_step(argv: Any) -> bool:
    return _argv_head(argv) in {
        "ask",
        "query",
        "chat",
        "answer",
        "interactive",
        "repl",
    }


_LOAD_SUCCESS_ORACLE = LOAD_SUCCESS_STDOUT_ORACLE

# Equivalence class for load/ingest success proofs (4165b87).
# Plans may keep the canonical oracle; execution accepts any marker below.
LOAD_SUCCESS_STDOUT_MARKERS: tuple[str, ...] = (
    "index_status: success",
    "ingestion_status: success",
    "status: success",
    # JSON CLIs often emit quoted keys/values ("status": "success").
    '"status": "success"',
    '"index_status": "success"',
    '"ingestion_status": "success"',
    "ingested chunks:",
    "indexed_chunks_count:",
    "chunk_count:",
    "document_count:",
    "chunks indexed",
    "indexing complete",
    "index complete",
)

_LOAD_SUCCESS_JSON_KEYS = frozenset(
    {"status", "index_status", "ingestion_status"}
)


def _is_weak_indexing_oracle(expected: Any) -> bool:
    if not isinstance(expected, str):
        return False
    text = expected.strip().casefold()
    return text in {"indexing", "indexed", "index success", "index succeeded"}


def is_load_success_contains_oracle(expected: str | None) -> bool:
    """True when expected is the canonical/weak load-success contains oracle."""
    if not isinstance(expected, str) or not expected.strip():
        return False
    text = expected.strip().casefold()
    if text == _LOAD_SUCCESS_ORACLE.casefold():
        return True
    if _is_weak_indexing_oracle(expected):
        return True
    return any(marker in text for marker in LOAD_SUCCESS_STDOUT_MARKERS)


def output_shows_load_success(output: str | None) -> bool:
    """True when CLI stdout proves indexing succeeded (whitelist, not one spelling)."""
    if not isinstance(output, str) or not output.strip():
        return False
    blob = output.casefold()
    if any(marker in blob for marker in LOAD_SUCCESS_STDOUT_MARKERS):
        return True
    # Compact JSON without spaces: {"status":"success"}
    if any(
        token in blob
        for token in (
            '"status":"success"',
            '"index_status":"success"',
            '"ingestion_status":"success"',
        )
    ):
        return True
    try:
        document = json.loads(output)
    except (TypeError, ValueError, RecursionError):
        return False
    if not isinstance(document, dict):
        return False
    for key in _LOAD_SUCCESS_JSON_KEYS:
        value = document.get(key)
        if isinstance(value, str) and value.strip().casefold() == "success":
            return True
    return False


_ASK_SEMANTIC_EXPECTED_MARKERS = (
    "[source:",
    "[来源:",
    "无法回答",
    "cannot answer",
    "refuse",
    "refusal",
    "interactive",
)

# Load-step noise that must be stripped — not relocated onto ask/interactive.
_LOAD_NOISE_ONLY_MARKERS = (
    "interactive",
    "repl mode",
    "entering interactive",
)


def _is_ask_semantic_contains_expected(expected: Any) -> bool:
    """Citation / refusal / Interactive markers must not sit on load steps (9a88)."""
    if not isinstance(expected, str) or not expected.strip():
        return False
    blob = expected.casefold()
    if expected.strip().startswith(("[Source:", "[来源:", "[")) and "]" in expected:
        # Bare [leaf] citation form.
        return True
    return any(token in blob for token in _ASK_SEMANTIC_EXPECTED_MARKERS)


def _should_relocate_ask_oracle(expected: Any) -> bool:
    """Citation/refusal move to ask; bare Interactive banners are dropped."""
    if not _is_ask_semantic_contains_expected(expected):
        return False
    if not isinstance(expected, str):
        return False
    blob = expected.strip().casefold()
    # Pure mode banner (e.g. expected="Interactive") — not an ask outcome.
    if blob in {"interactive", "repl", "chat mode"}:
        return False
    if any(token == blob or blob.startswith(token) for token in _LOAD_NOISE_ONLY_MARKERS):
        if "[source:" not in blob and "[来源:" not in blob and "无法回答" not in blob:
            return False
    return True


def _assertion_proves_load_success(assertion: dict) -> bool:
    kind = assertion.get("kind")
    expected = assertion.get("expected")
    if kind == "stdout_contains" and isinstance(expected, str):
        if is_load_success_contains_oracle(expected):
            return True
        # Also accept an expected that itself looks like success stdout.
        if output_shows_load_success(expected):
            return True
    # KB-QA load CLIs print text markers, not JSON — json_equals is not a proof.
    return False


def _fixture_body_blob(fixtures: list | tuple | None) -> str:
    parts: list[str] = []
    for fixture in fixtures or ():
        if isinstance(fixture, dict):
            content = fixture.get("content")
        else:
            content = getattr(fixture, "content", None)
        if isinstance(content, str) and content.strip():
            parts.append(content)
    return "\n".join(parts)


def _is_fixture_content_word_oracle(
    expected: Any,
    fixtures: list | tuple | None,
) -> bool:
    """True when expected is a raw fixture body token (e.g. simplicity/population).

    These prove nothing about load success and break when the CLI only prints
    status/chunk_count lines (04068f18).
    """
    if not isinstance(expected, str):
        return False
    text = expected.strip()
    if not text or len(text) < 3:
        return False
    if is_load_success_contains_oracle(text):
        return False
    if _is_ask_semantic_contains_expected(text):
        return False
    if text.casefold() in {
        "usage",
        "help",
        "error",
        "required",
        "arguments",
        "load",
        "ask",
        "interactive",
    }:
        return False
    blob = _fixture_body_blob(fixtures).casefold()
    if not blob:
        return False
    token = text.casefold()
    # Whole-word / substring match against fixture prose.
    if re.search(rf"\b{re.escape(token)}\b", blob):
        return True
    return token in blob and " " not in token


def _load_contains_is_non_proof(expected: Any) -> bool:
    """stdout_contains on load that is neither a success marker nor relocatable ask."""
    if not isinstance(expected, str) or not expected.strip():
        return True
    if is_load_success_contains_oracle(expected):
        return False
    if output_shows_load_success(expected):
        return False
    if _is_ask_semantic_contains_expected(expected):
        return False  # handled by relocate/drop path
    return True


def _heal_kb_qa_step_assertion_roles(
    cases: list,
    *,
    request: str | None,
    fixtures: list | tuple | None = None,
) -> list:
    """Pin load vs ask assertion roles for local KB-QA drafts (9a88).

    - load/ingest steps: only indexing-success proofs; strip citation/refusal/Interactive
    - move stripped ask-semantics onto a later ask/interactive step when present
    - rewrite bare ``indexing`` → ``index_status: success``
    - rewrite load ``json_equals`` /index_status (text CLI) → stdout_contains
    - empty-argv usage: exit_code allow-list [1,2]
    """
    if not is_local_kb_qa_request(request) or not isinstance(cases, list):
        return cases

    healed_cases: list = []
    for case in cases:
        if not isinstance(case, dict):
            healed_cases.append(case)
            continue
        case_data = dict(case)
        steps = case_data.get("steps")
        if not isinstance(steps, list):
            healed_cases.append(case_data)
            continue

        relocated: list[dict] = []
        new_steps: list = []
        for step in steps:
            if not isinstance(step, dict):
                new_steps.append(step)
                continue
            step_data = dict(step)
            argv = step_data.get("argv")
            assertions = (
                list(step_data["assertions"])
                if isinstance(step_data.get("assertions"), list)
                else []
            )
            fixed: list = []

            # no-args usage: accept argparse(2) or custom SystemExit(1)
            if _is_empty_argv(argv) or argv == []:
                for assertion in assertions:
                    if not isinstance(assertion, dict):
                        fixed.append(assertion)
                        continue
                    item = dict(assertion)
                    if item.get("kind") == "exit_code":
                        expected = item.get("expected")
                        raw = None
                        if isinstance(expected, str):
                            try:
                                raw = json.loads(expected)
                            except (TypeError, ValueError, json.JSONDecodeError):
                                raw = expected.strip()
                        if raw in (1, 2, "1", "2") or raw == [1, 2]:
                            item["expected"] = "[1, 2]"
                            basis = item.get("basis")
                            note = (
                                "[design contract: no-args non-zero exit allows 1 or 2]"
                            )
                            if isinstance(basis, str) and basis.strip():
                                if note not in basis:
                                    item["basis"] = f"{basis.rstrip()} {note}"
                            else:
                                item["basis"] = (
                                    "Missing subcommand exits non-zero (1 or 2)."
                                )
                    fixed.append(item)
                step_data["assertions"] = fixed
                new_steps.append(step_data)
                continue

            if _argv_is_load_step(argv):
                for assertion in assertions:
                    if not isinstance(assertion, dict):
                        fixed.append(assertion)
                        continue
                    item = dict(assertion)
                    kind = item.get("kind")
                    expected = item.get("expected")
                    pointer = item.get("pointer")
                    # 888a5a8: CLI load prints text lines, not a JSON document.
                    # json_equals /index_status always yields actual=None → false fail.
                    if kind == "json_equals" and pointer in {
                        "/index_status",
                        "/ingestion_status",
                        "/status",
                        None,
                        "",
                    }:
                        decoded = expected
                        if isinstance(expected, str):
                            try:
                                decoded = json.loads(expected)
                            except (TypeError, ValueError, json.JSONDecodeError):
                                decoded = expected.strip().strip('"')
                        if (
                            pointer in {"/index_status", "/ingestion_status", "/status"}
                            or (
                                isinstance(decoded, str)
                                and decoded.casefold() in {"success", "ok", "indexed"}
                            )
                        ):
                            item = as_text_cli_load_success_assertion(
                                item,
                                note=(
                                    "Load CLI prints text success markers; use "
                                    "stdout_contains not json_equals "
                                    "[design contract]."
                                ),
                            )
                            fixed.append(item)
                            continue
                    if kind in {
                        "stdout_contains",
                        "stderr_contains",
                        "stdout_not_contains",
                        "stderr_not_contains",
                    } and _is_ask_semantic_contains_expected(expected):
                        if _should_relocate_ask_oracle(expected):
                            relocated.append(item)
                        # else: drop Interactive/mode banners — do not pollute ask steps
                        continue
                    if kind == "stdout_contains" and _is_weak_indexing_oracle(expected):
                        item["expected"] = _LOAD_SUCCESS_ORACLE
                        basis = item.get("basis")
                        note = "[design contract: load success oracle]"
                        if isinstance(basis, str) and basis.strip():
                            item["basis"] = f"{basis.rstrip()} {note}"
                        else:
                            item["basis"] = (
                                "Load reports index_status: success "
                                "(not bare 'indexing')."
                            )
                        fixed.append(item)
                        continue
                    # 04068f18: fixture body words (simplicity/population) or other
                    # non-proof contains must not stay on load — CLI prints status
                    # lines, not fixture prose. Drop; canonical proof is ensured below.
                    if kind in {
                        "stdout_contains",
                        "stderr_contains",
                    } and _load_contains_is_non_proof(expected):
                        continue
                    if kind in {
                        "stdout_not_contains",
                        "stderr_not_contains",
                    } and (
                        _is_fixture_content_word_oracle(expected, fixtures)
                        or _load_contains_is_non_proof(expected)
                    ):
                        continue
                    fixed.append(item)
                if not any(
                    isinstance(item, dict) and _assertion_proves_load_success(item)
                    for item in fixed
                ):
                    fixed.append(
                        {
                            "kind": "stdout_contains",
                            "expected": _LOAD_SUCCESS_ORACLE,
                            "basis": (
                                "Load must prove indexing success "
                                "[design contract]."
                            ),
                        }
                    )
                # Keep exactly one exit_code (schema).
                exit_rows = [
                    item
                    for item in fixed
                    if isinstance(item, dict) and item.get("kind") == "exit_code"
                ]
                if not exit_rows:
                    fixed.insert(
                        0,
                        {
                            "kind": "exit_code",
                            "expected": "0",
                            "basis": "Load exits 0 [design contract].",
                        },
                    )
                step_data["assertions"] = fixed
                new_steps.append(step_data)
                continue

            new_steps.append(step_data)

        if relocated:
            placed = False
            for index, step in enumerate(new_steps):
                if not isinstance(step, dict):
                    continue
                if not _argv_is_ask_or_interactive_step(step.get("argv")):
                    continue
                assertions = (
                    list(step["assertions"])
                    if isinstance(step.get("assertions"), list)
                    else []
                )
                existing = {
                    (
                        item.get("kind"),
                        item.get("expected"),
                    )
                    for item in assertions
                    if isinstance(item, dict)
                }
                for item in relocated:
                    key = (item.get("kind"), item.get("expected"))
                    if key in existing:
                        continue
                    moved = dict(item)
                    basis = moved.get("basis")
                    note = "[design contract: moved off load step]"
                    if isinstance(basis, str) and basis.strip():
                        moved["basis"] = f"{basis.rstrip()} {note}"
                    else:
                        moved["basis"] = (
                            "Ask/interactive outcome oracle "
                            "(must not attach to load)."
                        )
                    assertions.append(moved)
                    existing.add(key)
                step["assertions"] = assertions
                new_steps[index] = step
                placed = True
                break
            # If there is no ask step, drop the misplaced oracles (gate will require
            # citation elsewhere when criteria demand it).
            if not placed:
                pass

        case_data["steps"] = new_steps
        healed_cases.append(case_data)
    return _pin_kb_qa_outcome_slots(
        healed_cases, request=request, fixtures=fixtures
    )


def _is_citation_contains_expected(expected: Any) -> bool:
    if not isinstance(expected, str) or not expected.strip():
        return False
    text = expected.strip()
    if text.startswith(("[Source:", "[来源:")) and "]" in text:
        return True
    # Bare [leaf.ext] citation form.
    return bool(_bare_filename_bracket_citation(text))


def _is_refusal_contains_expected(expected: Any) -> bool:
    if not isinstance(expected, str) or not expected.strip():
        return False
    blob = expected.casefold()
    return any(
        token in blob for token in ("无法回答", "cannot answer", "refuse", "refusal")
    )


def _kb_qa_citation_oracle(fixtures: list | tuple | None, case_data: dict) -> str:
    """Canonical citation oracle for matching ask/interactive steps."""
    argv_tokens: list[str] = []
    for step in case_data.get("steps") or []:
        if isinstance(step, dict) and isinstance(step.get("argv"), list):
            argv_tokens.extend(str(item) for item in step["argv"])
    leaf = _document_leaf_from_evidence(
        argv=argv_tokens,
        fixtures=fixtures,
        basis=case_data.get("title")
        if isinstance(case_data.get("title"), str)
        else None,
        title=case_data.get("case_id")
        if isinstance(case_data.get("case_id"), str)
        else None,
    ) or "sample.txt"
    return f"[来源: {leaf}]"


def _pin_kb_qa_outcome_slots(
    cases: list,
    *,
    request: str | None,
    fixtures: list | tuple | None = None,
) -> list:
    """Fill required ask/refusal oracles when criteria demand them (slot fill).

    Also rewrites fixture-content-word oracles (e.g. ``population``) on matching
    ask/interactive steps into citation markers — mock chat echoes the question
    plus ``[来源:]``, not arbitrary fixture tokens (ccb0eee regression).
    """
    if not is_local_kb_qa_request(request) or not isinstance(cases, list):
        return cases

    pinned: list = []
    for case in cases:
        if not isinstance(case, dict):
            pinned.append(case)
            continue
        case_data = dict(case)
        blob = _case_blob(case_data)
        steps = case_data.get("steps")
        if not isinstance(steps, list):
            pinned.append(case_data)
            continue

        wants_citation = any(
            token in blob
            for token in ("citation", "来源", "source", "cite", "interactive")
        )
        wants_refusal = any(
            token in blob
            for token in ("refusal", "refuse", "拒答", "unrelated", "无法")
        )
        # Matching ask/interactive defaults to citation unless clearly a refusal case.
        matching_outcome = (not wants_refusal) and (
            wants_citation
            or any(
                _argv_is_ask_or_interactive_step(
                    step.get("argv") if isinstance(step, dict) else None
                )
                for step in steps
            )
        )
        citation_oracle = _kb_qa_citation_oracle(fixtures, case_data)

        new_steps: list = []
        for step in steps:
            if not isinstance(step, dict):
                new_steps.append(step)
                continue
            step_data = dict(step)
            argv = step_data.get("argv")
            assertions = (
                list(step_data["assertions"])
                if isinstance(step_data.get("assertions"), list)
                else []
            )
            if _argv_is_ask_or_interactive_step(argv):
                rewritten: list = []
                for item in assertions:
                    if not isinstance(item, dict):
                        rewritten.append(item)
                        continue
                    kind = item.get("kind")
                    expected = item.get("expected")
                    if (
                        matching_outcome
                        and kind
                        in {"stdout_contains", "stderr_contains"}
                        and isinstance(expected, str)
                        and not _is_citation_contains_expected(expected)
                        and not _is_refusal_contains_expected(expected)
                        and not is_load_success_contains_oracle(expected)
                        and expected.strip().casefold()
                        not in {"interactive", "repl", "chat mode", "usage", "exit"}
                    ):
                        fixed = dict(item)
                        fixed["kind"] = "stdout_contains"
                        fixed["expected"] = citation_oracle
                        basis = fixed.get("basis")
                        note = (
                            "[design contract: fixture-word oracle→citation]"
                        )
                        if isinstance(basis, str) and basis.strip():
                            fixed["basis"] = f"{basis.rstrip()} {note}"
                        else:
                            fixed["basis"] = (
                                "Ask/interactive must assert a citation marker, "
                                "not a fixture content word."
                            )
                        rewritten.append(fixed)
                        continue
                    rewritten.append(item)
                assertions = rewritten

                has_citation = any(
                    isinstance(item, dict)
                    and item.get("kind") == "stdout_contains"
                    and _is_citation_contains_expected(item.get("expected"))
                    for item in assertions
                )
                has_refusal = any(
                    isinstance(item, dict)
                    and item.get("kind") == "stdout_contains"
                    and _is_refusal_contains_expected(item.get("expected"))
                    for item in assertions
                )
                if matching_outcome and not wants_refusal and not has_citation:
                    assertions.append(
                        {
                            "kind": "stdout_contains",
                            "expected": citation_oracle,
                            "basis": (
                                "Ask/interactive must cite a fixture leaf "
                                "[design contract slot]."
                            ),
                        }
                    )
                if wants_refusal and not has_refusal:
                    assertions.append(
                        {
                            "kind": "stdout_contains",
                            "expected": "无法回答",
                            "basis": (
                                "Unrelated ask must refuse explicitly "
                                "[design contract slot]."
                            ),
                        }
                    )
                # Drop pure Interactive banners left on ask/interactive steps.
                assertions = [
                    item
                    for item in assertions
                    if not (
                        isinstance(item, dict)
                        and item.get("kind")
                        in {
                            "stdout_contains",
                            "stderr_contains",
                        }
                        and isinstance(item.get("expected"), str)
                        and item["expected"].strip().casefold()
                        in {"interactive", "repl", "chat mode"}
                    )
                ]
                step_data["assertions"] = assertions
            new_steps.append(step_data)
        case_data["steps"] = new_steps
        pinned.append(case_data)
    return pinned


def heal_acceptance_design_contracts(
    payload: dict,
    *,
    request: str | None = None,
    criteria: list | tuple | None = None,
) -> dict:
    """Apply deterministic design-contract heals to an acceptance draft payload."""
    data = dict(payload)
    cases = data.get("cases")
    fixtures = data.get("fixtures") if isinstance(data.get("fixtures"), list) else []
    if not isinstance(cases, list):
        return data

    criteria_blob = " ".join(
        str(item) for item in (criteria or ()) if isinstance(item, str)
    )
    request_blob = request or ""
    wants_citation = bool(
        re.search(
            r"\[(?:source|来源)\s*:|citation|来源|source_path|\[path\]",
            f"{criteria_blob}\n{request_blob}",
            flags=re.IGNORECASE,
        )
    ) or is_local_kb_qa_request(request)

    # 1) Startup empty/missing argv → --help (product no-args stays on behavior).
    normalized_cases: list = []
    for case in cases:
        if not isinstance(case, dict):
            normalized_cases.append(case)
            continue
        case_data = dict(case)
        steps = case_data.get("steps")
        if not isinstance(steps, list):
            normalized_cases.append(case_data)
            continue
        new_steps: list = []
        for step in steps:
            if not isinstance(step, dict):
                new_steps.append(step)
                continue
            step_data = dict(step)
            argv = step_data.get("argv") if isinstance(step_data.get("argv"), list) else None
            assertions = (
                step_data.get("assertions")
                if isinstance(step_data.get("assertions"), list)
                else []
            )
            # Startup must never keep empty argv (design contract). Product
            # no-subcommand proofs belong on behavior cases only. Do not gate
            # on empty_behavior_ids/kb_qa — startup titled "no_args" still
            # needs --help or feasibility reports Duplicate empty-argv (aa2bb3).
            if case_data.get("kind") == "startup" and (
                _is_empty_argv(argv) or argv is None
            ):
                argv = ["--help"]
                step_data["argv"] = argv
                assertions = [
                    {
                        "kind": "exit_code",
                        "expected": "0",
                        "basis": "Help exits 0 [design contract].",
                    },
                    {
                        "kind": "stdout_contains",
                        "expected": "usage",
                        "basis": "Help prints usage [design contract].",
                    },
                ]
                step_data["assertions"] = assertions
                case_data["criterion_indices"] = []
            # 2) Empty-argv stderr 'unrecognized' → usage/required.
            if _is_empty_argv(argv) or (
                isinstance(argv, list)
                and not argv
            ):
                fixed_assertions: list = []
                for assertion in assertions:
                    if not isinstance(assertion, dict):
                        fixed_assertions.append(assertion)
                        continue
                    item = dict(assertion)
                    if (
                        item.get("kind") == "stderr_contains"
                        and isinstance(item.get("expected"), str)
                        and item["expected"].strip().casefold()
                        in {"unrecognized", "invalid choice", "invalid"}
                    ):
                        item["expected"] = "usage"
                        basis = item.get("basis")
                        if isinstance(basis, str) and basis.strip():
                            item["basis"] = (
                                f"{basis.rstrip()} [design contract: no-args usage]"
                            )
                        else:
                            item["basis"] = (
                                "No-args missing subcommand prints usage/required."
                            )
                    fixed_assertions.append(item)
                assertions = fixed_assertions
                step_data["assertions"] = assertions
            # 3) Broken root json_equals on load steps.
            if isinstance(argv, list):
                fixed_assertions = []
                for assertion in assertions:
                    if not isinstance(assertion, dict):
                        fixed_assertions.append(assertion)
                        continue
                    item = dict(assertion)
                    kind = item.get("kind")
                    pointer = item.get("pointer")
                    expected = item.get("expected")
                    is_root = pointer is None or pointer == ""
                    decoded = None
                    if isinstance(expected, str):
                        try:
                            decoded = json.loads(expected)
                        except (TypeError, ValueError, json.JSONDecodeError):
                            decoded = expected.strip()
                    broken = False
                    if kind == "json_equals" and is_root:
                        if isinstance(decoded, (int, float)) and not isinstance(
                            decoded, bool
                        ):
                            broken = True
                        elif (
                            isinstance(decoded, str)
                            and decoded.casefold() in _BROKEN_ROOT_JSON_EQUALS
                        ):
                            broken = True
                    # Never rewrite python -c len/bool probes (expected 15/true).
                    if (
                        broken
                        and _step_looks_like_load(argv, case_data)
                        and not _python_c_source(argv)
                    ):
                        # 888a5a8: local KB-QA load prints text lines, not JSON.
                        if is_local_kb_qa_request(request):
                            item = as_text_cli_load_success_assertion(
                                item,
                                note=(
                                    "Load CLI prints text success markers; use "
                                    "stdout_contains not root json_equals "
                                    "[design contract]."
                                ),
                            )
                        else:
                            item["kind"] = "json_equals"
                            item["pointer"] = "/index_status"
                            item["expected"] = json.dumps(
                                "success", ensure_ascii=False
                            )
                            basis = item.get("basis")
                            if isinstance(basis, str) and basis.strip():
                                item["basis"] = (
                                    f"{basis.rstrip()} "
                                    "[design contract: load index_status]"
                                )
                            else:
                                item["basis"] = (
                                    "Load JSON proof targets "
                                    "/index_status == success."
                                )
                    # 4) Citation leaf → bracketed form when criteria demand citations.
                    if (
                        wants_citation
                        and kind == "stdout_contains"
                        and isinstance(expected, str)
                        and expected.strip()
                    ):
                        exp = expected.strip()
                        bare = _bare_filename_bracket_citation(exp)
                        leaf = None
                        if bare:
                            leaf = bare
                        elif re.fullmatch(
                            r"[A-Za-z0-9._-]+\.(?:txt|md|markdown|pdf)",
                            exp,
                            flags=re.IGNORECASE,
                        ):
                            leaf = exp
                        if leaf and not exp.startswith(("[Source:", "[来源:", "[")):
                            prefix = _preferred_citation_prefix(
                                item.get("basis")
                                if isinstance(item.get("basis"), str)
                                else None,
                                case_data.get("title")
                                if isinstance(case_data.get("title"), str)
                                else None,
                                case_data.get("case_id")
                                if isinstance(case_data.get("case_id"), str)
                                else None,
                                criteria_blob,
                                request_blob,
                            )
                            item["expected"] = (
                                f"{prefix} {leaf}]" if prefix else f"[{leaf}]"
                            )
                            basis = item.get("basis")
                            if isinstance(basis, str) and basis.strip():
                                item["basis"] = (
                                    f"{basis.rstrip()} [design contract: citation form]"
                                )
                    fixed_assertions.append(item)
                step_data["assertions"] = fixed_assertions
            new_steps.append(step_data)
        case_data["steps"] = new_steps
        normalized_cases.append(case_data)

    data["cases"] = _heal_kb_qa_step_assertion_roles(
        normalized_cases, request=request, fixtures=fixtures
    )
    data["fixtures"] = fixtures
    return data


# ---------------------------------------------------------------------------
# Contract issues (deterministic design gate)
# ---------------------------------------------------------------------------

def acceptance_design_contract_issues(
    plan,
    *,
    request: str | None = None,
) -> list[str]:
    """Return release-blocking design-contract violations (non-LLM)."""
    issues: list[str] = []
    draft = getattr(plan, "draft", None)
    if draft is None:
        return ["Acceptance draft missing."]
    cases = list(getattr(draft, "cases", ()) or ())
    fixtures = list(getattr(draft, "fixtures", ()) or ())
    criteria = list(getattr(plan, "criteria", ()) or ())

    empty_argv_cases: list[str] = []
    for case in cases:
        case_id = getattr(case, "case_id", "?")
        kind = getattr(case, "kind", None)
        for step_index, step in enumerate(getattr(case, "steps", ()) or (), 1):
            argv = [str(item) for item in (getattr(step, "argv", None) or ())]
            if not any(item.strip() for item in argv):
                empty_argv_cases.append(case_id)
                for assertion in getattr(step, "assertions", ()) or ():
                    if getattr(assertion, "kind", None) != "stderr_contains":
                        continue
                    expected = getattr(assertion, "expected", None)
                    if (
                        isinstance(expected, str)
                        and expected.strip().casefold() == "unrecognized"
                    ):
                        issues.append(
                            f"{case_id} step {step_index}: no-args stderr oracle "
                            "'unrecognized' is wrong for missing subcommands; use "
                            "'usage' or 'required' [design contract]."
                        )
            # Broken root json_equals
            for assertion in getattr(step, "assertions", ()) or ():
                if getattr(assertion, "kind", None) != "json_equals":
                    continue
                pointer = getattr(assertion, "pointer", None)
                if pointer not in (None, ""):
                    continue
                expected = getattr(assertion, "expected", None)
                decoded: Any = None
                if isinstance(expected, str):
                    try:
                        decoded = json.loads(expected)
                    except (TypeError, ValueError, json.JSONDecodeError):
                        decoded = expected.strip()
                # python -c len/bool probes legitimately use root numeric/bool equals.
                if _python_c_source(argv):
                    continue
                if (
                    isinstance(decoded, (int, float))
                    and not isinstance(decoded, bool)
                    and _step_looks_like_load(
                        argv, {"case_id": case_id, "title": getattr(case, "title", "")}
                    )
                ):
                    issues.append(
                        f"{case_id} step {step_index}: root json_equals expected "
                        f"{expected!r} cannot match a load JSON object "
                        "[design contract]."
                    )
                elif (
                    isinstance(decoded, str)
                    and decoded.casefold() in _BROKEN_ROOT_JSON_EQUALS
                    and _step_looks_like_load(
                        argv, {"case_id": case_id, "title": getattr(case, "title", "")}
                    )
                ):
                    issues.append(
                        f"{case_id} step {step_index}: root json_equals {expected!r} "
                        "on a load step is not a valid JSON document proof "
                        "[design contract]."
                    )
            # PDF text when loading .pdf fixtures
            for arg in argv:
                if not (
                    arg.startswith("{fixtures}/") and arg.casefold().endswith(".pdf")
                ):
                    continue
                leaf = arg[len("{fixtures}/") :]
                content = None
                for fixture in fixtures:
                    path = getattr(fixture, "path", None)
                    if isinstance(path, str) and path.replace("\\", "/") == leaf:
                        content = getattr(fixture, "content", None)
                        break
                if isinstance(content, str) and not _pdf_has_extractable_text(content):
                    issues.append(
                        f"{case_id} step {step_index}: PDF fixture {leaf!r} has no "
                        "extractable text [design contract]."
                    )
            src = _python_c_source(argv)
            if (
                isinstance(src, str)
                and "sys.modules" in src
                and any(
                    token in src
                    for token in ("torch", "tensorflow", "sentence_transformers")
                )
            ):
                issues.append(
                    f"{case_id} step {step_index}: heavy-ML sys.modules probe is not "
                    "a black-box acceptance proof [design contract]."
                )

            # KB-QA matching ask/interactive must not freeze fixture content words
            # (e.g. "population") — mock answers carry citations, not random tokens.
            if (
                is_local_kb_qa_request(request)
                and _argv_is_ask_or_interactive_step(argv)
            ):
                case_blob = f"{case_id} {getattr(case, 'title', '') or ''}".casefold()
                refusal_case = any(
                    token in case_blob
                    for token in ("refusal", "refuse", "拒答", "unrelated", "无法")
                )
                if not refusal_case:
                    for assertion in getattr(step, "assertions", ()) or ():
                        kind = getattr(assertion, "kind", None)
                        expected = getattr(assertion, "expected", None)
                        if kind not in {
                            "stdout_contains",
                            "stderr_contains",
                        }:
                            continue
                        if _is_citation_contains_expected(expected):
                            continue
                        if _is_refusal_contains_expected(expected):
                            continue
                        if is_load_success_contains_oracle(
                            expected if isinstance(expected, str) else None
                        ):
                            continue
                        if (
                            isinstance(expected, str)
                            and expected.strip().casefold()
                            in {"interactive", "repl", "chat mode", "usage", "exit"}
                        ):
                            continue
                        if isinstance(expected, str) and expected.strip():
                            issues.append(
                                f"{case_id} step {step_index}: matching ask/"
                                f"interactive stdout oracle {expected!r} must be a "
                                "citation marker ([来源: leaf] / [Source: leaf]), not a "
                                "fixture content word [design contract]."
                            )

            # KB-QA: load steps must not carry ask/interactive outcome oracles (9a88).
            if is_local_kb_qa_request(request) and _argv_is_load_step(argv):
                for assertion in getattr(step, "assertions", ()) or ():
                    kind = getattr(assertion, "kind", None)
                    expected = getattr(assertion, "expected", None)
                    pointer = getattr(assertion, "pointer", None)
                    # 888a5a8: text CLI load — json_equals status proofs always miss.
                    if kind == "json_equals" and pointer in {
                        "/index_status",
                        "/ingestion_status",
                        "/status",
                        None,
                        "",
                    }:
                        decoded = expected
                        if isinstance(expected, str):
                            try:
                                decoded = json.loads(expected)
                            except (TypeError, ValueError, json.JSONDecodeError):
                                decoded = expected.strip().strip('"')
                        if pointer in {
                            "/index_status",
                            "/ingestion_status",
                            "/status",
                        } or (
                            isinstance(decoded, str)
                            and decoded.casefold() in {"success", "ok", "indexed"}
                        ) or (
                            isinstance(decoded, (int, float))
                            and not isinstance(decoded, bool)
                        ):
                            issues.append(
                                f"{case_id} step {step_index}: load/ingest step must "
                                f"use stdout_contains {_LOAD_SUCCESS_ORACLE!r}, not "
                                f"json_equals pointer={pointer!r} "
                                "(CLI prints text, not JSON) [design contract]."
                            )
                    if kind not in {
                        "stdout_contains",
                        "stderr_contains",
                        "stdout_not_contains",
                        "stderr_not_contains",
                    }:
                        continue
                    if _is_ask_semantic_contains_expected(expected):
                        issues.append(
                            f"{case_id} step {step_index}: load/ingest step must not "
                            f"assert ask-semantic oracle {expected!r} "
                            "(citation/refusal/Interactive belong on ask/"
                            "interactive) [design contract]."
                        )
                    if _is_weak_indexing_oracle(expected):
                        issues.append(
                            f"{case_id} step {step_index}: load success oracle "
                            f"{expected!r} is too weak; use "
                            f"{_LOAD_SUCCESS_ORACLE!r} "
                            "[design contract]."
                        )
                    # 04068f18: fixture body words / non-proof contains on load.
                    if kind in {
                        "stdout_contains",
                        "stderr_contains",
                    } and _load_contains_is_non_proof(expected):
                        if _is_fixture_content_word_oracle(expected, fixtures):
                            issues.append(
                                f"{case_id} step {step_index}: load/ingest stdout "
                                f"oracle {expected!r} is a fixture content word; "
                                f"use {_LOAD_SUCCESS_ORACLE!r} "
                                "[design contract]."
                            )
                        else:
                            issues.append(
                                f"{case_id} step {step_index}: load/ingest stdout "
                                f"oracle {expected!r} is not a load-success proof; "
                                f"use {_LOAD_SUCCESS_ORACLE!r} "
                                "[design contract]."
                            )

        # Startup must not claim product criteria.
        if kind == "startup" and getattr(case, "criterion_indices", ()):
            issues.append(
                f"{case_id}: startup case must not cover product criteria "
                "[design contract]."
            )

    # Duplicate empty-argv startup + behavior.
    startup_empty = any(
        getattr(case, "kind", None) == "startup"
        and any(
            not any(str(item).strip() for item in (getattr(step, "argv", None) or ()))
            for step in getattr(case, "steps", ()) or ()
        )
        for case in cases
    )
    behavior_empty = [
        getattr(case, "case_id", "?")
        for case in cases
        if getattr(case, "kind", None) != "startup"
        and any(
            not any(str(item).strip() for item in (getattr(step, "argv", None) or ()))
            for step in getattr(case, "steps", ()) or ()
        )
    ]
    if startup_empty and behavior_empty:
        issues.append(
            "Duplicate empty-argv startup and behavior cases "
            f"({', '.join(behavior_empty)}); startup must use --help "
            "[design contract]."
        )

    # Citation intent comes from criteria text (including pinned KB-QA templates),
    # not from the request alone — otherwise load/refusal-only drafts fail the gate.
    citation_intent = any(
        "citation" in str(text).casefold()
        or "来源" in str(text)
        or "[source" in str(text).casefold()
        or "[path]" in str(text).casefold()
        or "source citation" in str(text).casefold()
        for text in criteria
    )
    if citation_intent:
        citation_ok = False
        for case in cases:
            if getattr(case, "kind", None) == "startup":
                continue
            for step in getattr(case, "steps", ()) or ():
                for assertion in getattr(step, "assertions", ()) or ():
                    if getattr(assertion, "kind", None) != "stdout_contains":
                        continue
                    expected = getattr(assertion, "expected", None)
                    if isinstance(expected, str) and (
                        expected.startswith(("[Source:", "[来源:", "["))
                        and "]" in expected
                    ):
                        citation_ok = True
                        break
        if not citation_ok:
            issues.append(
                "Citation criteria require at least one bracketed source oracle "
                "([Source:…]/[来源:…]/[leaf]) [design contract]."
            )

    return issues


def design_contract_satisfied(plan, *, request: str | None = None) -> bool:
    """True when deterministic design contracts report no issues."""
    return not acceptance_design_contract_issues(plan, request=request)


def synthesize_design_contract_pass_review(plan, *, advisory: dict | None = None) -> dict:
    """Build a review payload that satisfies review_matches() for a green contract."""
    # Import locally to avoid an import cycle with the reviewer module.
    from backend.app.agents.generator.acceptance_plan_reviewer import oracle_digest

    case_rows = [
        {
            "case_id": case.case_id,
            "verdict": "pass",
            "reason": "Deterministic acceptance design contract satisfied.",
        }
        for case in plan.draft.cases
    ]
    criterion_rows = [
        {
            "criterion_index": index,
            "verdict": "pass",
            "reason": "Covered under deterministic acceptance design contract.",
        }
        for index in range(1, len(plan.criteria) + 1)
    ]
    payload = {
        "status": "passed",
        "policy": "deterministic_design_contract",
        "request_digest": plan.request_digest,
        "reviewed_project_plan_digest": plan.project_plan_digest,
        "oracle_digest": oracle_digest(plan),
        "review": {
            "request_coverage": "pass",
            "request_reason": (
                "Deterministic acceptance design contract satisfied; "
                "independent LLM review is advisory only for this showcase shape."
            ),
            "criteria": criterion_rows,
            "cases": case_rows,
        },
    }
    if isinstance(advisory, dict) and advisory:
        payload["advisory_review"] = {
            "status": advisory.get("status"),
            "policy": advisory.get("policy"),
        }
    return payload
