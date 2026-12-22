"""Bounded business repair, using frozen acceptance oracles and existing code repair."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

from backend.app.agents.generator.checkpoint import fingerprint
from backend.app.agents.generator.generated_file_validator import (
    acceptance_stderr_shows_readonly_vector_store,
    apply_writable_vector_store_heals,
)
from backend.app.agents.generator.runtime_repair_context import RuntimeRepairContext
from backend.app.agents.generator.runtime_repair_service import RuntimeRepairService
from backend.app.llm.base import LLMConnectionError, LLMResponseError
from backend.app.sandbox.acceptance_failure_classifier import AcceptanceFailureClassifier, FailureCategory
from backend.app.sandbox.test_runner import ProjectTestRunner, ProjectTestReport
from backend.app.schemas.acceptance_plan import _argv_suggests_embedding_or_rag_cli
from backend.app.schemas.acceptance_report import AcceptanceReport, AcceptanceStatus


def acceptance_binding_valid(plan, files, report: AcceptanceReport) -> bool:
    return (
        report.project_name == plan.project_name
        and report.acceptance_plan_digest == fingerprint(plan.model_dump(mode="json"))
        and report.project_digest == fingerprint(files)
        and report.expected_case_ids == tuple(c.case_id for c in plan.draft.cases)
    )


def complete_evidence(plan, report: AcceptanceReport) -> bool:
    """Bind every result to the frozen case, step and assertion shape."""
    if len(report.cases) != len(plan.draft.cases) or report.blocked_reason is not None:
        return False
    cases = {c.case_id: c for c in report.cases}
    if len(cases) != len(report.cases):
        return False
    for case in plan.draft.cases:
        actual = cases.get(case.case_id)
        if (actual is None or actual.blocked_reason is not None or
            actual.expected_step_count != len(case.steps) or len(actual.steps) != len(case.steps)):
            return False
        for index, (step, observed) in enumerate(zip(case.steps, actual.steps), 1):
            if (observed.step_index != index or observed.blocked_reason is not None or
                len(observed.assertions) != len(step.assertions)):
                return False
            if any((a.kind, a.pointer, a.expected) != (b.kind, b.pointer, b.expected)
                   for a, b in zip(step.assertions, observed.assertions)):
                return False
    return True


def repair_evidence(plan, files, report: AcceptanceReport) -> tuple[dict, ...]:
    """Conservatively authorize only complete deterministic business mismatches.

    Exclude timeouts, model-driven failures, uncertain evidence and truncated output.
    Only failed assertion summaries are disclosed to the repair model, never the
    full independent plan or passing oracle set.
    """
    if (report.status != AcceptanceStatus.FAILED or
        report.failure_classification != FailureCategory.BUSINESS_FAILURE or
        not acceptance_binding_valid(plan, files, report) or not complete_evidence(plan, report)):
        return ()
    cases = {c.case_id: c for c in report.cases}
    failures = []
    for case in plan.draft.cases:
        actual = cases[case.case_id]
        if actual.status not in (AcceptanceStatus.PASSED, AcceptanceStatus.FAILED):
            return ()
        for step, observed in zip(case.steps, actual.steps):
            if observed.status not in (AcceptanceStatus.PASSED, AcceptanceStatus.FAILED):
                return ()
            if any(a.status not in (AcceptanceStatus.PASSED, AcceptanceStatus.FAILED) for a in observed.assertions):
                return ()
            if observed.status != AcceptanceStatus.FAILED:
                continue
            diagnostic = observed.diagnostics or {}
            evidence = diagnostic.get("evidence")
            # Startup / requires_model failures are not business-repair evidence —
            # skip that case, but do not abort authorization for sibling cases.
            if case.kind == "startup" or case.requires_model:
                continue
            if (
                not isinstance(evidence, dict)
                or type(diagnostic.get("exit_code")) is not int
                or diagnostic.get("exit_code") in (90, 91, 126, 127)
                or diagnostic.get("timed_out") is not False
                or diagnostic.get("stdout_truncated") is not False
                or diagnostic.get("stderr_truncated") is not False
                or diagnostic.get("error_category") is not None
                or evidence.get("timed_out") is not False
                or evidence.get("exit_code") != diagnostic.get("exit_code")
                or AcceptanceFailureClassifier.classify(
                    status="failed", diagnostics=diagnostic
                )
                != FailureCategory.BUSINESS_FAILURE
            ):
                return ()
            for field in ("stdout", "stderr"):
                item = evidence.get(field)
                if not isinstance(item, dict) or item.get("truncated") is not False:
                    return ()
            for assertion, result in zip(step.assertions, observed.assertions):
                if result.status != AcceptanceStatus.FAILED:
                    continue
                failures.append({
                    "criterion": [plan.criteria[i-1] for i in case.criterion_indices],
                    "case_id": case.case_id, "step_index": observed.step_index,
                    "argv": list(step.argv), "stdin": step.stdin,
                    "kind": assertion.kind, "pointer": assertion.pointer,
                    "expected": assertion.expected, "tolerance": assertion.tolerance,
                    "actual": result.actual, "message": result.message,
                    "exit_code": diagnostic["exit_code"],
                    "stdout_preview": evidence["stdout"].get("preview", ""),
                    "stderr_preview": evidence["stderr"].get("preview", ""),
                })
    return tuple(failures)


_PROTOCOL_HINTS = (
    "chat/completions",
    "/v1/",
    "/api/chat",
    "Route forbidden",
    "403",
    "Model provider returned HTTP",
    "Unable to communicate with model provider",
    "Connection refused",
)


def _looks_like_client_protocol_error(
    diagnostic: dict,
    *,
    blocked_reason: str | None = None,
) -> bool:
    """True when the target likely missed or mis-addressed the local model gateway.

    Relay/environment failures stay excluded. Zero successful chat calls with a
    harness 'no model interaction' block (or protocol hints / 403) are treated as
    repairable client wiring bugs.
    """
    gateway = diagnostic.get("model_gateway")
    if not isinstance(gateway, dict):
        return False
    if gateway.get("relay_error"):
        return False
    events = gateway.get("events") or []
    calls = gateway.get("model_calls", 0)
    if type(calls) is not int:
        calls = 0
    if calls != 0:
        # At least one successful chat already happened — not a wiring miss.
        return False
    if any(
        isinstance(event, dict) and event.get("status") in {400, 403, 404, 422}
        for event in events
    ):
        # Agent reached the relay but used a bad route/body — client wiring bug.
        return True
    reason = (blocked_reason or "").casefold()
    if "no model interaction" in reason or "model gateway failed" in reason:
        return True
    evidence = diagnostic.get("evidence") or {}
    blobs = []
    for field in ("stdout", "stderr"):
        item = evidence.get(field) if isinstance(evidence, dict) else None
        if isinstance(item, dict):
            blobs.append(str(item.get("preview") or ""))
    text = "\n".join(blobs)
    return any(hint in text for hint in _PROTOCOL_HINTS)


def _stderr_shows_embedding_connection_refused(diagnostic: dict) -> bool:
    """True when the agent tried local embeddings but nothing listened (mis-labeled case)."""
    evidence = diagnostic.get("evidence") if isinstance(diagnostic, dict) else None
    if not isinstance(evidence, dict):
        return False
    stderr = evidence.get("stderr")
    preview = ""
    if isinstance(stderr, dict):
        preview = str(stderr.get("preview") or "")
    blob = preview.casefold()
    if "connection refused" not in blob:
        return False
    return any(
        token in blob
        for token in ("/v1/embeddings", "/api/embeddings", "/api/embed", "get_embedding", "embedding")
    )


def protocol_client_repair_evidence(plan, files, report: AcceptanceReport) -> tuple[dict, ...]:
    """Authorize limited repair when requires_model cases fail due to client routing bugs.

    Environment failures (relay down) stay unrepairable. OpenAI vs Ollama path
    mismatches, missing base URL wiring, or zero successful model calls with a
    harness no-interaction block are repairable. Also covers RAG CLIs that hit
    Connection refused because requires_model was incorrectly left false.
    """
    if not acceptance_binding_valid(plan, files, report) or report.blocked_reason is not None:
        return ()
    if len(report.cases) != len(plan.draft.cases):
        return ()
    cases = {c.case_id: c for c in report.cases}
    failures = []
    for case in plan.draft.cases:
        actual = cases.get(case.case_id)
        if actual is None or actual.status not in (AcceptanceStatus.FAILED, AcceptanceStatus.BLOCKED):
            continue
        for step, observed in zip(case.steps, actual.steps):
            if observed.status not in (AcceptanceStatus.FAILED, AcceptanceStatus.BLOCKED):
                continue
            diagnostic = observed.diagnostics or {}
            rag_step = _argv_suggests_embedding_or_rag_cli(
                case_id=case.case_id,
                title=getattr(case, "title", None),
                argv=list(step.argv),
            )
            protocol_hit = case.requires_model and _looks_like_client_protocol_error(
                diagnostic,
                blocked_reason=observed.blocked_reason,
            )
            embedding_miss = rag_step and _stderr_shows_embedding_connection_refused(
                diagnostic
            )
            if not protocol_hit and not embedding_miss:
                continue
            evidence = diagnostic.get("evidence") if isinstance(diagnostic.get("evidence"), dict) else {}
            stdout_preview = ""
            stderr_preview = ""
            if isinstance(evidence.get("stdout"), dict):
                stdout_preview = str(evidence["stdout"].get("preview") or "")
            if isinstance(evidence.get("stderr"), dict):
                stderr_preview = str(evidence["stderr"].get("preview") or "")
            failures.append({
                "criterion": [plan.criteria[i - 1] for i in case.criterion_indices],
                "case_id": case.case_id,
                "step_index": observed.step_index,
                "argv": list(step.argv),
                "stdin": step.stdin,
                "kind": "model_client_protocol",
                "pointer": None,
                "expected": (
                    "During acceptance, ModelGateway listens on 127.0.0.1:11434. "
                    "Call POST /api/chat (Ollama) or POST /v1/chat/completions "
                    "(OpenAI-compatible), and POST /v1/embeddings for RAG load/ask, "
                    "using base_url http://127.0.0.1:11434 or "
                    "http://127.0.0.1:11434/v1. Prefer env OLLAMA_HOST / "
                    "OPENAI_BASE_URL / AGENT_BASE_URL / EMBEDDING_MODEL and model "
                    "name from AGENT_MODEL / OPENAI_MODEL / OLLAMA_MODEL (injected "
                    "when requires_model=true). KB-QA load/ask/interactive must set "
                    "requires_model=true. Do not hardcode cloud hosts or skip the "
                    "HTTP call behind a local stub; at least one successful chat "
                    "or embedding call must be observed by the gateway."
                ),
                "tolerance": None,
                "actual": observed.blocked_reason
                or (
                    "Embedding Connection refused without ModelGateway"
                    if embedding_miss
                    else "Model gateway observed no successful chat."
                ),
                "message": (
                    "RAG/embedding client missing gateway (requires_model or base URL)."
                    if embedding_miss
                    else "Model client missing gateway call or base URL / route / model wiring mismatch."
                ),
                "exit_code": diagnostic.get("exit_code"),
                "stdout_preview": stdout_preview,
                "stderr_preview": stderr_preview,
            })
    return tuple(failures)


@dataclass(frozen=True, slots=True)
class AcceptanceRepairResult:
    files: dict[str, str]
    test_report: ProjectTestReport
    acceptance_report: AcceptanceReport
    history: tuple[dict, ...]

    @property
    def passed(self):
        return self.test_report.passed and self.acceptance_report.passed


class AcceptanceRepairController:
    def __init__(self, llm_client, *, max_repairs=2):
        if type(max_repairs) is not int or not 0 <= max_repairs <= 2:
            raise ValueError("Acceptance repair limit must be between 0 and 2.")
        self._service = RuntimeRepairService(llm_client)
        self._tests = ProjectTestRunner()
        self._max_repairs = max_repairs

    def run(self, builder, files, test_report, *, acceptance_plan, run_acceptance, on_progress=None):
        if not test_report.passed:
            raise ValueError("Acceptance requires passing engineering tests.")
        current = dict(files)
        plan_digest = fingerprint(acceptance_plan.model_dump(mode="json"))
        allowed = {f.path for f in builder.project_plan.files if f.kind.value == "source" and f.path.endswith(".py")}
        if set(current) != {f.path for f in builder.project_plan.files}:
            raise ValueError("Project files do not match the plan.")
        history = []
        acceptance = run_acceptance(dict(current))

        def publish():
            result = AcceptanceRepairResult(dict(current), test_report, acceptance, tuple(deepcopy(history)))
            if on_progress is not None:
                on_progress(result)
            return result

        publish()

        def _apply_candidate(candidate: dict[str, str], *, reason: str, attempt: int) -> bool:
            """Retest + re-accept a candidate. Return True if loop should stop."""
            nonlocal current, test_report, acceptance
            changed = sorted(p for p in current if current[p] != candidate[p])
            if not changed or not set(changed) <= allowed:
                history.append({"attempt": attempt, "outcome": "repair_rejected", "reason": reason})
                publish()
                return False
            entry = {
                "attempt": attempt,
                "reason": reason,
                "changed_files": changed,
                "candidate_digest": fingerprint(candidate),
            }
            candidate_tests = self._tests.run(candidate)
            entry["test_report"] = candidate_tests.to_payload()
            if not candidate_tests.passed:
                entry["outcome"] = (
                    "engineering_regression" if candidate_tests.repairable else "test_blocked"
                )
                history.append(entry)
                publish()
                return True
            next_acceptance = run_acceptance(dict(candidate))
            entry["acceptance_report"] = next_acceptance.to_payload()
            if fingerprint(acceptance_plan.model_dump(mode="json")) != plan_digest:
                raise ValueError("Frozen acceptance plan changed.")
            if not acceptance_binding_valid(acceptance_plan, candidate, next_acceptance):
                entry["outcome"] = "binding_mismatch"
                history.append(entry)
                publish()
                return True
            entry["outcome"] = "retested"
            history.append(entry)
            current, test_report, acceptance = dict(candidate), candidate_tests, next_acceptance
            publish()
            return bool(getattr(acceptance, "passed", False))

        # 0220ff root fix: Errno 30 on vector_store.json is a sandbox mount constraint,
        # not an LLM puzzle. Heal paths under /tmp before burning DashScope tokens.
        if acceptance_stderr_shows_readonly_vector_store(acceptance):
            healed, healed_paths = apply_writable_vector_store_heals(current)
            if healed_paths and set(healed_paths) <= allowed:
                if _apply_candidate(
                    healed,
                    reason=(
                        "Deterministic heal: move vector store path to "
                        "/tmp/agentforge_vector_store.json (read-only workspace)."
                    ),
                    attempt=0,
                ):
                    return AcceptanceRepairResult(
                        dict(current), test_report, acceptance, tuple(deepcopy(history))
                    )

        for attempt in range(1, self._max_repairs + 1):
            if fingerprint(acceptance_plan.model_dump(mode="json")) != plan_digest:
                raise ValueError("Frozen acceptance plan changed.")
            if acceptance_stderr_shows_readonly_vector_store(acceptance):
                healed, healed_paths = apply_writable_vector_store_heals(current)
                if healed_paths and set(healed_paths) <= allowed and healed != current:
                    if _apply_candidate(
                        healed,
                        reason=(
                            "Deterministic heal: move vector store path to "
                            "/tmp/agentforge_vector_store.json (read-only workspace)."
                        ),
                        attempt=attempt,
                    ):
                        break
                    continue
            evidence = repair_evidence(acceptance_plan, current, acceptance) or protocol_client_repair_evidence(
                acceptance_plan, current, acceptance
            )
            if not evidence:
                break
            try:
                candidate, reason = self._service.repair(
                    RuntimeRepairContext(builder, dict(current), test_report, evidence)
                )
                if set(candidate) != set(current):
                    raise ValueError("Repair changed the project file set.")
            except ValueError:
                history.append({"attempt": attempt, "outcome": "repair_rejected"})
                publish()
                continue
            except (LLMConnectionError, LLMResponseError) as exc:
                # 0220ff: DashScope ReadTimeout during repair must not abort the
                # build before a deterministic writable-path heal can run.
                history.append(
                    {
                        "attempt": attempt,
                        "outcome": "repair_provider_error",
                        "error": f"{type(exc).__name__}: {exc}"[:500],
                    }
                )
                publish()
                if acceptance_stderr_shows_readonly_vector_store(acceptance):
                    healed, healed_paths = apply_writable_vector_store_heals(current)
                    if healed_paths and set(healed_paths) <= allowed and healed != current:
                        _apply_candidate(
                            healed,
                            reason=(
                                "Deterministic heal after provider error: writable "
                                "/tmp vector store path."
                            ),
                            attempt=attempt,
                        )
                break
            if _apply_candidate(candidate, reason=reason, attempt=attempt):
                break
        return AcceptanceRepairResult(dict(current), test_report, acceptance, tuple(deepcopy(history)))
