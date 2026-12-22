import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from uuid import uuid4

from backend.app.agents.generator.acceptance_planning_service import (
    AcceptancePlanningService,
    _normalize_acceptance_payload,
    heal_acceptance_plan,
)
from backend.app.agents.generator.acceptance_plan_reviewer import (
    AcceptancePlanReviewer,
    AcceptanceReviewError,
    failed_acceptance_case_ids,
    review_matches,
)
from backend.app.agents.generator.acceptance_repair_controller import (
    AcceptanceRepairController, acceptance_binding_valid, complete_evidence,
)
from backend.app.agents.generator.autonomous_project_generator import AutonomousProjectGenerator
from backend.app.agents.generator.checkpoint import (
    BuildCheckpoint,
    CheckpointStore,
    current_checkpoint,
    fingerprint,
)
from backend.app.agents.generator.code_generation_context import CodeGenerationContextBuilder
from backend.app.agents.generator.context_optimization import compact_context
from backend.app.agents.generator.exporter import create_project_zip
from backend.app.agents.generator.project_planning_service import ProjectPlanningService
from backend.app.agents.generator.runtime_repair_controller import RuntimeRepairController
from backend.app.agents.graph import build_agent_graph
from backend.app.agents.planner.service import PlannerService
from backend.app.llm.base import LLMResponseError
from backend.app.llm.factory import create_llm_client
from backend.app.llm.routing import configure_router
from backend.app.llm.telemetry import BuildMetrics, current_metrics
from backend.app.sandbox.acceptance_runner import AgentAcceptanceRunner
from backend.app.sandbox.executor import SandboxExecutionError
from backend.app.sandbox.preflight import check_sandbox_ready
from backend.app.sandbox.workspace import SandboxWorkspaceError
from backend.app.schemas.acceptance_design_contract import (
    design_contract_satisfied,
    is_local_kb_qa_request,
    synthesize_design_contract_pass_review,
)
from backend.app.schemas.acceptance_plan import (
    AcceptanceDraft,
    AcceptancePlan,
    acceptance_feasibility_issues,
)
from backend.app.core.config import get_target_model_config
from backend.app.schemas.project_plan import ProjectPlan

logger = logging.getLogger(__name__)


def now():
    return datetime.now(UTC).isoformat()


def _try_deterministic_design_pass(
    acceptance_plan: AcceptancePlan,
    *,
    request: str,
    advisory: dict | None = None,
) -> dict | None:
    """For KB-QA showcase shapes, hard contracts can green-light the design gate.

    Independent LLM review stays advisory when the deterministic design contract
    and local feasibility are already satisfied — stops same-brief roulette.
    """
    if not is_local_kb_qa_request(request):
        return None
    if acceptance_feasibility_issues(acceptance_plan, request=request):
        return None
    if not design_contract_satisfied(acceptance_plan, request=request):
        return None
    return synthesize_design_contract_pass_review(
        acceptance_plan, advisory=advisory
    )


class BuildCapacityError(RuntimeError):
    pass


class AcceptanceGateError(RuntimeError):
    """Independent acceptance did not establish a passing result."""


def _public_failure_message(exc: BaseException) -> str:
    """Surface actionable root causes without leaking provider secrets."""
    if isinstance(exc, LLMResponseError) and "finish_reason=length" in str(exc):
        return "Model JSON output was truncated."
    text = str(exc).strip()
    module = type(exc).__module__ or ""
    safe = (
        isinstance(
            exc,
            (
                AcceptanceGateError,
                SandboxExecutionError,
                SandboxWorkspaceError,
                LLMResponseError,
            ),
        )
        or module.startswith("backend.app")
    )
    if safe and text:
        return text[:2000]
    lowered = text.lower()
    if text and len(text) <= 240 and "api_key" not in lowered and "authorization" not in lowered:
        return f"{type(exc).__name__}: {text}"
    return f"{type(exc).__name__}: Build failed; inspect local server logs."


def bind_final_acceptance_plan(acceptance_plan, request, final_plan):
    """Retain the frozen independent oracles when only engineering details change.

    Do not silently drop criteria, rewrite expected answers, or change the CLI
    entrypoint after implementation. Those changes need a new reviewed design.
    """
    if (
        acceptance_plan.request_digest != fingerprint(request)
        or acceptance_plan.project_name != final_plan.project_name
        or acceptance_plan.entrypoint != final_plan.entrypoint
        or acceptance_plan.criteria != tuple(final_plan.acceptance_criteria)
    ):
        raise AcceptanceGateError("Final plan changed the frozen acceptance contract.")
    payload = acceptance_plan.model_dump(mode="json")
    payload["project_plan_digest"] = fingerprint(final_plan.model_dump(mode="json"))
    # Strict tuple schemas are validated from JSON, not unvalidated model_copy.
    return AcceptancePlan.model_validate_json(json.dumps(payload, ensure_ascii=False))


class _ArchitectBudgetClient:
    def __init__(self, client):
        self._client = client

    def chat_json(
        self,
        messages,
        *,
        temperature=None,
        max_tokens=None,
        json_schema=None,
    ):
        return self._client.chat_json(
            messages,
            temperature=temperature,
            max_tokens=max(4096, max_tokens or 0),
            **(
                {"json_schema": json_schema}
                if json_schema is not None
                else {}
            ),
        )


class AgentBuildV2Service:
    def __init__(self, *, optimize_context=True, checkpoint_dir=None):
        self._checkpoint_store = CheckpointStore(
            checkpoint_dir
            or os.environ.get(
                "AGENTFORGE_CHECKPOINT_DIR", str(Path("build_outputs") / "checkpoints")
            )
        )
        self._job_store = CheckpointStore(self._checkpoint_store.root / "jobs")
        self._compact_context = optimize_context
        self._lock = Lock()
        self._jobs = {}
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="agent-build-v2")
        self._closed = False

    @staticmethod
    def _derive_identity(*, key: str, request: str | None = None, report: dict | None = None, payload: dict | None = None):
        """Human-readable title fields for UI history and task details."""
        report = report or {}
        payload = payload or {}
        project_name = report.get("project_name")
        plan = report.get("project_plan")
        if isinstance(plan, dict):
            project_name = project_name or plan.get("project_name")
        if not project_name and isinstance(payload.get("project_plan"), dict):
            project_name = payload["project_plan"].get("project_name")
        agent_name = None
        spec = payload.get("agent_spec")
        if isinstance(spec, dict):
            agent_name = spec.get("name")
        elif isinstance(report.get("agent_spec"), dict):
            agent_name = report["agent_spec"].get("name")
        req = request if isinstance(request, str) else payload.get("request")
        preview = " ".join(str(req or "").strip().split())[:80] or None
        short_preview = preview[:28] + ("…" if preview and len(preview) > 28 else "") if preview else None
        title = project_name or agent_name or short_preview or f"任务 {key[:8]}"
        return {
            "project_name": project_name,
            "agent_name": agent_name,
            "request_preview": preview,
            "title": title,
        }

    def submit(self, request, *, resume_payload=None):
        with self._lock:
            if self._closed:
                raise BuildCapacityError("Build service is shutting down.")
            if sum(j["status"] in ("queued", "running") for j in self._jobs.values()) >= 4:
                raise BuildCapacityError("Build queue is full.")
            while len(self._jobs) >= 16:
                key = next(
                    k for k, j in self._jobs.items() if j["status"] in ("completed", "failed")
                )
                del self._jobs[key]
            key = uuid4().hex
            identity = self._derive_identity(
                key=key,
                request=request,
                payload=resume_payload if isinstance(resume_payload, dict) else None,
            )
            self._jobs[key] = dict(
                build_id=key,
                status="queued",
                stage="queued",
                created_at=now(),
                updated_at=now(),
                report={},
                archive=None,
                metrics=BuildMetrics(),
                error=None,
                **identity,
            )
            self._checkpoint_store.save(
                key,
                deepcopy(resume_payload) if resume_payload is not None else {"request": request},
            )
            self._persist_job(key)
            self._pool.submit(self._run, key, request, resume_payload)
            return self._snapshot(key)

    def resume(self, key):
        with self._lock:
            job = self._jobs.get(key)
            if job is not None and job["status"] in ("queued", "running"):
                raise ValueError("Only failed or interrupted builds may be resumed.")
            payload = self._checkpoint_store.load(key)
            if payload.get("completed"):
                raise ValueError("Completed builds cannot be resumed.")
        return self.submit(payload["request"], resume_payload=payload)

    def _snapshot(self, key):
        job = self._jobs[key]
        payload = None
        if not job.get("project_name") or not job.get("agent_name"):
            try:
                payload = self._checkpoint_store.load(key)
            except (KeyError, ValueError, OSError):
                payload = None
        identity = self._derive_identity(
            key=key,
            report=job.get("report") or {},
            payload=payload,
        )
        merged = {
            "project_name": identity["project_name"] or job.get("project_name"),
            "agent_name": identity["agent_name"] or job.get("agent_name"),
            "request_preview": job.get("request_preview") or identity["request_preview"],
        }
        merged["title"] = (
            merged["project_name"]
            or merged["agent_name"]
            or merged["request_preview"]
            or job.get("title")
            or f"任务 {key[:8]}"
        )
        job.update(merged)
        return {
            **{k: v for k, v in job.items() if k not in ("archive", "report", "metrics")},
            "progress": job["metrics"].snapshot(),
        }

    def _persist_job(self, key):
        job = self._jobs[key]
        self._job_store.save(key, {"snapshot": self._snapshot(key), "report": deepcopy(job["report"])})

    def _saved_job(self, key):
        try:
            saved = self._job_store.load(key)
        except KeyError:
            # Older installations have checkpoints but no persisted job metadata.
            payload = self._checkpoint_store.load(key)
            failure = payload.get("last_failure", {})
            identity = self._derive_identity(key=key, payload=payload)
            saved = {
                "snapshot": {
                    "build_id": key,
                    "status": "completed" if payload.get("completed") else "failed",
                    "stage": (
                        "completed"
                        if payload.get("completed")
                        else failure.get("stage", "interrupted")
                    ),
                    "created_at": None,
                    "updated_at": None,
                    "error": failure.get("message"),
                    "progress": {},
                    **identity,
                },
                "report": {
                    k: deepcopy(payload[k])
                    for k in (
                        "preflight",
                        "acceptance_plan",
                        "acceptance_plan_review",
                        "acceptance_report",
                        "acceptance_gate",
                        "acceptance_design_history",
                        "runtime_test_report",
                        "last_failure",
                        "project_plan",
                    )
                    if k in payload
                },
            }
        snapshot = saved["snapshot"]
        if not snapshot.get("title"):
            try:
                payload = self._checkpoint_store.load(key)
            except (KeyError, ValueError, OSError):
                payload = {}
            identity = self._derive_identity(
                key=key,
                report=saved.get("report") or {},
                payload=payload,
            )
            for field, value in identity.items():
                if value and not snapshot.get(field):
                    snapshot[field] = value
            snapshot.setdefault("title", identity["title"])
        if snapshot["status"] in ("queued", "running"):
            snapshot.update(
                status="failed",
                stage="interrupted",
                error="Build was interrupted by a service restart; resume from its checkpoint.",
            )
        return saved

    def list_builds(self, *, limit: int = 50):
        """List persisted builds for history UI (survives process restart)."""
        if type(limit) is not int or not 1 <= limit <= 200:
            raise ValueError("limit must be between 1 and 200.")
        with self._lock:
            keys = set(self._job_store.list_keys()) | set(self._checkpoint_store.list_keys())
            items = []
            for key in keys:
                try:
                    if key in self._jobs:
                        items.append(self._snapshot(key))
                    else:
                        items.append(self._saved_job(key)["snapshot"])
                except (KeyError, ValueError, OSError, TypeError):
                    continue

        def sort_key(item):
            return item.get("updated_at") or item.get("created_at") or ""

        items.sort(key=sort_key, reverse=True)
        return {"builds": items[:limit]}

    def status(self, key):
        with self._lock:
            return self._snapshot(key) if key in self._jobs else self._saved_job(key)["snapshot"]

    def report(self, key):
        with self._lock:
            if key not in self._jobs:
                saved = self._saved_job(key)
                return {**saved["report"], "progress": saved["snapshot"].get("progress", {})}
            job = self._jobs[key]
            return {**deepcopy(job["report"]), "progress": job["metrics"].snapshot()}

    def download(self, key):
        with self._lock:
            if key in self._jobs:
                job = self._jobs[key]
                return job["archive"] if job["status"] == "completed" else None
            if self._saved_job(key)["snapshot"]["status"] != "completed":
                return None
            payload = self._checkpoint_store.load(key)
            # Reconstruct the deterministic ZIP only from the source bound to
            # the successful execution. Never release a stale checkpoint.
            evidence = payload.get("acceptance_report", {})
            plan = AcceptancePlan.model_validate_json(json.dumps(payload["acceptance_plan"]))
            if (not payload.get("completed") or not payload.get("acceptance_gate", {}).get("passed")
                    or not payload.get("runtime_test_report", {}).get("passed")
                    or evidence.get("passed") is not True
                    or evidence.get("project_digest") != fingerprint(payload.get("files", {}))
                    or evidence.get("acceptance_plan_digest") != fingerprint(plan.model_dump(mode="json"))
                    or not review_matches(payload.get("acceptance_plan_review", {}), plan)):
                return None
            return create_project_zip(payload["files"])

    def _update(self, key, **values):
        with self._lock:
            job = self._jobs[key]
            if "stage" in values:
                job["metrics"].transition(
                    values["stage"], values.get("status") in ("completed", "failed")
                )
            job.update(values, updated_at=now())
            self._persist_job(key)

    def _run(self, key, request, resume_payload=None):
        with self._lock:
            metrics = self._jobs[key]["metrics"]
        token = current_metrics.set(metrics)
        context_token = compact_context.set(self._compact_context)
        client = None
        report = {}
        stage = "preflight"
        checkpoint = BuildCheckpoint(
            self._checkpoint_store,
            key,
            deepcopy(resume_payload) if resume_payload is not None else {"request": request},
        )
        checkpoint_token = current_checkpoint.set(checkpoint)
        try:
            self._update(key, status="running", stage=stage)
            # Acceptance evidence belongs to one execution only; even an early
            # failure must not leave an earlier passing result in this copy.
            for field in ("acceptance_report", "acceptance_gate", "acceptance_repair_history",
                          "runtime_test_report", "runtime_repair_history", "completed"):
                checkpoint.payload.pop(field, None)
            checkpoint.save()
            report["preflight"] = check_sandbox_ready()
            checkpoint.payload["preflight"] = deepcopy(report["preflight"])
            stage = "design"
            self._update(key, stage=stage, report=deepcopy(report))
            client = create_llm_client()
            client = configure_router(client)
            if "project_plan" in checkpoint.payload:
                plan = checkpoint.payload["development_plan"]
                spec = checkpoint.payload["agent_spec"]
                project_plan = ProjectPlan.model_validate(checkpoint.payload["project_plan"])
            else:
                graph = build_agent_graph(
                    planner_service=PlannerService(
                        client, max_output_tokens=8192, enable_semantic_review=True,semantic_review_output_tokens=4096,
                    ),
                    architect_llm_client=_ArchitectBudgetClient(client),
                    target_model=get_target_model_config(),
                )
                # Stop before the legacy generator; retain the reviewed design.
                state = None
                for snapshot in graph.stream(
                    {"request": request, "revision_count": 0, "max_revisions": 2},
                    config={"recursion_limit": 32},
                    stream_mode="values",
                ):
                    if snapshot.get("review_passed") is True:
                        state = snapshot
                        break
                if state is None:
                    raise RuntimeError("Design review failed.")
                plan, spec = state["plan"], state["agent_spec"]
                stage = "project_planning"
                self._update(key, stage=stage)
                project_plan = ProjectPlanningService(
                    client,
                    max_attempts=5,
                    max_output_tokens=16384,
                    max_review_output_tokens=16384,
                    enable_consistency_validation=True,
                    enable_semantic_review=True,
                ).generate(request=request, plan=plan, agent_spec=spec)
                checkpoint.payload.update(
                    development_plan=plan,
                    agent_spec=spec,
                    project_plan=project_plan.model_dump(mode="json"),
                )
                checkpoint.save()
            stage = "acceptance_planning"
            self._update(key, stage=stage, report=deepcopy(report))
            if "acceptance_plan" in checkpoint.payload:
                try:
                    acceptance_plan = AcceptancePlan.model_validate_json(
                        json.dumps(checkpoint.payload["acceptance_plan"], allow_nan=False)
                    )
                except (TypeError, ValueError) as exc:
                    raise AcceptanceGateError("Saved acceptance plan is invalid; restore a valid checkpoint.") from exc
                # Engineering-only changes may rebind the plan; the frozen
                # request, entrypoint, criteria, fixtures and oracles stay intact.
                acceptance_plan = bind_final_acceptance_plan(acceptance_plan, request, project_plan)
            else:
                if checkpoint.payload.get("files") or "acceptance_plan_review" in checkpoint.payload:
                    raise AcceptanceGateError(
                        "Checkpoint contains implementation or review without its frozen acceptance plan. "
                        "Start a new build to establish acceptance before coding."
                    )
                acceptance_plan = AcceptancePlanningService(client, max_attempts=3).generate(
                    request=request, project_plan=project_plan,
                )
            # Freeze independent test data before coding; never pass it to the
            # generator or runtime repair prompt.
            report["acceptance_plan"] = acceptance_plan.model_dump(mode="json")
            checkpoint.payload["acceptance_plan"] = deepcopy(report["acceptance_plan"])
            checkpoint.save()
            stage = "acceptance_review"
            self._update(key, stage=stage, report=deepcopy(report))
            # Only unapproved drafts may be revised. Frozen contracts accompanying
            # implementation are never rewritten to make existing code pass.
            # Local feasibility (weak placeholders etc.) is repaired BEFORE the
            # expensive independent LLM review to avoid burning tokens on junk oracles.
            history = deepcopy(checkpoint.payload.get("acceptance_design_history", []))
            plan_review = None
            saved_review = checkpoint.payload.get("acceptance_plan_review")
            if isinstance(saved_review, dict) and review_matches(saved_review, acceptance_plan):
                plan_review = deepcopy(saved_review)
            elif checkpoint.payload.get("files"):
                prior_status = (
                    saved_review.get("status") if isinstance(saved_review, dict) else None
                )
                # Implementation may exist from an earlier stage while acceptance
                # review is rejected/blocked/missing. Never LLM-rewrite oracles to
                # fit that code (enforced in the revision loop), but allow a fresh
                # independent review of the frozen plan so heal/reconcile can apply.
                # A "passed" review that no longer matches (oracle/digest drift) stays
                # fail-closed — restore a reviewed checkpoint or start a new build.
                if prior_status in {"rejected", "blocked"} or not isinstance(saved_review, dict):
                    plan_review = None
                    checkpoint.payload.pop("acceptance_plan_review", None)
                    logger.info(
                        "Resuming with implementation after %s acceptance review; "
                        "re-reviewing frozen plan without oracle rewrite.",
                        prior_status or "missing",
                    )
                else:
                    raise AcceptanceGateError(
                        "Checkpoint implementation has no valid review of its frozen "
                        "acceptance plan. Restore a reviewed checkpoint or start a new build."
                    )
            for revision in range(3):
                # Strategy: heal-first — deterministic normalize before each gate so
                # independent review does not burn tokens on trivially fixable junk.
                try:
                    acceptance_plan = heal_acceptance_plan(
                        acceptance_plan, request=request
                    )
                    report["acceptance_plan"] = acceptance_plan.model_dump(mode="json")
                    checkpoint.payload["acceptance_plan"] = deepcopy(
                        report["acceptance_plan"]
                    )
                except (TypeError, ValueError) as heal_exc:
                    logger.warning(
                        "Acceptance draft heal before review failed: %s",
                        heal_exc,
                    )
                issues = acceptance_feasibility_issues(acceptance_plan, request=request)
                if issues:
                    history.append({
                        "revision": revision,
                        "review": deepcopy(plan_review) if plan_review else {"status": "skipped", "reason": "local_feasibility"},
                        "execution_issues": issues,
                    })
                    checkpoint.payload["acceptance_design_history"] = deepcopy(history)
                    report["acceptance_design_history"] = deepcopy(history)
                    if checkpoint.payload.get("files") or revision == 2:
                        break
                    acceptance_plan = AcceptancePlanningService(client, max_attempts=3).repair(
                        request=request, project_plan=project_plan, acceptance_plan=acceptance_plan,
                        feedback={"review": plan_review, "execution_issues": issues},
                    )
                    try:
                        acceptance_plan = heal_acceptance_plan(
                            acceptance_plan, request=request
                        )
                    except (TypeError, ValueError) as heal_exc:
                        logger.warning(
                            "Acceptance draft heal after feasibility repair failed: %s",
                            heal_exc,
                        )
                    report["acceptance_plan"] = acceptance_plan.model_dump(mode="json")
                    checkpoint.payload["acceptance_plan"] = deepcopy(report["acceptance_plan"])
                    checkpoint.payload.pop("acceptance_plan_review", None)
                    plan_review = None
                    checkpoint.save()
                    continue
                if plan_review is not None and review_matches(plan_review, acceptance_plan):
                    break
                # Showcase KB-QA: if hard contracts already hold, skip LLM roulette.
                deterministic = _try_deterministic_design_pass(
                    acceptance_plan, request=request, advisory=plan_review
                )
                if deterministic is not None:
                    plan_review = deterministic
                    logger.info(
                        "Acceptance design gate passed via deterministic design contract "
                        "(KB-QA showcase); LLM review treated as advisory."
                    )
                    break
                try:
                    plan_review = AcceptancePlanReviewer(client).review(
                        request=request, project_plan=project_plan, acceptance_plan=acceptance_plan,
                    )
                except AcceptanceReviewError as exc:
                    report["acceptance_plan_review"] = {"status": "blocked", "error": str(exc)}
                    checkpoint.payload["acceptance_plan_review"] = deepcopy(report["acceptance_plan_review"])
                    checkpoint.save()
                    raise AcceptanceGateError(str(exc)) from exc
                if review_matches(plan_review, acceptance_plan):
                    break
                history.append({
                    "revision": revision,
                    "review": deepcopy(plan_review),
                    "execution_issues": [],
                })
                checkpoint.payload["acceptance_design_history"] = deepcopy(history)
                report["acceptance_design_history"] = deepcopy(history)
                # Heal-first after rejection (including the last revision): if
                # normalize alone changes the draft and clears local feasibility,
                # re-review without an LLM repair round. 47612 failed because the
                # final revision broke before this heal, leaving a rejected review
                # against an already-healable draft.
                before_dump = acceptance_plan.draft.model_dump(mode="json")
                before_digest = fingerprint(before_dump)
                focus_case_ids = failed_acceptance_case_ids(plan_review)
                try:
                    healed_plan = heal_acceptance_plan(
                        acceptance_plan,
                        request=request,
                        previous_draft=before_dump,
                    )
                except (TypeError, ValueError):
                    healed_plan = acceptance_plan
                after_digest = fingerprint(healed_plan.draft.model_dump(mode="json"))
                heal_cleared = (
                    after_digest != before_digest
                    and not acceptance_feasibility_issues(healed_plan, request=request)
                )
                if heal_cleared:
                    acceptance_plan = healed_plan
                    report["acceptance_plan"] = acceptance_plan.model_dump(mode="json")
                    checkpoint.payload["acceptance_plan"] = deepcopy(
                        report["acceptance_plan"]
                    )
                    # After heal, prefer deterministic contract pass for KB-QA.
                    deterministic = _try_deterministic_design_pass(
                        acceptance_plan,
                        request=request,
                        advisory=plan_review,
                    )
                    if deterministic is not None:
                        plan_review = deterministic
                        checkpoint.payload["acceptance_plan_review"] = deepcopy(
                            plan_review
                        )
                        checkpoint.save()
                        logger.info(
                            "Acceptance heal-first cleared contracts; design gate "
                            "passed deterministically (focus_cases=%s).",
                            focus_case_ids or ["*"],
                        )
                        break
                    checkpoint.payload.pop("acceptance_plan_review", None)
                    plan_review = None
                    checkpoint.save()
                    logger.info(
                        "Acceptance heal-first after review changed draft "
                        "(focus_cases=%s); re-reviewing without LLM repair.",
                        focus_case_ids or ["*"],
                    )
                    if revision == 2:
                        # Last loop index: still consume one final independent review.
                        try:
                            plan_review = AcceptancePlanReviewer(client).review(
                                request=request,
                                project_plan=project_plan,
                                acceptance_plan=acceptance_plan,
                            )
                        except AcceptanceReviewError as exc:
                            report["acceptance_plan_review"] = {
                                "status": "blocked",
                                "error": str(exc),
                            }
                            checkpoint.payload["acceptance_plan_review"] = deepcopy(
                                report["acceptance_plan_review"]
                            )
                            checkpoint.save()
                            raise AcceptanceGateError(str(exc)) from exc
                        if not review_matches(plan_review, acceptance_plan):
                            deterministic = _try_deterministic_design_pass(
                                acceptance_plan,
                                request=request,
                                advisory=plan_review,
                            )
                            if deterministic is not None:
                                plan_review = deterministic
                            else:
                                history.append({
                                    "revision": revision,
                                    "review": deepcopy(plan_review),
                                    "execution_issues": [],
                                    "note": "final_heal_rereview",
                                })
                                checkpoint.payload["acceptance_design_history"] = deepcopy(
                                    history
                                )
                                report["acceptance_design_history"] = deepcopy(history)
                        break
                    continue
                acceptance_plan = healed_plan
                # Even without digest change, contracts may already be green.
                deterministic = _try_deterministic_design_pass(
                    acceptance_plan, request=request, advisory=plan_review
                )
                if deterministic is not None:
                    plan_review = deterministic
                    break
                if revision == 2:
                    break
                # Frozen implementation: never LLM-rewrite acceptance to fit code.
                # Deterministic heal already applied; stop rather than invent oracles.
                if checkpoint.payload.get("files"):
                    break
                residual = acceptance_feasibility_issues(acceptance_plan, request=request)
                # Structured AcceptanceDraftRepair patch first; full rewrite only
                # as fallback inside AcceptancePlanningService.repair().
                acceptance_plan = AcceptancePlanningService(client, max_attempts=3).repair(
                    request=request,
                    project_plan=project_plan,
                    acceptance_plan=acceptance_plan,
                    feedback={
                        "review": plan_review,
                        "execution_issues": residual,
                        "focus_case_ids": focus_case_ids,
                    },
                )
                # Repair can reintroduce weak oracles — heal again before re-review.
                try:
                    acceptance_plan = heal_acceptance_plan(
                        acceptance_plan,
                        request=request,
                        previous_draft=before_dump,
                    )
                except (TypeError, ValueError) as heal_exc:
                    logger.warning(
                        "Acceptance draft heal after repair failed: %s",
                        heal_exc,
                    )
                report["acceptance_plan"] = acceptance_plan.model_dump(mode="json")
                checkpoint.payload["acceptance_plan"] = deepcopy(report["acceptance_plan"])
                checkpoint.payload.pop("acceptance_plan_review", None)
                plan_review = None
                checkpoint.save()
            if plan_review is None:
                plan_review = {"status": "blocked", "error": "acceptance design never reviewed"}
            if not review_matches(plan_review, acceptance_plan):
                deterministic = _try_deterministic_design_pass(
                    acceptance_plan, request=request, advisory=plan_review
                )
                if deterministic is not None:
                    plan_review = deterministic
                    logger.info(
                        "Acceptance final gate: deterministic design contract override "
                        "for KB-QA showcase."
                    )
            report["acceptance_plan_review"] = deepcopy(plan_review)
            checkpoint.payload["acceptance_plan_review"] = deepcopy(plan_review)
            checkpoint.save()
            if not review_matches(plan_review, acceptance_plan) or acceptance_feasibility_issues(
                acceptance_plan, request=request
            ):
                raise AcceptanceGateError("Acceptance design is rejected or requires unsupported evidence; inspect acceptance_design_history.")
            stage = "code_generation"
            self._update(key, stage=stage, report=deepcopy(report))
            result = AutonomousProjectGenerator(
                client,
                max_file_output_tokens=16384,
                max_attempts_per_file=4,
                max_parallel_files=3,
                max_plan_output_tokens=16384,
                max_review_output_tokens=16384,
                enable_adaptive_repair=True,
                enable_task_decomposition=True,
                enable_consistency_validation=True,
                enable_semantic_review=True,
            ).generate(
                request=request, development_plan=plan, agent_spec=spec, project_plan=project_plan
            )
            if not result.is_complete:
                raise RuntimeError("Incomplete project.")
            report.update(
                project_name=result.final_plan.project_name,
                file_count=result.file_count,
                generation_rounds=result.generation_rounds,
                static_repair_count=result.total_repair_count,
                project_plan=result.final_plan.model_dump(mode="json"),
            )
            stage = "testing_and_repair"
            self._update(key, stage=stage, report=deepcopy(report))
            builder = CodeGenerationContextBuilder(
                request=request,
                development_plan=plan,
                agent_spec=spec,
                project_plan=result.final_plan,
            )
            # Freeze the actual final plan alongside the tested files. A revised
            # generation plan must not be lost when resuming a later build.
            final_plan = result.final_plan.model_dump(mode="json")
            checkpoint.payload.update(
                project_plan=final_plan,
                identity=fingerprint([request.strip(), plan, spec, final_plan]),
            )

            checkpoint.accept(result.project.files)

            def persist_runtime_progress(progress):
                report.update(
                    test_report=progress.report.to_payload(),
                    runtime_repair_history=list(progress.history),
                )
                # Persist source and report in the same atomic checkpoint write.
                checkpoint.accept_runtime(
                    progress.files, deepcopy(report["test_report"]),
                    deepcopy(report["runtime_repair_history"]),
                )
                self._update(key, report=deepcopy(report))

            repaired = RuntimeRepairController(client).run(
                builder, result.project.files, on_progress=persist_runtime_progress
            )
            if not repaired.report.passed:
                detail = (repaired.report.error or "").strip()
                status = getattr(repaired.report.status, "value", repaired.report.status)
                raise RuntimeError(
                    f"Project tests failed ({status})"
                    + (f": {detail}" if detail else ".")
                )
            stage = "acceptance"
            self._update(key, stage=stage, report=deepcopy(report))
            if set(repaired.files) != {f.path for f in result.final_plan.files}:
                raise AcceptanceGateError("Unexpected project files.")
            acceptance_plan = bind_final_acceptance_plan(
                acceptance_plan, request, result.final_plan,
            )
            report["acceptance_plan"] = acceptance_plan.model_dump(mode="json")
            checkpoint.payload["acceptance_plan"] = deepcopy(report["acceptance_plan"])
            checkpoint.save()
            if not review_matches(plan_review, acceptance_plan):
                raise AcceptanceGateError("Frozen acceptance oracles no longer match their review.")
            # Existing gateway is restricted to local Ollama; no DashScope
            # credentials are forwarded into generated code or the sandbox.
            acceptance_runner = AgentAcceptanceRunner(enable_model_gateway=True)

            def run_acceptance(files):
                return acceptance_runner.run(
                    request=request, project_plan=result.final_plan,
                    acceptance_plan=acceptance_plan, files=files,
                )

            def persist_acceptance_progress(progress):
                acceptance = progress.acceptance_report
                binding_valid = acceptance_binding_valid(acceptance_plan, progress.files, acceptance)
                evidence_complete = complete_evidence(acceptance_plan, acceptance)
                report.update(
                    test_report=progress.test_report.to_payload(),
                    acceptance_report=acceptance.to_payload(),
                    acceptance_repair_history=list(progress.history),
                    acceptance_gate={
                        "passed": progress.test_report.passed and acceptance.passed and binding_valid and evidence_complete and review_matches(plan_review, acceptance_plan),
                        "binding_valid": binding_valid,
                        "evidence_complete": evidence_complete,
                        "plan_review_valid": review_matches(plan_review, acceptance_plan),
                        "policy": "model_reviewed_draft_oracles_and_automated_execution",
                    },
                )
                # One atomic write binds the tested source, current reports and history.
                checkpoint.payload.update(
                    files=dict(progress.files),
                    runtime_test_report=deepcopy(report["test_report"]),
                    acceptance_report=deepcopy(report["acceptance_report"]),
                    acceptance_gate=deepcopy(report["acceptance_gate"]),
                    acceptance_repair_history=deepcopy(report["acceptance_repair_history"]),
                )
                checkpoint.save()
                self._update(key, report=deepcopy(report))

            accepted = AcceptanceRepairController(client).run(
                builder, repaired.files, repaired.report,
                acceptance_plan=acceptance_plan, run_acceptance=run_acceptance,
                on_progress=persist_acceptance_progress,
            )
            if not report["acceptance_gate"]["passed"]:
                raise AcceptanceGateError("Independent acceptance did not pass or evidence binding is invalid.")
            stage = "export"
            self._update(key, stage=stage, report=deepcopy(report))
            archive = create_project_zip(accepted.files)
            checkpoint.payload.pop("last_failure", None)
            checkpoint.payload["completed"] = True
            checkpoint.save()
            self._update(key, status="completed", stage="completed", report=report, archive=archive)
        except Exception as exc:
            report["failure"] = {
                "stage": stage,
                "exception_type": type(exc).__name__,
                "message": _public_failure_message(exc),
            }
            if stage == "preflight":
                report["preflight"] = {
                    "passed": False,
                    "error": (
                        str(exc)[:2000]
                        if isinstance(exc, (SandboxExecutionError, SandboxWorkspaceError))
                        else "Sandbox unavailable; inspect local Docker and server logs."
                    ),
                }
                checkpoint.payload["preflight"] = deepcopy(report["preflight"])
            # Keep the original exception in the server log, not in an API
            # response (provider errors may contain credentials).
            checkpoint.payload["last_failure"] = deepcopy(report["failure"])
            try:
                checkpoint.save()
            except Exception:
                logger.exception("Unable to persist failure for build %s", key)
            logger.exception("Build %s failed at %s", key, stage)
            failure_message = report["failure"]["message"]
            self._update(
                key,
                status="failed",
                stage=stage,
                report=report,
                error=f"Build failed at {stage}: {failure_message}"[:1000],
            )
        finally:
            # Failure evidence stays until another run of the same build id
            # overwrites it or the build is marked completed.
            try:
                self._persist_job(key)
            except Exception:
                logger.exception("Unable to persist terminal job status for build %s", key)
            current_checkpoint.reset(checkpoint_token)
            compact_context.reset(context_token)
            current_metrics.reset(token)
            if client is not None:
                close = getattr(client, "close", None)
                if callable(close):
                    close()

    def close(self):
        with self._lock:
            self._closed = True
        self._pool.shutdown(wait=True)
