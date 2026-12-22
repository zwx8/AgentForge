"""Run draft acceptance plans without granting delivery approval."""
from contextlib import ExitStack
from time import perf_counter
from backend.app.sandbox.model_gateway import ModelGateway
from backend.app.sandbox.execution_evidence import ExecutionEvidence
from backend.app.sandbox.behavior_evaluator import BehaviorEvaluator
from backend.app.sandbox.semantic_evaluator import SemanticEvaluator
from backend.app.sandbox.acceptance_failure_classifier import AcceptanceFailureClassifier
from dataclasses import replace
from backend.app.agents.generator.checkpoint import fingerprint
from backend.app.schemas.acceptance_report import AcceptanceReport, AcceptanceCaseResult, AcceptanceStepResult
from backend.app.sandbox.assertion_evaluator import AssertionEvaluator
from backend.app.sandbox.acceptance_executor import DockerAcceptanceExecutor, resolve_launch, managed_case_state
from backend.app.sandbox.executor import SandboxExecutionConfig, SandboxExecutionError
from backend.app.sandbox.workspace import SandboxWorkspaceManager, SandboxWorkspaceError
from backend.app.sandbox.dependency_installer import DependencyInstaller, DependencyResolver, DependencyResolutionError, DependencyInstallationError

class AgentAcceptanceRunner:
    def __init__(self, *, image='python:3.12-slim', dependency_timeout_seconds=300, enable_model_gateway=False):
        self.image = image
        self.enable_model_gateway = enable_model_gateway
        self.installer = DependencyInstaller(image=image, timeout_seconds=dependency_timeout_seconds)
        self.manager = SandboxWorkspaceManager()
        self.evaluator = AssertionEvaluator()
        self.semantic_evaluator = SemanticEvaluator()
        self.behavior_evaluator = BehaviorEvaluator()

    def run(self, *, request, project_plan, acceptance_plan, files):
        started = perf_counter()
        files = dict(files)
        plan = acceptance_plan
        results = []
        effective = None
        def report(reason=None, diagnostics=None):
            provisional = AcceptanceReport(
                plan.project_name, fingerprint(plan.model_dump(mode='json')),
                fingerprint(files), tuple(c.case_id for c in plan.draft.cases), tuple(results),
                perf_counter()-started, reason, plan.draft.launch, effective, diagnostics,
            )
            statuses = tuple(
                assertion.status.value
                for case_result in results
                for step_result in case_result.steps
                for assertion in step_result.assertions
            )
            case_block_reason = next(
                (
                    reason_text
                    for item in results
                    for reason_text in (
                        [item.blocked_reason]
                        + [step.blocked_reason for step in item.steps]
                    )
                    if reason_text
                ),
                None,
            )
            category = AcceptanceFailureClassifier.classify(
                status=provisional.status.value,
                blocked_reason=reason or (case_block_reason if provisional.status.value == "blocked" else None),
                diagnostics=diagnostics,
                assertion_statuses=statuses,
            )
            return replace(provisional, failure_classification=category.value)
        if (plan.request_digest != fingerprint(request) or
            plan.project_plan_digest != fingerprint(project_plan.model_dump(mode='json')) or
            plan.project_name != project_plan.project_name or plan.entrypoint != project_plan.entrypoint or
            plan.criteria != tuple(project_plan.acceptance_criteria) or
            set(files) != {f.path for f in project_plan.files}):
            return report('Project or request binding mismatch.')
        try:
            effective = resolve_launch(plan.draft.launch, plan.entrypoint, files)
        except (SyntaxError, ValueError, KeyError, RecursionError):
            return report('Invalid entrypoint launch contract.', {'stage': 'launch_validation'})
        stage = 'workspace'
        try:
            fixtures = {f.path: f.content for f in plan.draft.fixtures} or {'README.txt': 'No fixtures.'}
            with self.manager.managed(files) as workspace, self.manager.managed(fixtures) as fixture_workspace:
                stage = "dependency_resolution"
                manifest = DependencyResolver.resolve(files, include_test_dependencies=False)
                stage = "dependency_preparation"
                with self.installer.prepare(manifest) as prepared, ExitStack() as case_resources:
                    stage = 'execution'
                    startup_ok = True
                    ordered = sorted(plan.draft.cases, key=lambda c: c.kind != 'startup')
                    for case in ordered:
                        # Release the previous case before allocating the next one.
                        case_resources.close()
                        case_state = None
                        reason = None
                        if not startup_ok:
                            reason = 'Startup acceptance did not pass.'
                        elif case.requires_model and not self.enable_model_gateway:
                            reason = 'Real model gateway unavailable.'

                        has_semantic = any(
                            assertion.kind == "semantic"
                            for step in case.steps
                            for assertion in step.assertions
                        )
                        # Acceptance uses deterministic gateway mocks so mockable
                        # requires_model cases do not depend on a live Ollama process.
                        gateway = (
                            ModelGateway(mock_responses=True, max_calls=128)
                            if case.requires_model and reason is None
                            else None
                        )
                        semantic_gateway = (
                            ModelGateway(mock_responses=True, max_calls=128)
                            if has_semantic and self.enable_model_gateway and reason is None
                            else None
                        )
                        steps = []
                        if reason is None:
                            case_state = case_resources.enter_context(managed_case_state(self.image))
                            for i, step in enumerate(case.steps, 1):
                                if gateway is not None and gateway.failed:
                                    steps.append(AcceptanceStepResult(i, (), blocked_reason="Previous model gateway failure."))
                                    continue
                                try:
                                    event_start = len(gateway.events) if gateway else 0
                                    calls_start = gateway.calls if gateway else 0
                                    executor = DockerAcceptanceExecutor(SandboxExecutionConfig(image=self.image,
                                        timeout_seconds=step.timeout_seconds, memory_mb=1024),
                                        wheelhouse=prepared.wheelhouse, fixtures=fixture_workspace.project_dir, gateway=gateway,
                                        case_state=case_state)
                                    execution = executor.run_step(workspace, launch=effective,
                                        entrypoint=plan.entrypoint, step=step, requirements=manifest.requirements)
                                    diagnostic = {
                                        'launch': effective,
                                        'entrypoint': plan.entrypoint,
                                        'exit_code': execution.exit_code,
                                        'timed_out': execution.timed_out,
                                        'stdout_truncated': execution.stdout_truncated,
                                        'stderr_truncated': execution.stderr_truncated,
                                        'error_category': next((name for name in (
                                            'ImportError', 'ModuleNotFoundError', 'SyntaxError',
                                            'PermissionError', 'FileNotFoundError', 'SSLError'
                                        ) if name in execution.stderr), None),
                                    }
                                    if gateway is not None:
                                        relay_error = executor.relay.error if executor.relay else 'relay_missing'
                                        diagnostic['model_gateway'] = {'events': list(gateway.events[event_start:]),
                                            'model_calls': gateway.calls-calls_start, 'relay_error': relay_error}
                                        if relay_error or gateway.failed or gateway.calls == calls_start:
                                            diagnostic["evidence"] = ExecutionEvidence.from_execution(execution, diagnostics=diagnostic).to_payload()
                                            gateway.failed = True
                                            steps.append(AcceptanceStepResult(i, (), execution.elapsed_seconds,
                                                'Model gateway failed or no model interaction observed.', diagnostic))
                                            continue
                                    if execution.exit_code in (90, 91, 126, 127) and not execution.timed_out:
                                        steps.append(AcceptanceStepResult(i, (), execution.elapsed_seconds,
                                            'Dependency bootstrap or launch failure; reserved exit code.', diagnostic))
                                    else:
                                        evidence = ExecutionEvidence.from_execution(
                                            execution,
                                            diagnostics=diagnostic,
                                        )
                                        behavior = self.behavior_evaluator.observe(execution.stdout)
                                        diagnostic["evidence"] = evidence.to_payload()
                                        diagnostic["behavior_observation"] = behavior.to_payload()
                                        evaluated = self.evaluator.evaluate_step(
                                            step_index=i,
                                            step=step,
                                            execution=execution,
                                        )
                                        assertion_results = []
                                        semantic_event_start = len(semantic_gateway.events) if semantic_gateway else 0
                                        semantic_calls_start = semantic_gateway.calls if semantic_gateway else 0
                                        for assertion, assertion_result in zip(
                                            step.assertions, evaluated.assertions
                                        ):
                                            if assertion.kind == "semantic":
                                                assertion_result = self.semantic_evaluator.evaluate(
                                                    assertion,
                                                    evidence,
                                                    gateway=semantic_gateway,
                                                )
                                            assertion_results.append(assertion_result)
                                        if semantic_gateway is not None:
                                            diagnostic["semantic_gateway"] = {
                                                "events": list(semantic_gateway.events[semantic_event_start:]),
                                                "model_calls": semantic_gateway.calls - semantic_calls_start,
                                                "failed": semantic_gateway.failed,
                                            }
                                        diagnostic["assertion_diagnostics"] = [
                                            {"index": index, "kind": item.kind, "status": item.status.value,
                                             "repair_authorized": False,
                                             "category": "insufficient_evidence" if item.status.value == "inconclusive" else "observed_mismatch" if item.status.value == "failed" else "passed"}
                                            for index, item in enumerate(assertion_results, 1)
                                        ]
                                        steps.append(replace(
                                            evaluated,
                                            assertions=tuple(assertion_results),
                                            diagnostics=diagnostic,
                                        ))
                                except (SandboxExecutionError, ValueError, OSError) as exc:
                                    steps.append(AcceptanceStepResult(i, (), blocked_reason=type(exc).__name__))
                        result = AcceptanceCaseResult(case.case_id, case.title, tuple(steps), len(case.steps), reason)
                        results.append(result)
                        if case.kind == 'startup' and result.status.value != 'passed':
                            startup_ok = False
        except (SandboxWorkspaceError, SandboxExecutionError, DependencyResolutionError, DependencyInstallationError, OSError) as exc:
            diagnostic = {'stage': stage, 'exception_type': type(exc).__name__}
            execution = getattr(exc, 'result', None)
            if execution is not None:
                diagnostic.update(exit_code=execution.exit_code, timed_out=execution.timed_out,
                                  error_category=next((name for name in ('SSLError', 'ProxyError', 'PermissionError', 'ReadTimeoutError') if name in execution.stderr), None))
            return report(f'Acceptance infrastructure unavailable: {type(exc).__name__}', diagnostic)
        order = {c.case_id: i for i, c in enumerate(plan.draft.cases)}
        results.sort(key=lambda c: order[c.case_id])
        return report()
