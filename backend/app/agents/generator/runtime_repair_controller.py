from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass

from backend.app.agents.generator.code_generation_context import CodeGenerationContextBuilder
from backend.app.agents.generator.generated_file_validator import (
    apply_kb_qa_heals_to_project_files,
)
from backend.app.agents.generator.runtime_repair_context import RuntimeRepairContext
from backend.app.agents.generator.runtime_repair_service import RuntimeRepairService
from backend.app.llm.base import LLMClient, LLMConnectionError, LLMResponseError
from backend.app.schemas.kb_qa_closed_loop import (
    classify_engineering_failure,
    is_platform_fixable,
)
from backend.app.sandbox.test_runner import ProjectTestReport, ProjectTestRunner


@dataclass(frozen=True, slots=True)
class RuntimeRepairResult:
    files: dict[str, str]
    report: ProjectTestReport
    history: tuple[dict, ...]


class RuntimeRepairController:
    def __init__(self, llm_client: LLMClient, *, max_repairs: int = 3) -> None:
        if type(max_repairs) is not int or not 0 <= max_repairs <= 3:
            raise ValueError("max_repairs must be between 0 and 3.")
        self._service = RuntimeRepairService(llm_client)
        self._runner = ProjectTestRunner()
        self._max_repairs = max_repairs

    def run(
        self,
        builder: CodeGenerationContextBuilder,
        files: dict[str, str],
        *,
        on_progress: Callable[[RuntimeRepairResult], None] | None = None,
    ) -> RuntimeRepairResult:
        current = dict(files)
        report = self._runner.run(current)
        history = []

        def publish():
            if on_progress is not None:
                on_progress(RuntimeRepairResult(dict(current), report, tuple(deepcopy(history))))

        publish()

        # 174ab7: known KB-QA pytest mismatches are deterministic — heal before
        # burning DashScope tokens (provider timeouts previously left builds stuck).
        if not report.passed and report.repairable:
            stdout = ""
            if report.test_result is not None:
                stdout = getattr(report.test_result, "stdout", "") or ""
            classification = classify_engineering_failure(stdout)
            healed, healed_paths = apply_kb_qa_heals_to_project_files(current)
            if healed_paths:
                next_report = self._runner.run(healed)
                history.append(
                    {
                        "attempt": 0,
                        "reason": (
                            "Deterministic KB-QA heals before LLM repair "
                            f"({', '.join(healed_paths[:8])})"
                        ),
                        "failure_classification": classification,
                        "platform_fixable": is_platform_fixable(classification),
                        "changed_files": healed_paths,
                        "report": next_report.to_payload(),
                    }
                )
                current, report = healed, next_report
                publish()
            elif is_platform_fixable(classification):
                # Known contract mismatch but heals were no-ops — still record
                # so diagnostics do not look like pure business failures.
                history.append(
                    {
                        "attempt": 0,
                        "reason": (
                            "Contract mismatch detected but no heal applied: "
                            f"{classification.get('note') or classification.get('surface')}"
                        ),
                        "failure_classification": classification,
                        "platform_fixable": True,
                        "changed_files": [],
                        "report": report.to_payload(),
                    }
                )
                publish()

        for attempt in range(1, self._max_repairs + 1):
            if report.passed or not report.repairable:
                break
            try:
                candidate, reason = self._service.repair(
                    RuntimeRepairContext(builder, current, report)
                )
            except (ValueError, LLMConnectionError, LLMResponseError) as exc:
                # Provider timeouts must not abort the stage as a bare LLM error;
                # keep the failed test report and use remaining repair attempts
                # (bd06f216: DashScope ReadTimeout during repair hid 3 real fails).
                history.append({"attempt": attempt, "rejected": str(exc)[:2000]})
                publish()
                # Retry deterministic heals after provider errors (may be no-ops).
                healed, healed_paths = apply_kb_qa_heals_to_project_files(current)
                if healed_paths and healed != current:
                    next_report = self._runner.run(healed)
                    history.append(
                        {
                            "attempt": attempt,
                            "reason": "Deterministic KB-QA heals after provider error",
                            "changed_files": healed_paths,
                            "report": next_report.to_payload(),
                        }
                    )
                    current, report = healed, next_report
                    publish()
                continue
            next_report = self._runner.run(candidate)
            history.append(
                {
                    "attempt": attempt,
                    "reason": reason,
                    "changed_files": sorted(p for p in current if current[p] != candidate[p]),
                    "report": next_report.to_payload(),
                }
            )
            current, report = candidate, next_report
            publish()
        return RuntimeRepairResult(current, report, tuple(history))
