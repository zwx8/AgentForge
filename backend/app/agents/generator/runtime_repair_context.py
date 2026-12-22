from __future__ import annotations

import json
from dataclasses import dataclass

from backend.app.agents.generator.code_generation_context import (
    MAX_FILE_BYTES,
    MAX_PROJECT_BYTES,
    CodeGenerationContextBuilder,
)
from backend.app.agents.generator.runtime_repair_focus import (
    collect_failure_snippets,
    extract_pytest_failure_focus,
)
from backend.app.schemas.kb_qa_closed_loop import (
    classify_engineering_failure,
    is_platform_fixable,
)
from backend.app.sandbox.test_runner import ProjectTestReport


@dataclass(frozen=True, slots=True)
class RuntimeRepairContext:
    builder: CodeGenerationContextBuilder
    files: dict[str, str]
    report: ProjectTestReport
    acceptance_failures: tuple[dict, ...] = ()

    def payload(self) -> dict:
        plan = self.builder.project_plan
        if set(self.files) != {file.path for file in plan.files}:
            raise ValueError("Project files do not match the plan.")
        if any(
            not isinstance(s, str)
            or not s.strip()
            or "\x00" in s
            or len(s.encode("utf-8")) > MAX_FILE_BYTES
            for s in self.files.values()
        ):
            raise ValueError("Invalid project source.")
        if sum(len(s.encode("utf-8")) for s in self.files.values()) > MAX_PROJECT_BYTES:
            raise ValueError("Project exceeds size limit.")
        path = plan.entrypoint
        base = self.builder.build(path, {p: s for p, s in self.files.items() if p != path})
        payload = base.to_payload()
        payload.pop("target_file")
        payload.pop("dependency_files")
        payload["files"] = dict(self.files)
        payload["test_report"] = self.report.to_payload()
        stdout = ""
        if self.report.test_result is not None:
            stdout = getattr(self.report.test_result, "stdout", "") or ""
        focus = extract_pytest_failure_focus(stdout)
        snippets = collect_failure_snippets(self.files, focus)
        classification = classify_engineering_failure(stdout)
        guidance = (
            "Repair ONLY the failures listed in failed_node_ids / assertion_messages. "
            "Read the snippets before editing. If a shared fixture or module constant "
            "seeds values that make a baseline assertion fail (e.g. a configurability "
            "test that first asserts the default, then mutates the rule), align the "
            "fixture/constant with the test's documented baseline — do not weaken "
            "assertions. Prefer the smallest edit that makes the cited tests pass "
            "without breaking other tests. Ignore unrelated hypotheses."
        )
        if is_platform_fixable(classification):
            guidance = (
                "PLATFORM CONTRACT MISMATCH (not free-form business logic): "
                f"{classification.get('note') or classification.get('surface')}. "
                "Prefer deterministic KB-QA heals / contract templates over inventing "
                "a new API shape. " + guidance
            )
        payload["failure_focus"] = {
            **focus,
            "snippets": snippets,
            "failure_classification": classification,
            "guidance": guidance,
        }
        if self.acceptance_failures:
            payload["acceptance_failures"] = list(self.acceptance_failures)
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if len(encoded) > 512 * 1024:
            # Drop bulky full-file map only after focus is present; keep entrypoint-sized context.
            slim_files = {
                p: s
                for p, s in self.files.items()
                if p == plan.entrypoint
                or p.replace("\\", "/").endswith("conftest.py")
                or any(
                    isinstance(item, dict) and item.get("path") == p
                    for item in snippets
                )
                or any(
                    (frame.get("path") if isinstance(frame, dict) else None) == p
                    for frame in focus.get("traceback_frames") or ()
                )
            }
            payload["files"] = slim_files or dict(list(self.files.items())[:12])
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            if len(encoded) > 512 * 1024:
                raise ValueError("Runtime repair context exceeds 512 KiB.")
        return payload
