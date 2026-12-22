"""Conservative, build-local optimization of file generation prompts."""

import json
from contextvars import ContextVar

from backend.app.llm.telemetry import current_metrics

compact_context = ContextVar("compact_context", default=False)


def optimize_messages(messages, *, retry=False):
    """Keep the original prompt intact when disabled or repairing a file."""
    if not compact_context.get():
        return messages
    original = messages[-1]["content"]
    payload = json.loads(original)
    plan = payload["project_plan"]
    target = payload["target_file"]
    candidate = original
    if not retry and target["kind"] == "source":
        related = {target["path"], *target["depends_on"]}
        for file in plan["files"]:
            if file["path"] not in related and target["path"] not in file["depends_on"]:
                file.pop("implementation_requirements", None)
        payload["context_scope"] = (
            "Unrelated file implementation details are omitted. "
            "All original requirements and public interfaces remain authoritative."
        )
        candidate = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    before = len(original.encode("utf-8"))
    after = len(candidate.encode("utf-8"))
    if after >= before:
        candidate, after = original, before
    metrics = current_metrics.get()
    if metrics is not None:
        metrics.record_context(before, after)
    if candidate == original:
        return messages
    return [*messages[:-1], {**messages[-1], "content": candidate}]
