"""Extract conventional, observable agent behavior without inventing a contract."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from backend.app.sandbox.execution_evidence import _redact, strict_output_object

_SECRET_KEYS = re.compile(
    r"(?i)(?:api[_-]?key|access[_-]?token|refresh[_-]?token|password|secret|credential)"
)


def _safe_value(value: Any, depth: int = 0) -> Any:
    """Bound and redact nested model/tool data before it enters an acceptance report."""
    if depth >= 6:
        return "[DEPTH_LIMIT]"
    if isinstance(value, dict):
        safe = {}
        for key, item in list(value.items())[:32]:
            name = str(key)[:128]
            safe[name] = "[REDACTED]" if _SECRET_KEYS.search(name) else _safe_value(item, depth + 1)
        return safe
    if isinstance(value, list):
        return [_safe_value(item, depth + 1) for item in value[:32]]
    if isinstance(value, str):
        return _redact(value[:1000])
    if value is None or type(value) in (bool, int, float):
        return value
    return str(value)[:256]


@dataclass(frozen=True, slots=True)
class BehaviorObservation:
    status: str
    tool_calls: tuple[dict[str, Any], ...] = ()
    tool_results: tuple[dict[str, Any], ...] = ()
    final_report_present: bool = False
    evidence_refs: tuple[str, ...] = ()
    issues: tuple[str, ...] = ()

    def to_payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "tool_calls": list(self.tool_calls),
            "tool_results": list(self.tool_results),
            "final_report_present": self.final_report_present,
            "evidence_refs": list(self.evidence_refs),
            "issues": list(self.issues),
        }


class BehaviorEvaluator:
    """Recognize a conservative JSON convention; extraction is not itself a pass verdict."""

    @staticmethod
    def observe(stdout: str) -> BehaviorObservation:
        document = strict_output_object(stdout)
        if document is None:
            return BehaviorObservation(
                status="unavailable",
                issues=("stdout is not a strict JSON object",),
            )

        issues: list[str] = []
        calls = document.get("tool_calls", [])
        results = document.get("tool_results", [])
        declared_count = calls if type(calls) is int and calls >= 0 else None
        if declared_count is not None:
            trace = document.get("trace", [])
            calls = [item for item in trace if isinstance(item, dict) and isinstance(item.get("tool", item.get("name")), str)] if isinstance(trace, list) else []
        if not isinstance(calls, list):
            issues.append("unrecognized tool_calls representation")
            calls = []
        if not isinstance(results, list):
            issues.append("tool_results must be an array")
            results = []

        def valid_records(items, label):
            valid = []
            for index, item in enumerate(items[:32]):
                if not isinstance(item, dict):
                    issues.append(f"{label}[{index}] must be an object")
                    continue
                name = item.get("tool", item.get("name"))
                if not isinstance(name, str) or not name.strip():
                    issues.append(f"{label}[{index}] is missing a tool name")
                    continue
                valid.append(_safe_value(item))
            if len(items) > 32:
                issues.append(f"{label} exceeded the 32-record report limit")
            return tuple(valid)

        tool_calls = valid_records(calls, "tool_calls")
        tool_results = valid_records(results, "tool_results")

        report_present = any(
            key in document and document[key] not in (None, "", [], {})
            for key in ("final_report", "report", "answer")
        )
        refs_value = document.get("evidence_refs", [])
        if isinstance(refs_value, list) and all(isinstance(x, str) for x in refs_value):
            refs = tuple(_redact(x[:256]) for x in refs_value[:64])
        elif refs_value in (None, []):
            refs = ()
        else:
            issues.append("evidence_refs must be an array of strings")
            refs = ()

        if tool_calls and tool_results and len(tool_results) > len(tool_calls):
            issues.append("more tool results than tool calls")

        return BehaviorObservation(
            status="unavailable" if issues else "observed",
            tool_calls=tool_calls,
            tool_results=tool_results,
            final_report_present=report_present,
            evidence_refs=refs,
            issues=tuple(issues),
        )
