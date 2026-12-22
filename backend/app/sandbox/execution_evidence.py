"""Bounded, hash-addressed evidence captured from one sandbox execution."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

_MAX_PREVIEW = 4000
_SECRET_PATTERNS = (
    re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,;]+"),
    re.compile(r'''(?i)((?:\"?(?:api[_-]?key|access[_-]?token|refresh[_-]?token|password|secret)\"?)\s*[:=]\s*[\"']?)([^\"'\s,;}]+)'''),
)


def _redact(value: str) -> str:
    for pattern in _SECRET_PATTERNS:
        value = pattern.sub(
            lambda match: match.group(1) + "[REDACTED]",
            value,
        )
    return value


@dataclass(frozen=True, slots=True)
class EvidenceItem:
    ref: str
    media_type: str
    sha256: str
    captured_bytes: int
    preview: str
    truncated: bool
    content: str = ""
    preview_truncated: bool = False

    def to_payload(self) -> dict[str, Any]:
        return {
            "ref": self.ref,
            "media_type": self.media_type,
            "sha256": self.sha256,
            "captured_bytes": self.captured_bytes,
            "preview": self.preview,
            "truncated": self.truncated,
            "preview_truncated": self.preview_truncated,
        }


@dataclass(frozen=True, slots=True)
class ExecutionEvidence:
    """Evidence from the executor; hashes cover captured UTF-8 text, not omitted bytes."""

    command: tuple[str, ...]
    exit_code: int
    timed_out: bool
    elapsed_seconds: float
    stdout: EvidenceItem
    stderr: EvidenceItem
    diagnostics: dict[str, Any]

    @staticmethod
    def _item(ref: str, value: str, truncated: bool) -> EvidenceItem:
        raw = value.encode("utf-8", errors="replace")
        return EvidenceItem(
            ref=ref,
            media_type="text/plain; charset=utf-8",
            sha256=hashlib.sha256(raw).hexdigest(),
            captured_bytes=len(raw),
            preview=_redact(value)[:_MAX_PREVIEW],
            truncated=bool(truncated),
            content=_redact(value),
            preview_truncated=len(_redact(value)) > _MAX_PREVIEW,
        )

    @classmethod
    def from_execution(cls, execution, *, diagnostics=None) -> "ExecutionEvidence":
        return cls(
            command=tuple(execution.command),
            exit_code=execution.exit_code,
            timed_out=execution.timed_out,
            elapsed_seconds=round(float(execution.elapsed_seconds), 3),
            stdout=cls._item("stdout", execution.stdout, execution.stdout_truncated),
            stderr=cls._item("stderr", execution.stderr, execution.stderr_truncated),
            diagnostics=dict(diagnostics or {}),
        )

    def available_refs(self) -> set[str]:
        refs = {"exit_code", "timed_out"}
        if self.stdout.captured_bytes:
            refs.add("stdout")
        if self.stderr.captured_bytes:
            refs.add("stderr")
        return refs

    def to_payload(self) -> dict[str, Any]:
        return {
            "command": list(self.command),
            "exit_code": self.exit_code,
            "timed_out": self.timed_out,
            "elapsed_seconds": self.elapsed_seconds,
            "stdout": self.stdout.to_payload(),
            "stderr": self.stderr.to_payload(),
            "diagnostics": self.diagnostics,
        }

    def semantic_payload(self) -> dict[str, Any]:
        """Small, redacted evidence envelope suitable for a local semantic judge."""
        return {
            "exit_code": self.exit_code,
            "timed_out": self.timed_out,
            "stdout": {"ref": "stdout", "content": self.stdout.content},
            "stderr": {"ref": "stderr", "content": self.stderr.content},
        }


def strict_output_object(stdout: str) -> dict[str, Any] | None:
    """Return a strict JSON object from stdout, otherwise None."""
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def reject(_value):
        raise ValueError("non-finite JSON number")

    try:
        value = json.loads(stdout, object_pairs_hook=pairs, parse_constant=reject)
    except (ValueError, TypeError, RecursionError):
        return None
    return value if isinstance(value, dict) else None
