"""Stable, conservative failure classification for acceptance diagnostics."""
from __future__ import annotations

from enum import StrEnum
from typing import Any


class FailureCategory(StrEnum):
    BUSINESS_FAILURE = "business_failure"
    MODEL_FAILURE = "model_failure"
    INFRASTRUCTURE_FAILURE = "infrastructure_failure"
    ACCEPTANCE_PLAN_FAILURE = "acceptance_plan_failure"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    PASSED = "passed"


class AcceptanceFailureClassifier:
    @staticmethod
    def classify(
        *,
        status: str,
        blocked_reason: str | None = None,
        diagnostics: dict[str, Any] | None = None,
        assertion_statuses: tuple[str, ...] = (),
    ) -> FailureCategory:
        diagnostics = diagnostics or {}
        stage = diagnostics.get("stage")
        if status == "passed":
            return FailureCategory.PASSED
        if stage == "launch_validation" or "binding mismatch" in (blocked_reason or "").lower():
            return FailureCategory.ACCEPTANCE_PLAN_FAILURE
        if stage in {"workspace", "dependency_resolution", "dependency_preparation"}:
            return FailureCategory.INFRASTRUCTURE_FAILURE
        gateway = diagnostics.get("model_gateway")
        if isinstance(gateway, dict) and (
            gateway.get("relay_error") or gateway.get("failed")
        ):
            return FailureCategory.MODEL_FAILURE
        reason = (blocked_reason or "").lower()
        if "model" in reason or "gateway" in reason:
            return FailureCategory.MODEL_FAILURE
        if diagnostics.get("timed_out") or diagnostics.get("error_category") in {
            "SSLError", "ProxyError", "PermissionError", "ReadTimeoutError",
            "FileNotFoundError", "ImportError", "ModuleNotFoundError",
        }:
            return FailureCategory.INFRASTRUCTURE_FAILURE
        if status == "blocked":
            return FailureCategory.INFRASTRUCTURE_FAILURE
        if status == "inconclusive":
            return FailureCategory.INSUFFICIENT_EVIDENCE
        if status == "failed" or "failed" in assertion_statuses:
            return FailureCategory.BUSINESS_FAILURE
        return FailureCategory.INSUFFICIENT_EVIDENCE
