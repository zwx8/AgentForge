from __future__ import annotations

from copy import deepcopy
from typing import Any

from backend.app.schemas.acceptance_design_contract import (
    apply_kb_qa_criterion_templates,
    is_local_kb_qa_request,
)
from backend.app.schemas.acceptance_plan import (
    _criterion_skipped_in_acceptance_coverage,
)
from backend.app.schemas.project_design_contract import (
    apply_kb_qa_project_design_contracts,
)


class ProjectPlanNormalizer:
    """Normalize known LLM response field aliases.

    Normalization is intentionally conservative.

    It does not invent missing information, remove unknown
    fields, change project architecture, or bypass schema
    validation — except stripping acceptance_criteria that are
    known engineering-suite / static-architecture-only rows so
    they never enter the black-box acceptance gate (47612 source fix),
    pinning local KB-QA showcase criteria to the platform template,
    and injecting KB design contracts (persistence, embedding model,
    CLI interactive, pytest in requirements).
    """

    @classmethod
    def normalize(
        cls,
        response: dict[str, Any],
        *,
        request: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(response, dict):
            raise TypeError("Project plan response must be a dictionary.")

        normalized = deepcopy(response)

        cls._normalize_dependencies(normalized)
        cls._normalize_acceptance_criteria(normalized, request=request)
        normalized = apply_kb_qa_project_design_contracts(
            normalized, request=request
        )

        return normalized

    @classmethod
    def _normalize_acceptance_criteria(
        cls,
        response: dict[str, Any],
        *,
        request: str | None = None,
    ) -> None:
        """Drop suite-only rows; pin KB-QA briefs to the stable criterion template.

        Heavy-ML bans, ungated-approval architecture claims, pytest-only and
        white-box HTTP observability criteria are enforced elsewhere. Keeping
        them in acceptance_criteria forces black-box batches to cover
        unverifiable oracles (47612). Only rewrite when at least one
        coverable criterion remains so schema min_length=1 still holds.
        """
        criteria = response.get("acceptance_criteria")
        if not isinstance(criteria, list) or not criteria:
            return

        kept: list[Any] = []
        removed = False
        for item in criteria:
            if isinstance(item, str) and _criterion_skipped_in_acceptance_coverage(item):
                removed = True
                continue
            kept.append(item)

        if removed and kept:
            response["acceptance_criteria"] = kept
            criteria = kept

        # Showcase KB-QA: replace free-form planner wording with the platform
        # template so acceptance oracles stop drifting every build.
        if is_local_kb_qa_request(request):
            response["acceptance_criteria"] = apply_kb_qa_criterion_templates(
                criteria,
                request=request,
            )

    @classmethod
    def _normalize_dependencies(
        cls,
        response: dict[str, Any],
    ) -> None:
        dependencies = response.get("dependencies")

        if not isinstance(dependencies, list):
            return

        for dependency in dependencies:
            if not isinstance(dependency, dict):
                continue

            cls._rename_alias(
                dependency,
                alias="description",
                canonical="purpose",
            )

    @staticmethod
    def _rename_alias(
        item: dict[str, Any],
        *,
        alias: str,
        canonical: str,
    ) -> None:
        if alias not in item:
            return

        alias_value = item[alias]

        # Only normalize meaningful text values.
        # Invalid values remain visible to schema validation.
        if not isinstance(alias_value, str) or not alias_value.strip():
            return

        if canonical not in item:
            item[canonical] = item.pop(alias)
            return

        canonical_value = item[canonical]

        # Remove a redundant alias only when both values
        # are identical.
        if isinstance(canonical_value, str) and canonical_value == alias_value:
            item.pop(alias)

        # Conflicting values are intentionally preserved.
        # Strict schema validation will reject the response.
