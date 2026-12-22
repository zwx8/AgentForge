"""Structured patches for acceptance drafts — avoid whole-draft rewrites."""
from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.app.schemas.acceptance_plan import (
    AcceptanceCase,
    AcceptanceDraft,
    AcceptanceFixture,
    coerce_json_equals_expected,
)


def _coerce_case_assertions(payload: dict[str, Any]) -> dict[str, Any]:
    """Heal common LLM assertion shape errors before strict AcceptanceCase parse."""
    data = dict(payload)
    # AcceptanceCase forbids unknown fields; models often invent case-level env.
    data.pop("env", None)
    data.pop("environment", None)
    data.pop("environ", None)
    steps = data.get("steps")
    if not isinstance(steps, list):
        return data
    fixed_steps: list[Any] = []
    for step in steps:
        if not isinstance(step, dict):
            fixed_steps.append(step)
            continue
        step_data = dict(step)
        step_data.pop("env", None)
        step_data.pop("environment", None)
        step_data.pop("environ", None)
        assertions = step_data.get("assertions")
        if not isinstance(assertions, list):
            fixed_steps.append(step_data)
            continue
        fixed_assertions: list[Any] = []
        for assertion in assertions:
            if not isinstance(assertion, dict):
                fixed_assertions.append(assertion)
                continue
            item = dict(assertion)
            kind = item.get("kind")
            if kind == "json_equals" and "expected" in item:
                coerced = coerce_json_equals_expected(item.get("expected"))
                if coerced is not None:
                    item["expected"] = coerced
            elif kind == "exit_code" and "expected" in item:
                expected = item.get("expected")
                if isinstance(expected, int) and 0 <= expected <= 255:
                    item["expected"] = json.dumps(expected)
                elif isinstance(expected, str):
                    text = expected.strip()
                    if text.isdigit() and 0 <= int(text) <= 255:
                        item["expected"] = json.dumps(int(text))
            elif kind == "json_exists":
                # Schema forbids a non-null expected for json_exists.
                if item.get("expected") in ("", None):
                    item["expected"] = None
                if item.get("pointer") is None:
                    item["pointer"] = ""
            fixed_assertions.append(item)
        step_data["assertions"] = fixed_assertions
        fixed_steps.append(step_data)
    data["steps"] = fixed_steps
    return data


def _case_from_payload(payload: dict[str, Any]) -> AcceptanceCase:
    """Validate a case dict via JSON so list fields coerce into strict tuples."""
    prepared = _coerce_case_assertions(payload if isinstance(payload, dict) else {})
    return AcceptanceCase.model_validate_json(
        json.dumps(prepared, ensure_ascii=False, allow_nan=False)
    )


def _fixture_from_payload(payload: dict[str, Any]) -> AcceptanceFixture:
    return AcceptanceFixture.model_validate_json(
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
    )


class AcceptanceDraftRepair(BaseModel):
    """Explicit case/fixture edits against a structurally valid candidate draft.

    Case/fixture payloads are plain dicts (LLM JSON). They are coerced into
    strict AcceptanceCase / AcceptanceFixture only when applied. This avoids
    strict-tuple validation failures on replace_cases during patch parse.
    """

    model_config = ConfigDict(extra="forbid")

    replace_cases: list[dict[str, Any]] = Field(default_factory=list, max_length=24)
    add_cases: list[dict[str, Any]] = Field(default_factory=list, max_length=12)
    remove_case_ids: list[str] = Field(default_factory=list, max_length=12)
    replace_fixtures: list[dict[str, Any]] = Field(default_factory=list, max_length=12)
    add_fixtures: list[dict[str, Any]] = Field(default_factory=list, max_length=12)
    remove_fixture_paths: list[str] = Field(default_factory=list, max_length=12)
    launch: Literal["script", "module"] | None = None

    @field_validator(
        "replace_cases",
        "add_cases",
        "replace_fixtures",
        "add_fixtures",
        mode="before",
    )
    @classmethod
    def _coerce_model_rows(cls, value: Any) -> Any:
        if not isinstance(value, list):
            return value
        rows: list[Any] = []
        for item in value:
            if hasattr(item, "model_dump"):
                row = item.model_dump(mode="json")
            else:
                row = item
            # Strip illegal env blocks early so patch JSON can still parse.
            if isinstance(row, dict) and (
                "case_id" in row or "steps" in row or "kind" in row
            ):
                row = _coerce_case_assertions(row)
            rows.append(row)
        return rows

    def merge_dict(self, base: AcceptanceDraft) -> dict[str, Any]:
        data = base.model_dump(mode="json")
        cases = {case.case_id: case for case in base.cases}
        fixtures = {fixture.path: fixture for fixture in base.fixtures}

        replace_cases = {
            str(case["case_id"]): _case_from_payload(case) for case in self.replace_cases
        }
        add_cases = {
            str(case["case_id"]): _case_from_payload(case) for case in self.add_cases
        }
        remove_cases = set(self.remove_case_ids)
        case_ops = (
            list(replace_cases)
            + list(add_cases)
            + list(self.remove_case_ids)
        )
        if len(case_ops) != len(set(case_ops)):
            raise ValueError("Duplicate or overlapping case repair operations.")
        if not (set(replace_cases) | remove_cases) <= set(cases):
            raise ValueError("Repair replacement/removal case_id does not exist.")
        if set(add_cases) & set(cases):
            raise ValueError("Repair addition case_id already exists.")

        replace_fixtures = {
            str(fixture["path"]): _fixture_from_payload(fixture)
            for fixture in self.replace_fixtures
        }
        add_fixtures = {
            str(fixture["path"]): _fixture_from_payload(fixture)
            for fixture in self.add_fixtures
        }
        remove_fixtures = set(self.remove_fixture_paths)
        fixture_ops = (
            [path.casefold() for path in replace_fixtures]
            + [path.casefold() for path in add_fixtures]
            + [path.casefold() for path in self.remove_fixture_paths]
        )
        if len(fixture_ops) != len(set(fixture_ops)):
            raise ValueError("Duplicate or overlapping fixture repair operations.")
        existing_fixture_keys = {path.casefold(): path for path in fixtures}
        for path in list(replace_fixtures) + list(remove_fixtures):
            if path.casefold() not in existing_fixture_keys:
                raise ValueError("Repair replacement/removal fixture path does not exist.")
        for path in add_fixtures:
            if path.casefold() in existing_fixture_keys:
                raise ValueError("Repair addition fixture path already exists.")

        ordered_case_ids = [case.case_id for case in base.cases if case.case_id not in remove_cases]
        merged_cases = [
            replace_cases.get(case_id, cases[case_id]).model_dump(mode="json")
            for case_id in ordered_case_ids
        ]
        merged_cases.extend(case.model_dump(mode="json") for case in add_cases.values())

        remove_cf = {path.casefold() for path in remove_fixtures}
        ordered_fixture_paths = [
            fixture.path
            for fixture in base.fixtures
            if fixture.path.casefold() not in remove_cf
        ]
        merged_fixtures: list[dict[str, Any]] = []
        for path in ordered_fixture_paths:
            replacement = None
            for key, fixture in replace_fixtures.items():
                if key.casefold() == path.casefold():
                    replacement = fixture
                    break
            merged_fixtures.append(
                (replacement or fixtures[path]).model_dump(mode="json")
            )
        merged_fixtures.extend(
            fixture.model_dump(mode="json") for fixture in add_fixtures.values()
        )

        data["cases"] = merged_cases
        data["fixtures"] = merged_fixtures
        if self.launch is not None:
            data["launch"] = self.launch
        return data

    def apply(self, base: AcceptanceDraft) -> AcceptanceDraft:
        result = AcceptanceDraft.model_validate_json(
            json.dumps(self.merge_dict(base), ensure_ascii=False, allow_nan=False)
        )
        if result == base:
            raise ValueError("Repair must change the candidate draft.")
        return result

    def is_empty(self) -> bool:
        return not (
            self.replace_cases
            or self.add_cases
            or self.remove_case_ids
            or self.replace_fixtures
            or self.add_fixtures
            or self.remove_fixture_paths
            or self.launch is not None
        )

    def prepare_against_base(
        self,
        base: AcceptanceDraft,
        *,
        focus_case_ids: list[str] | None = None,
    ) -> "AcceptanceDraftRepair":
        """Narrow a model patch to failing cases and restore coverage fields.

        When focus_case_ids is set, only those case replacements/removals are kept.
        Missing criterion_indices/steps on a replace_cases entry are restored
        from the base draft so repairs cannot wipe coverage.
        """
        focus = {str(item).strip() for item in (focus_case_ids or []) if str(item).strip()}
        base_cases = {case.case_id: case for case in base.cases}

        replace_cases: list[dict[str, Any]] = []
        skipped_focus = False
        for raw in self.replace_cases:
            if not isinstance(raw, dict) or not raw.get("case_id"):
                raise ValueError("replace_cases entries must include case_id.")
            case_id = str(raw["case_id"])
            if focus and case_id not in focus:
                skipped_focus = True
                continue
            payload = dict(raw)
            prior = base_cases.get(case_id)
            if prior is not None:
                indices = payload.get("criterion_indices")
                if (not isinstance(indices, list) or not indices) and prior.criterion_indices:
                    payload["criterion_indices"] = list(prior.criterion_indices)
                steps = payload.get("steps")
                if (not isinstance(steps, list) or not steps) and prior.steps:
                    payload["steps"] = [
                        step.model_dump(mode="json") for step in prior.steps
                    ]
                if not payload.get("title") and prior.title:
                    payload["title"] = prior.title
                if payload.get("kind") is None and prior.kind:
                    payload["kind"] = prior.kind
                if "requires_model" not in payload:
                    payload["requires_model"] = prior.requires_model
            # Validate early so bind_patch fails with a clear message.
            _case_from_payload(payload)
            replace_cases.append(payload)

        remove_case_ids = [
            case_id
            for case_id in self.remove_case_ids
            if not focus or case_id in focus
        ]
        if focus and any(case_id not in focus for case_id in self.remove_case_ids):
            skipped_focus = True

        # Under focus, ignore unrelated add_cases (they expand scope).
        add_cases = list(self.add_cases)
        if focus and add_cases:
            skipped_focus = True
            add_cases = []

        prepared = self.model_copy(
            update={
                "replace_cases": replace_cases,
                "remove_case_ids": remove_case_ids,
                "add_cases": add_cases,
            }
        )
        if prepared.is_empty():
            if skipped_focus:
                raise ValueError(
                    "Repair patch only touched case_ids outside focus_case_ids; "
                    "replace the failing cases listed in focus_case_ids."
                )
            raise ValueError("Repair patch is empty; change at least one case or fixture.")
        return prepared
