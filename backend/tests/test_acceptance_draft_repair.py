from __future__ import annotations

import json
from copy import deepcopy
from unittest.mock import Mock

import pytest

from backend.app.agents.generator.acceptance_draft_repair import AcceptanceDraftRepair
from backend.app.agents.generator.acceptance_planning_service import (
    AcceptancePlanningService,
)
from backend.app.agents.generator.checkpoint import fingerprint
from backend.app.schemas.acceptance_plan import AcceptanceDraft, AcceptancePlan
from backend.app.schemas.project_plan import ProjectPlan
from backend.tests.test_acceptance_planning import assertion, step


def _draft_payload() -> dict:
    return {
        "launch": "module",
        "fixtures": [
            {"path": "tickets.json", "content": '[{"ticket_id":"T001"}]\n'},
        ],
        "cases": [
            {
                "case_id": "help",
                "title": "Help",
                "kind": "startup",
                "criterion_indices": [],
                "requires_model": False,
                "steps": [step(["--help"], "usage")],
            },
            {
                "case_id": "ingest_count",
                "title": "Ingest prints count",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["main.py", "ingest", "{fixtures}/tickets.json"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "stdout_contains",
                                "expected": "T001",
                                "basis": "Output should print the count of loaded tickets which is 1",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "other_behavior",
                "title": "Other",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["main.py", "status"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            assertion("stdout_contains", "ok"),
                        ],
                    }
                ],
            },
        ],
    }


def _validated_draft(payload: dict | None = None) -> AcceptanceDraft:
    return AcceptanceDraft.model_validate_json(
        json.dumps(payload if payload is not None else _draft_payload(), ensure_ascii=False)
    )


def test_acceptance_draft_repair_replace_preserves_other_cases():
    base = _validated_draft()
    replacement = base.cases[1].model_dump(mode="json")
    replacement["steps"][0]["assertions"][1]["expected"] = "1"
    result = AcceptanceDraftRepair(replace_cases=[replacement]).apply(base)
    assert result.cases[0] == base.cases[0]
    assert result.cases[2] == base.cases[2]
    assert result.cases[1].steps[0].assertions[1].expected == "1"


def test_acceptance_draft_repair_rejects_empty_and_unknown():
    base = _validated_draft()
    with pytest.raises(ValueError, match="empty|must change"):
        AcceptanceDraftRepair().apply(base)
    with pytest.raises(ValueError, match="does not exist"):
        AcceptanceDraftRepair(remove_case_ids=["missing"]).apply(base)


def test_case_from_payload_coerces_bare_json_equals_expected():
    from backend.app.agents.generator.acceptance_draft_repair import _case_from_payload

    case = _case_from_payload(
        {
            "case_id": "triage_category",
            "title": "Category",
            "kind": "behavior",
            "criterion_indices": [1],
            "requires_model": False,
            "steps": [
                {
                    "argv": ["triage", "T001"],
                    "assertions": [
                        {"kind": "exit_code", "expected": "0", "basis": "ok"},
                        {
                            "kind": "json_equals",
                            "pointer": "/0/category",
                            "expected": "refund",
                            "basis": "category should be refund",
                        },
                    ],
                }
            ],
        }
    )
    assert case.steps[0].assertions[1].expected == '"refund"'


def test_case_from_payload_strips_illegal_env_blocks():
    from backend.app.agents.generator.acceptance_draft_repair import _case_from_payload

    case = _case_from_payload(
        {
            "case_id": "approve_request",
            "title": "Approve writes token file",
            "kind": "behavior",
            "criterion_indices": [1],
            "requires_model": False,
            "env": {"AGENT_DATA_DIR": "{scratch}/data"},
            "steps": [
                {
                    "argv": ["approve", "req-1"],
                    "env": {"AGENT_DATA_DIR": "{scratch}/data"},
                    "assertions": [
                        {"kind": "exit_code", "expected": "0", "basis": "ok"},
                        {
                            "kind": "stdout_contains",
                            "expected": "approved",
                            "basis": "approve prints approved",
                        },
                    ],
                }
            ],
        }
    )
    assert case.case_id == "approve_request"
    dumped = case.model_dump(mode="json")
    assert "env" not in dumped
    assert "env" not in dumped["steps"][0]


def test_repair_model_validator_strips_env_before_prepare():
    base = _validated_draft()
    replacement = base.cases[1].model_dump(mode="json")
    replacement["env"] = {"AGENT_DATA_DIR": "{scratch}/data"}
    replacement["steps"][0]["env"] = {"AGENT_DATA_DIR": "{scratch}/data"}
    replacement["steps"][0]["assertions"][1]["expected"] = "1"
    patch = AcceptanceDraftRepair(replace_cases=[replacement])
    prepared = patch.prepare_against_base(base, focus_case_ids=["ingest_count"])
    assert "env" not in prepared.replace_cases[0]
    result = prepared.apply(base)
    assert result.cases[1].steps[0].assertions[1].expected == "1"


def test_prepare_against_base_focuses_and_restores_criterion_indices():
    base = _validated_draft()
    # Model rewrote an unrelated case and dropped criterion_indices on the focus case.
    noisy = {
        "case_id": "other_behavior",
        "title": "Other rewritten",
        "kind": "behavior",
        "criterion_indices": [1],
        "requires_model": False,
        "steps": [
            {
                "argv": ["main.py", "status"],
                "assertions": [
                    assertion("exit_code", "0"),
                    assertion("stdout_contains", "changed"),
                ],
            }
        ],
    }
    focused = {
        "case_id": "ingest_count",
        "title": "Ingest prints count",
        "kind": "behavior",
        "criterion_indices": [],
        "requires_model": False,
        "steps": [
            {
                "argv": ["main.py", "ingest", "{fixtures}/tickets.json"],
                "assertions": [
                    assertion("exit_code", "0"),
                    {
                        "kind": "stdout_contains",
                        "expected": "1",
                        "basis": "Output should print the count of loaded tickets which is 1",
                    },
                ],
            }
        ],
    }
    prepared = AcceptanceDraftRepair(
        replace_cases=[noisy, focused]
    ).prepare_against_base(base, focus_case_ids=["ingest_count"])
    assert [case["case_id"] for case in prepared.replace_cases] == ["ingest_count"]
    assert prepared.replace_cases[0]["criterion_indices"] == [1]
    result = prepared.apply(base)
    assert result.cases[2].steps[0].assertions[1].expected == "ok"
    assert result.cases[1].steps[0].assertions[1].expected == "1"


def test_prepare_against_base_rejects_out_of_focus_only_patch():
    base = _validated_draft()
    other = base.cases[2].model_dump(mode="json")
    other["title"] = "rewritten unrelated"
    with pytest.raises(ValueError, match="outside focus_case_ids"):
        AcceptanceDraftRepair(replace_cases=[other]).prepare_against_base(
            base, focus_case_ids=["ingest_count"]
        )


def _single_criterion_plan() -> ProjectPlan:
    return ProjectPlan.model_validate(
        {
            "project_name": "ticket_agent",
            "description": "Independent CLI",
            "architecture_summary": "Pure Python CLI",
            "entrypoint": "main.py",
            "files": [
                {
                    "path": "main.py",
                    "kind": "source",
                    "purpose": "CLI",
                    "implementation_requirements": ["Ingest tickets and print count."],
                }
            ],
            "dependencies": [],
            "acceptance_criteria": ["Ingest sample tickets and print the loaded count."],
        }
    )


def test_repair_prefers_structured_patch_over_full_rewrite():
    project = _single_criterion_plan()
    # Two-case draft matches single-criterion plan coverage rules in bind_draft.
    payload = _draft_payload()
    payload["cases"] = payload["cases"][:2]
    draft = _validated_draft(payload)
    plan = AcceptancePlan(
        project_name=project.project_name,
        entrypoint=project.entrypoint,
        request_digest=fingerprint("Build a custom Agent. LLM calls must be mockable."),
        project_plan_digest=fingerprint(project.model_dump(mode="json")),
        criteria=tuple(project.acceptance_criteria),
        draft=draft,
    )
    fixed_case = draft.cases[1].model_dump(mode="json")
    fixed_case["steps"][0]["assertions"][1]["expected"] = "1"
    fixed_case["steps"][0]["assertions"][1]["basis"] = (
        "Output should print the count of loaded tickets which is 1"
    )
    patch = {
        "replace_cases": [fixed_case],
        "add_cases": [],
        "remove_case_ids": [],
        "replace_fixtures": [],
        "add_fixtures": [],
        "remove_fixture_paths": [],
    }
    client = Mock()
    client.chat_json.return_value = patch
    service = AcceptancePlanningService(client, max_attempts=2)
    repaired = service.repair(
        request="Build a custom Agent. LLM calls must be mockable.",
        project_plan=project,
        acceptance_plan=plan,
        feedback={
            "review": {"status": "rejected"},
            "execution_issues": [
                "ingest_count step 1: stdout_contains expected='T001' is only a ticket id; "
                "basis claims 1 tickets — assert '1'."
            ],
            "focus_case_ids": ["ingest_count"],
        },
    )
    assert client.chat_json.call_count == 1
    schema = client.chat_json.call_args.kwargs.get("json_schema")
    assert schema == AcceptanceDraftRepair.model_json_schema()
    assert repaired.draft.cases[1].steps[0].assertions[1].expected == "1"
    assert repaired.draft.cases[1].criterion_indices == (1,)


def test_repair_falls_back_to_full_draft_when_patch_invalid():
    project = _single_criterion_plan()
    payload = _draft_payload()
    payload["cases"] = payload["cases"][:2]
    draft = _validated_draft(payload)
    plan = AcceptancePlan(
        project_name=project.project_name,
        entrypoint=project.entrypoint,
        request_digest=fingerprint("Build a custom Agent."),
        project_plan_digest=fingerprint(project.model_dump(mode="json")),
        criteria=tuple(project.acceptance_criteria),
        draft=draft,
    )
    full = deepcopy(payload)
    full["cases"][1]["steps"][0]["assertions"][1]["expected"] = "1"
    empty_patch = {
        "replace_cases": [],
        "add_cases": [],
        "remove_case_ids": [],
        "replace_fixtures": [],
        "add_fixtures": [],
        "remove_fixture_paths": [],
    }
    client = Mock()
    client.chat_json.side_effect = [empty_patch, empty_patch, full]
    service = AcceptancePlanningService(client, max_attempts=2)
    repaired = service.repair(
        request="Build a custom Agent.",
        project_plan=project,
        acceptance_plan=plan,
        feedback={"review": {"status": "rejected"}, "execution_issues": []},
    )
    assert repaired.draft.cases[1].steps[0].assertions[1].expected == "1"
    assert client.chat_json.call_count >= 2
