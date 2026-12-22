import json
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from backend.app.agents.generator.acceptance_planning_service import (
    AcceptancePlanningError,
    AcceptancePlanningService,
)
from backend.app.agents.generator.checkpoint import fingerprint
from backend.app.llm.base import LLMConnectionError, LLMResponseError
from backend.app.schemas.acceptance_plan import AcceptanceAssertion, AcceptanceDraft, AcceptancePlan
from backend.app.schemas.project_plan import ProjectPlan

REQUEST = "Build an independent CLI that converts input to uppercase."


def make_plan():
    return ProjectPlan.model_validate({
        "project_name": "uppercase_agent", "description": "Independent CLI",
        "architecture_summary": "Pure Python CLI", "entrypoint": "main.py",
        "files": [{"path": "main.py", "kind": "source", "purpose": "CLI", "implementation_requirements": ["Read input and print uppercase."]}],
        "dependencies": [], "acceptance_criteria": ["Convert input to uppercase.", "Reject empty input."],
    })


def assertion(kind, expected, **kwargs):
    return {"kind": kind, "expected": expected, "basis": "Independent expected behavior.", **kwargs}


def step(argv, expected, exit_code="0"):
    return {"argv": argv, "assertions": [assertion("exit_code", exit_code), assertion("stdout_contains", expected)]}


def make_draft():
    return {"launch": "script", "fixtures": [], "cases": [
        {"case_id": "help", "title": "Help", "kind": "startup", "criterion_indices": [], "requires_model": False, "steps": [step(["--help"], "usage:")]},
        {"case_id": "uppercase", "title": "Uppercase", "kind": "behavior", "criterion_indices": [1], "requires_model": False, "steps": [step(["--text", "abc"], "ABC")]},
        {"case_id": "empty", "title": "Reject empty", "kind": "negative", "criterion_indices": [2], "requires_model": False, "steps": [step(["--text", ""], "empty", "2")]},
    ]}


def test_service_binds_reviewed_plan():
    project = make_plan()
    client = Mock()
    client.chat_json.return_value = make_draft()
    result = AcceptancePlanningService(client).generate(request=REQUEST, project_plan=project)
    assert result.status == "draft"
    assert result.project_plan_digest == fingerprint(project.model_dump(mode="json"))
    assert result.request_digest == fingerprint(REQUEST)
    assert result.entrypoint == project.entrypoint
    assert result.criteria == tuple(project.acceptance_criteria)
    assert AcceptancePlan.model_validate_json(result.model_dump_json()) == result
    assert client.chat_json.call_count == 1


def test_draft_cannot_self_approve():
    draft = make_draft()
    draft["status"] = "approved"
    with pytest.raises(ValidationError):
        AcceptanceDraft.model_validate_json(json.dumps(draft))


def test_draft_immutable():
    client = Mock()
    client.chat_json.return_value = make_draft()
    result = AcceptancePlanningService(client).generate(request=REQUEST, project_plan=make_plan())
    with pytest.raises(ValidationError):
        result.draft.cases[0].title = "changed"
    assert isinstance(result.draft.cases, tuple)


@pytest.mark.parametrize("change", ["duplicate_id", "no_startup", "exit_only", "unsafe_fixture", "fixture_conflict", "unknown_field"])
def test_invalid_drafts(change):
    draft = make_draft()
    if change == "duplicate_id":
        draft["cases"][1]["case_id"] = "help"
    elif change == "no_startup":
        draft["cases"].pop(0)
    elif change == "exit_only":
        draft["cases"][1]["steps"][0]["assertions"].pop()
    elif change == "unsafe_fixture":
        draft["fixtures"] = [{"path": "../outside.txt", "content": "data"}]
    elif change == "fixture_conflict":
        draft["fixtures"] = [{"path": "data", "content": "x"}, {"path": "Data/file.txt", "content": "y"}]
    else:
        draft["cases"][1]["steps"][0]["command"] = "arbitrary shell"
    client = Mock()
    client.chat_json.return_value = draft
    with pytest.raises(AcceptancePlanningError):
        AcceptancePlanningService(client, max_attempts=1).generate(request=REQUEST, project_plan=make_plan())


@pytest.mark.parametrize("indices", [[1], [3]])
def test_coverage_failure(indices):
    draft = make_draft()
    draft["cases"][2]["criterion_indices"] = indices
    client = Mock()
    client.chat_json.return_value = draft
    with pytest.raises(AcceptancePlanningError):
        AcceptancePlanningService(client, max_attempts=1).generate(request=REQUEST, project_plan=make_plan())


def test_retry_feedback():
    invalid = make_draft()
    invalid["cases"][2]["criterion_indices"] = [1]
    client = Mock()
    client.chat_json.side_effect = [invalid, make_draft()]
    result = AcceptancePlanningService(client).generate(request=REQUEST, project_plan=make_plan())
    assert result.status == "draft"
    assert client.chat_json.call_count == 2
    assert "Uncovered criteria" in client.chat_json.call_args.args[0][1]["content"]


def test_transport_failure_retries_then_fails():
    client = Mock()
    client.chat_json.side_effect = LLMConnectionError("offline")
    with pytest.raises(AcceptancePlanningError, match="model request failed"):
        AcceptancePlanningService(client).generate(request=REQUEST, project_plan=make_plan())
    assert client.chat_json.call_count == 2


def test_transport_failure_recovers_on_retry():
    client = Mock()
    client.chat_json.side_effect = [LLMConnectionError("timeout"), make_draft()]
    result = AcceptancePlanningService(client).generate(request=REQUEST, project_plan=make_plan())
    assert result.status == "draft"
    assert client.chat_json.call_count == 2


def test_invalid_response_retry():
    client = Mock()
    client.chat_json.side_effect = [LLMResponseError("bad JSON"), make_draft()]
    assert AcceptancePlanningService(client).generate(request=REQUEST, project_plan=make_plan()).status == "draft"


@pytest.mark.parametrize("kwargs", [
    {"kind": "json_equals", "pointer": "/a", "expected": '{"a":1,"a":2}'},
    {"kind": "json_equals", "pointer": "/a", "expected": "1e999"},
    {"kind": "json_equals", "pointer": "bad", "expected": "1"},
    {"kind": "json_number_close", "pointer": "/a", "expected": "true", "tolerance": 0.1},
    {"kind": "exit_code", "expected": "true"},
])
def test_bad_assertion(kwargs):
    with pytest.raises(ValidationError):
        AcceptanceAssertion(basis="Independent expected result", **kwargs)


def test_numeric_assertion():
    a = AcceptanceAssertion(kind="json_number_close", pointer="/mean", expected="75.67", tolerance=0.01, basis="Independent calculation")
    assert a.tolerance == 0.01


def test_normalize_rewrites_weak_contains_placeholders():
    from backend.app.agents.generator.acceptance_planning_prompt import AcceptanceBatch
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )
    from backend.app.schemas.acceptance_plan import acceptance_case_feasibility_issues

    raw = {
        "launch": "script",
        "fixtures": [],
        "cases": [
            {
                "case_id": "startup_cli_error",
                "title": "bad flag",
                "kind": "startup",
                "criterion_indices": [],
                "requires_model": False,
                "steps": [{
                    "argv": ["--bad"],
                    "assertions": [
                        assertion("exit_code", "1"),
                        assertion("stderr_contains", "1"),
                    ],
                }],
            },
            {
                "case_id": "behavior_create_query",
                "title": "create",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [{
                    "argv": ["create"],
                    "assertions": [
                        assertion("exit_code", "0"),
                        assertion("stdout_contains", "1"),
                    ],
                }],
            },
            {
                "case_id": "behavior_update_pending",
                "title": "pending",
                "kind": "behavior",
                "criterion_indices": [2],
                "requires_model": False,
                "steps": [{
                    "argv": ["update"],
                    "assertions": [
                        assertion("exit_code", "0"),
                        assertion("stdout_contains", "1"),
                    ],
                }],
            },
            {
                "case_id": "behavior_approve_command",
                "title": "approve",
                "kind": "behavior",
                "criterion_indices": [3],
                "requires_model": False,
                "steps": [{
                    "argv": ["approve"],
                    "assertions": [
                        assertion("exit_code", "0"),
                        assertion("stdout_not_contains", "1"),
                    ],
                }],
            },
            {
                "case_id": "behavior_update_with_token",
                "title": "token",
                "kind": "behavior",
                "criterion_indices": [4],
                "requires_model": False,
                "steps": [{
                    "argv": ["update", "--token", "x"],
                    "assertions": [
                        assertion("exit_code", "0"),
                        assertion("stdout_contains", "1"),
                    ],
                }],
            },
        ],
    }
    fixed = _normalize_acceptance_payload(raw)
    batch = AcceptanceBatch.model_validate_json(json.dumps(fixed))
    assert acceptance_case_feasibility_issues(batch.cases) == []
    expected = {
        "startup_cli_error": "unrecognized",
        "behavior_create_query": "pending",
        "behavior_update_pending": "pending",
        "behavior_approve_command": "pending",
        "behavior_update_with_token": "approved",
    }
    for case in batch.cases:
        contains = [a for a in case.steps[0].assertions if a.kind != "exit_code"][0]
        assert contains.expected == expected[case.case_id]


def test_service_accepts_weak_contains_after_normalize():
    project = make_plan()
    client = Mock()
    draft = make_draft()
    draft["cases"][0]["steps"][0]["assertions"][1]["expected"] = "1"
    draft["cases"][1]["case_id"] = "behavior_create_uppercase"
    draft["cases"][1]["steps"][0]["assertions"][1]["expected"] = "1"
    client.chat_json.return_value = draft
    result = AcceptancePlanningService(client).generate(request=REQUEST, project_plan=project)
    assert result.draft.cases[0].steps[0].assertions[1].expected == "usage"
    assert result.draft.cases[1].steps[0].assertions[1].expected == "pending"


def test_normalize_uses_basis_and_fixtures_not_title_false_positives():
    from backend.app.agents.generator.acceptance_planning_prompt import AcceptanceBatch
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )
    from backend.app.schemas.acceptance_plan import acceptance_case_feasibility_issues

    raw = {
        "launch": "script",
        "fixtures": [
            {"path": "customer.json", "content": '{"company": "Test Company", "id": "c1"}'},
        ],
        "cases": [
            {
                "case_id": "query_customer",
                "title": "Test query customer without approval",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [{
                    "argv": ["query", "{fixtures}/customer.json"],
                    "assertions": [
                        assertion("exit_code", "0"),
                        {
                            "kind": "stdout_contains",
                            "expected": "1",
                            "basis": "Output should contain customer name from fixture",
                        },
                    ],
                }],
            },
            {
                "case_id": "modify_pending",
                "title": "Test modify customer without token returns pending",
                "kind": "behavior",
                "criterion_indices": [2],
                "requires_model": False,
                "steps": [{
                    "argv": ["modify"],
                    "assertions": [
                        assertion("exit_code", "0"),
                        {
                            "kind": "stdout_contains",
                            "expected": "0",
                            "basis": "Output should indicate pending status",
                        },
                    ],
                }],
            },
            {
                "case_id": "test_unit_tests_execution",
                "title": "Execute unit tests with approval manager coverage",
                "kind": "behavior",
                "criterion_indices": [3],
                "requires_model": False,
                "steps": [{
                    "argv": ["-m", "pytest"],
                    "assertions": [
                        assertion("exit_code", "0"),
                        {
                            "kind": "stdout_contains",
                            "expected": "1",
                            "basis": "Pytest output should indicate tests passed",
                        },
                    ],
                }],
            },
        ],
    }
    fixed = _normalize_acceptance_payload(raw)
    batch = AcceptanceBatch.model_validate_json(json.dumps(fixed))
    assert acceptance_case_feasibility_issues(batch.cases) == []
    # pytest/unittest runner cases are dropped; engineering suite is gated earlier.
    assert "test_unit_tests_execution" not in {case.case_id for case in batch.cases}
    expected = {
        "query_customer": "Test Company",
        "modify_pending": "pending",
    }
    for case in batch.cases:
        contains = [a for a in case.steps[0].assertions if a.kind != "exit_code"][0]
        assert contains.expected == expected[case.case_id]


def test_normalize_rewrites_multi_turn_dialogue_exit_digit():
    from backend.app.agents.generator.acceptance_planning_prompt import AcceptanceBatch
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )
    from backend.app.schemas.acceptance_plan import acceptance_case_feasibility_issues

    raw = {
        "launch": "script",
        "fixtures": [],
        "cases": [{
            "case_id": "multi_turn_dialogue",
            "title": "Multi-turn chat about Alice",
            "kind": "behavior",
            "criterion_indices": [1],
            "requires_model": False,
            "steps": [{
                "argv": ["chat"],
                "stdin": "hello Alice\n",
                "assertions": [
                    assertion("exit_code", "0"),
                    assertion("stdout_contains", "0"),
                ],
            }],
        }],
    }
    fixed = _normalize_acceptance_payload(raw)
    batch = AcceptanceBatch.model_validate_json(json.dumps(fixed))
    assert acceptance_case_feasibility_issues(batch.cases) == []
    contains = [a for a in batch.cases[0].steps[0].assertions if a.kind != "exit_code"][0]
    assert contains.expected == "hello"


def test_normalize_encodes_bare_json_equals_strings():
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )
    from backend.app.schemas.acceptance_plan import AcceptanceAssertion, coerce_json_equals_expected

    assert coerce_json_equals_expected("pending") == '"pending"'
    assert coerce_json_equals_expected('"approved"') == '"approved"'
    assert coerce_json_equals_expected("true") == "true"
    assert coerce_json_equals_expected(True) == "true"

    raw = {
        "launch": "script",
        "cases": [{
            "case_id": "behavior_create_query",
            "title": "create",
            "kind": "behavior",
            "criterion_indices": [1],
            "requires_model": False,
            "steps": [{
                "argv": ["create"],
                "assertions": [
                    assertion("exit_code", "0"),
                    {
                        "kind": "json_equals",
                        "expected": "pending",
                        "pointer": "/status",
                        "basis": "status after create",
                    },
                ],
            }],
        }],
    }
    fixed = _normalize_acceptance_payload(raw)
    expected = fixed["cases"][0]["steps"][0]["assertions"][1]["expected"]
    assert expected == '"pending"'
    AcceptanceAssertion.model_validate(fixed["cases"][0]["steps"][0]["assertions"][1])


def test_normalize_uses_ticket_entity_instead_of_pending():
    from backend.app.agents.generator.acceptance_planning_prompt import AcceptanceBatch
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )
    from backend.app.schemas.acceptance_plan import (
        acceptance_case_feasibility_issues,
        suggest_contains_expected,
    )

    suggestion = suggest_contains_expected(
        case_id="draft_ticket",
        case_kind="behavior",
        assertion_kind="stdout_contains",
        argv=["draft", "TICKET001"],
        title="draft references ticket",
        basis="Draft should reference ticket_id TICKET001",
        fixtures=[{"path": "t.json", "content": '[{"ticket_id":"TICKET001"}]'}],
    )
    assert suggestion == "TICKET001"

    raw = {
        "launch": "script",
        "fixtures": [{"path": "t.json", "content": '[{"ticket_id":"TICKET001"}]'}],
        "cases": [{
            "case_id": "draft_ticket",
            "title": "draft references ticket",
            "kind": "behavior",
            "criterion_indices": [1],
            "requires_model": False,
            "steps": [{
                "argv": ["draft", "TICKET001"],
                "assertions": [
                    assertion("exit_code", "0"),
                    {
                        "kind": "stdout_contains",
                        "expected": "1",
                        "basis": "Draft should reference ticket_id TICKET001",
                    },
                ],
            }],
        }],
    }
    fixed = _normalize_acceptance_payload(raw)
    contains = fixed["cases"][0]["steps"][0]["assertions"][1]
    assert contains["expected"] == "TICKET001"
    batch = AcceptanceBatch.model_validate_json(json.dumps(fixed))
    assert acceptance_case_feasibility_issues(batch.cases, fixtures=fixed["fixtures"]) == []


def test_suggest_returns_none_when_entity_proof_lacks_safe_rewrite():
    from backend.app.schemas.acceptance_plan import suggest_contains_expected

    # Entity proof with no argv/fixture/basis literal → cannot safely rewrite.
    assert suggest_contains_expected(
        case_id="verify_customer_record",
        case_kind="behavior",
        assertion_kind="stdout_contains",
        argv=["show-record"],
        title="show record",
        basis="Output must include the customer_id from the request",
        fixtures=[],
    ) is None


def test_suggest_does_not_invent_domain_cli_vocabulary():
    from backend.app.schemas.acceptance_plan import suggest_contains_expected

    # No evidenced business substring → do not invent "ingested"/"P0"/etc.
    assert suggest_contains_expected(
        case_id="ingest_records",
        case_kind="behavior",
        assertion_kind="stdout_contains",
        argv=["ingest", "{fixtures}/data.json"],
        title="ingest",
        basis="command succeeded",
        fixtures=[],
    ) is None


def test_suggest_ignores_configish_fixture_keys():
    from backend.app.schemas.acceptance_plan import suggest_contains_expected

    assert suggest_contains_expected(
        case_id="draft_cli_generates_reply",
        case_kind="behavior",
        assertion_kind="stdout_contains",
        argv=["draft", "TICKET001"],
        title="draft reply",
        basis="Draft should reference ticket_id TICKET001",
        fixtures=[{
            "path": "rules.yaml",
            "content": "customer_level_bonus: 10\npriority_weight: 2\n",
        }],
    ) == "TICKET001"


def test_batch_normalize_uses_prior_fixtures_for_weak_oracle():
    """Batch 2 weak oracles must rewrite using batch-1 fixtures (the live failure mode)."""
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )
    from backend.app.schemas.acceptance_plan import acceptance_case_feasibility_issues
    from backend.app.agents.generator.acceptance_planning_prompt import AcceptanceBatch

    prior = [{"path": "tickets.json", "content": '[{"ticket_id":"TICKET001","subject":"退款"}]'}]
    batch_raw = {
        "launch": "script",
        "fixtures": [],
        "cases": [{
            "case_id": "draft_cli_generates_reply",
            "title": "draft reply",
            "kind": "behavior",
            "criterion_indices": [5],
            "requires_model": True,
            "steps": [
                {
                    "argv": ["ingest", "{fixtures}/tickets.json"],
                    "assertions": [
                        assertion("exit_code", "0"),
                        assertion("stdout_contains", "ingested"),
                    ],
                },
                {
                    "argv": ["draft", "TICKET001"],
                    "assertions": [
                        assertion("exit_code", "0"),
                        {
                            "kind": "stdout_contains",
                            "expected": "T",
                            "basis": "Draft should reference ticket_id TICKET001",
                        },
                    ],
                },
            ],
        }],
    }
    fixed = _normalize_acceptance_payload({
        **batch_raw,
        "fixtures": prior + list(batch_raw["fixtures"]),
    })
    # Strip prior fixtures the way batch validate does.
    fixed["fixtures"] = []
    batch = AcceptanceBatch.model_validate_json(json.dumps(fixed))
    assert batch.cases[0].steps[1].assertions[1].expected == "TICKET001"
    assert acceptance_case_feasibility_issues(batch.cases, fixtures=prior) == []


def test_feasibility_rejects_truncated_json_equals_strings():
    from backend.app.schemas.acceptance_plan import (
        acceptance_case_feasibility_issues,
        suggest_json_equals_expected,
    )

    fixtures = [
        {
            "path": "tickets.csv",
            "content": "id,category,priority\nT001,refund,P0\n",
        }
    ]
    draft = {
        "launch": "module",
        "fixtures": fixtures,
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
                "case_id": "triage",
                "title": "Triage refund as P0",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["triage", "{fixtures}/tickets.csv", "--out", "{scratch}/out.json"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "json_equals",
                                "pointer": "/category",
                                "expected": '"r"',
                                "basis": 'Fixture category is "refund".',
                            },
                        ],
                    }
                ],
            },
        ],
    }
    batch = AcceptanceDraft.model_validate_json(json.dumps(draft))
    issues = acceptance_case_feasibility_issues(batch.cases, fixtures=batch.fixtures)
    assert any("json_equals" in item for item in issues)
    assert any("unusable" in item or "truncated" in item for item in issues)
    assert any('"refund"' in item for item in issues)

    suggestion = suggest_json_equals_expected(
        case_id="triage",
        pointer="/category",
        expected='"r"',
        basis='Fixture category is "refund".',
        fixtures=fixtures,
    )
    assert suggestion == '"refund"'

    # Full literal is fine.
    draft["cases"][1]["steps"][0]["assertions"][1]["expected"] = '"refund"'
    ok = AcceptanceDraft.model_validate_json(json.dumps(draft))
    assert acceptance_case_feasibility_issues(ok.cases, fixtures=ok.fixtures) == []


def test_suggest_completes_priority_and_cjk_truncation():
    from backend.app.schemas.acceptance_plan import suggest_json_equals_expected

    fixtures = [
        {
            "path": "rules.yaml",
            "content": "category_rules:\n  refund:\n    - 退款\npriority_thresholds:\n  P0: 8\n",
        }
    ]
    assert (
        suggest_json_equals_expected(
            case_id="priority",
            pointer="/0/priority_level",
            expected='"P"',
            basis="maps to P0 after scoring",
            fixtures=fixtures,
        )
        == '"P0"'
    )
    assert (
        suggest_json_equals_expected(
            case_id="triage_classify_tickets",
            pointer="/0/category",
            expected='"退"',
            basis="T001 has '退款' keyword which matches refund category rules",
            fixtures=fixtures,
        )
        == '"refund"'
    )
    # Exit-code leakage (JSON 0) into /category must rewrite to taxonomy label
    # "refund", not the subject keyword "退款".
    assert (
        suggest_json_equals_expected(
            case_id="rules_modification",
            pointer="/0/category",
            expected="0",
            basis="With default rules, the ticket containing '退款' should be classified as 'refund'",
            fixtures=fixtures,
        )
        == '"refund"'
    )
    assert (
        suggest_json_equals_expected(
            case_id="rules_modification",
            pointer="/0/category",
            expected="0",
            basis="With modified rules, the ticket should be classified as 'other'",
            fixtures=fixtures,
        )
        == '"other"'
    )


def test_json_equals_rewrites_subject_keyword_when_basis_says_category_should_be():
    """Basis 'category should be refund' beats a Chinese subject keyword expected."""
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )
    from backend.app.schemas.acceptance_plan import (
        _category_label_from_evidence,
        _json_equals_expected_unusable,
        suggest_json_equals_expected,
    )

    basis = (
        "T001 has subject '退款相关' which matches '退款' keyword in "
        "rules.yaml categories.refund.keywords, so category should be 'refund'"
    )
    assert _category_label_from_evidence(basis) == "refund"
    assert _json_equals_expected_unusable(
        '"退款相关"', pointer="/0/category", basis=basis
    )
    assert (
        suggest_json_equals_expected(
            case_id="rules_yaml",
            pointer="/0/category",
            expected='"退款相关"',
            basis=basis,
            fixtures=[],
        )
        == '"refund"'
    )
    payload = {
        "launch": "module",
        "fixtures": [],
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
                "case_id": "rules_yaml",
                "title": "Rules classify refund",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [
                            "python",
                            "-c",
                            "print(open('{scratch}/out.json', encoding='utf-8').read())",
                        ],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "json_equals",
                                "pointer": "/0/category",
                                "expected": '"退款相关"',
                                "basis": basis,
                            },
                        ],
                    }
                ],
            },
        ],
    }
    fixed = _normalize_acceptance_payload(payload)
    json_equals = next(
        assertion
        for step in fixed["cases"][1]["steps"]
        for assertion in step["assertions"]
        if assertion.get("kind") == "json_equals"
    )
    assert json_equals["expected"] == '"refund"'


def test_normalize_upgrades_category_json_exists_to_json_equals():
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )

    basis = (
        "T001 matches refund keywords in categories.refund.keywords, "
        "so category should be 'refund'"
    )
    payload = {
        "launch": "module",
        "fixtures": [],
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
                "case_id": "rules_yaml",
                "title": "Rules classify refund",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [
                            "python",
                            "-c",
                            "print(open('{scratch}/out.json', encoding='utf-8').read())",
                        ],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "json_exists",
                                "pointer": "/0/category",
                                "basis": basis,
                            },
                        ],
                    }
                ],
            },
        ],
    }
    fixed = _normalize_acceptance_payload(payload)
    assertion_row = next(
        assertion
        for step in fixed["cases"][1]["steps"]
        for assertion in step["assertions"]
        if assertion.get("kind") == "json_equals"
        or (
            assertion.get("kind") == "json_exists"
            and "/category" in str(assertion.get("pointer") or "")
        )
    )
    assert assertion_row["kind"] == "json_equals"
    assert assertion_row["expected"] == '"refund"'


def test_json_equals_rejects_exit_code_digit_on_category_pointer():
    from backend.app.schemas.acceptance_plan import (
        AcceptanceDraft,
        acceptance_case_feasibility_issues,
        suggest_json_equals_expected,
    )

    assert (
        suggest_json_equals_expected(
            case_id="rules_modification",
            pointer="/0/category",
            expected="0",
            basis="ticket should be classified as 'refund'",
            fixtures=[],
        )
        == '"refund"'
    )
    draft = {
        "launch": "module",
        "fixtures": [],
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
                "case_id": "rules_modification",
                "title": "Rules change classification",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["triage", "--output", "{scratch}/out.json"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "json_equals",
                                "pointer": "/0/category",
                                "expected": "0",
                                "basis": "classified as 'refund'",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    batch = AcceptanceDraft.model_validate_json(json.dumps(draft))
    issues = acceptance_case_feasibility_issues(batch.cases, fixtures=batch.fixtures)
    assert any("json_equals" in item and "refund" in item for item in issues)


def test_mockable_requirement_allows_requires_model_true_as_gateway_mock():
    """Mockable LLM policy: requires_model=true means platform ModelGateway mock."""
    from backend.app.schemas.acceptance_plan import (
        AcceptanceDraft,
        acceptance_case_feasibility_issues,
    )

    draft = {
        "launch": "module",
        "fixtures": [],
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
                "case_id": "draft_generates_reply",
                "title": "Draft reply",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": True,
                "steps": [
                    {
                        "argv": ["draft", "--ticket", "T001"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            assertion("stdout_contains", "T001"),
                        ],
                    }
                ],
            },
        ],
    }
    batch = AcceptanceDraft.model_validate_json(json.dumps(draft))
    issues = acceptance_case_feasibility_issues(
        batch.cases,
        fixtures=batch.fixtures,
        request="LLM 调用必须 Mock；draft 命令 Mock Ollama。",
    )
    assert not any("requires_model=true" in item and "mockable" in item for item in issues)
    assert not any("ModelGateway" in item for item in issues)


def test_heal_acceptance_plan_rewrites_known_junk_oracles():
    """Batch-1 strategy: deterministic heal before expensive independent review."""
    from backend.app.agents.generator.acceptance_planning_service import (
        heal_acceptance_plan,
    )
    from backend.app.agents.generator.checkpoint import fingerprint
    from backend.app.schemas.acceptance_plan import (
        AcceptanceDraft,
        AcceptancePlan,
        acceptance_feasibility_issues,
    )
    from backend.app.schemas.project_plan import ProjectPlan

    project = ProjectPlan.model_validate(
        {
            "project_name": "ticket_agent",
            "description": "CLI agent",
            "architecture_summary": "Pure Python",
            "entrypoint": "main.py",
            "files": [
                {
                    "path": "main.py",
                    "kind": "source",
                    "purpose": "CLI",
                    "implementation_requirements": ["Ingest and triage tickets."],
                }
            ],
            "dependencies": [],
            "acceptance_criteria": ["Ingest tickets and print loaded count."],
        }
    )
    request = "Build a ticket agent. LLM calls must be mockable. draft 允许 Mock Ollama。"
    draft = {
        "launch": "module",
        "fixtures": [
            {
                "path": "tickets.json",
                "content": json.dumps(
                    [{"ticket_id": "T001", "content": "退款"}],
                    ensure_ascii=False,
                ),
            }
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
                "case_id": "ingest_json",
                "title": "Ingest prints ticket count",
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
                                "basis": (
                                    "Output should print the count of loaded tickets "
                                    "which is 1"
                                ),
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "draft_generation",
                "title": "Draft reply",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["main.py", "draft", "T001", "--model", "qwen2.5"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            assertion("stdout_contains", "T001"),
                        ],
                    }
                ],
            },
        ],
    }
    plan = AcceptancePlan(
        project_name=project.project_name,
        entrypoint=project.entrypoint,
        request_digest=fingerprint(request),
        project_plan_digest=fingerprint(project.model_dump(mode="json")),
        criteria=tuple(project.acceptance_criteria),
        draft=AcceptanceDraft.model_validate_json(json.dumps(draft)),
    )
    healed = heal_acceptance_plan(plan, request=request)
    by_id = {case.case_id: case for case in healed.draft.cases}
    assert by_id["ingest_json"].steps[0].assertions[1].expected == "1"
    assert by_id["draft_generation"].requires_model is True
    assert acceptance_feasibility_issues(healed, request=request) == []


def test_failed_acceptance_case_ids_extracts_focus_set():
    from backend.app.agents.generator.acceptance_plan_reviewer import (
        failed_acceptance_case_ids,
    )

    report = {
        "status": "rejected",
        "review": {
            "cases": [
                {"case_id": "ok_case", "verdict": "pass", "reason": "fine"},
                {"case_id": "ingest_json", "verdict": "fail", "reason": "weak"},
                {"case_id": "draft_generation", "verdict": "uncertain", "reason": "mock"},
                {"case_id": "ingest_json", "verdict": "fail", "reason": "dup"},
            ]
        },
    }
    assert failed_acceptance_case_ids(report) == ["ingest_json", "draft_generation"]
    assert failed_acceptance_case_ids(None) == []


def test_category_counts_numeric_one_is_usable():
    from backend.app.schemas.acceptance_plan import _json_equals_expected_unusable

    assert (
        _json_equals_expected_unusable(
            "1",
            pointer="/category_counts/refund",
            basis="refund count is 1",
        )
        is False
    )
    assert (
        _json_equals_expected_unusable(
            '"Report"',
            pointer="/category_counts/refund",
            basis="refund count is 1",
        )
        is True
    )


def test_normalize_restores_criterion_indices_from_previous_draft():
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )

    previous = {
        "launch": "module",
        "fixtures": [],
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
                "case_id": "sample_tickets_count",
                "title": "Sample count",
                "kind": "behavior",
                "criterion_indices": [1, 2],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["python", "-c", "print(15)"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            assertion("stdout_contains", "15"),
                        ],
                    }
                ],
            },
        ],
    }
    broken = {
        "launch": "module",
        "fixtures": [],
        "cases": [
            previous["cases"][0],
            {
                **previous["cases"][1],
                "criterion_indices": [],
                "steps": [],
            },
        ],
    }
    fixed = _normalize_acceptance_payload(broken, previous_draft=previous)
    assert fixed["cases"][1]["criterion_indices"] == [1, 2]
    assert len(fixed["cases"][1]["steps"]) == 1


def test_count_basis_which_is_n_rewrites_ticket_id_oracle():
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )
    from backend.app.schemas.acceptance_plan import (
        AcceptanceDraft,
        _count_from_basis,
        acceptance_case_feasibility_issues,
        suggest_contains_expected,
    )

    assert _count_from_basis("print the count of loaded tickets which is 15") == 15
    assert (
        suggest_contains_expected(
            case_id="ingest_json",
            case_kind="behavior",
            assertion_kind="stdout_contains",
            argv=["main.py", "ingest", "{fixtures}/sample_tickets.json"],
            title="Ingest command reads JSON file and prints ticket count",
            basis="Output should print the count of loaded tickets which is 15",
            expected="T001",
        )
        == "15"
    )

    payload = {
        "launch": "module",
        "fixtures": [
            {
                "path": "sample_tickets.json",
                "content": json.dumps(
                    [{"ticket_id": "T001"} for _ in range(15)],
                    ensure_ascii=False,
                ),
            }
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
                "case_id": "ingest_json",
                "title": "Ingest command reads JSON file and prints ticket count",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["main.py", "ingest", "{fixtures}/sample_tickets.json"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "stdout_contains",
                                "expected": "T001",
                                "basis": (
                                    "Output should print the count of loaded tickets "
                                    "which is 15"
                                ),
                            },
                        ],
                    }
                ],
            },
        ],
    }
    fixed = _normalize_acceptance_payload(payload)
    assert fixed["cases"][1]["steps"][0]["assertions"][1]["expected"] == "15"
    draft = AcceptanceDraft.model_validate_json(json.dumps(fixed))
    assert acceptance_case_feasibility_issues(draft.cases, fixtures=draft.fixtures) == []


def test_mockable_llm_cli_uses_gateway_and_strips_env_argv():
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )
    from backend.app.schemas.acceptance_plan import (
        AcceptanceDraft,
        acceptance_case_feasibility_issues,
    )

    request = "LLM 调用必须可 Mock；draft 允许 Mock Ollama。"
    weak = {
        "launch": "module",
        "fixtures": [],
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
                "case_id": "draft_generation",
                "title": "Draft command generates reply draft",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [
                            "MOCK_LLM=1",
                            "main.py",
                            "draft",
                            "T001",
                            "--model",
                            "qwen2.5",
                        ],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "stdout_contains",
                                "expected": "ticket",
                                "basis": "Draft output should reference ticket ID T001",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    before = AcceptanceDraft.model_validate_json(json.dumps(weak))
    issues = acceptance_case_feasibility_issues(
        before.cases,
        fixtures=before.fixtures,
        request=request,
    )
    assert any("KEY=VALUE" in item or "MOCK_LLM" in item for item in issues)
    assert any("requires_model=true" in item or "ModelGateway" in item for item in issues)

    fixed = _normalize_acceptance_payload(weak, request=request)
    argv = fixed["cases"][1]["steps"][0]["argv"]
    assert "MOCK_LLM=1" not in argv
    assert fixed["cases"][1]["requires_model"] is True
    assert fixed["cases"][1]["steps"][0]["assertions"][1]["expected"] == "T001"
    draft = AcceptanceDraft.model_validate_json(json.dumps(fixed))
    assert acceptance_case_feasibility_issues(
        draft.cases, fixtures=draft.fixtures, request=request
    ) == []


def test_normalize_sets_requires_model_when_mockable_llm_cli():
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )
    from backend.app.schemas.acceptance_plan import (
        AcceptanceDraft,
        acceptance_case_feasibility_issues,
    )

    payload = {
        "launch": "module",
        "fixtures": [],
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
                "case_id": "draft_reply",
                "title": "Draft reply with mocked Ollama",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["draft", "--ticket", "T001"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "json_exists",
                                "pointer": "/draft_content",
                                "basis": "Draft JSON includes draft_content",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    request = "LLM calls must be mockable for offline pytest; do not require live Ollama."
    fixed = _normalize_acceptance_payload(
        payload,
        request=request,
        criteria=["Draft replies with mockable LLM calls"],
    )
    assert fixed["cases"][1]["requires_model"] is True
    draft = AcceptanceDraft.model_validate_json(json.dumps(fixed))
    issues = acceptance_case_feasibility_issues(
        draft.cases,
        fixtures=draft.fixtures,
        request=request,
        criteria=["Draft replies with mockable LLM calls"],
    )
    assert issues == []


def test_normalize_forces_requires_model_for_kb_qa_load_ask_even_without_mockable_brief():
    """06b9: load/ask need embeddings; do not wait for 'mockable' wording."""
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )
    from backend.app.schemas.acceptance_plan import (
        AcceptanceDraft,
        acceptance_case_feasibility_issues,
    )

    payload = {
        "launch": "script",
        "fixtures": [
            {"path": "sample.txt", "content": "Python was created by Guido van Rossum."}
        ],
        "cases": [
            {
                "case_id": "startup_help",
                "title": "Help",
                "kind": "startup",
                "criterion_indices": [],
                "requires_model": False,
                "steps": [step(["--help"], "usage")],
            },
            {
                "case_id": "load_indexing",
                "title": "Load fixture documents",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["load", "--files", "{fixtures}/sample.txt"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            assertion("stdout_contains", "index_status: success"),
                        ],
                    }
                ],
            },
            {
                "case_id": "ask_refusal",
                "title": "Ask unrelated prints refusal",
                "kind": "behavior",
                "criterion_indices": [2],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["ask", "--question", "What is the capital of France?"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            assertion("stdout_contains", "无法回答"),
                        ],
                    }
                ],
            },
        ],
    }
    request = "Build a local knowledge-base Q&A CLI with load/ask/interactive."
    criteria = [
        "load indexes fixtures and reports success",
        "ask refuses when no relevant context",
    ]
    fixed = _normalize_acceptance_payload(
        payload, request=request, criteria=criteria
    )
    by_id = {c["case_id"]: c for c in fixed["cases"]}
    assert by_id["startup_help"]["requires_model"] is False
    assert by_id["load_indexing"]["requires_model"] is True
    assert by_id["ask_refusal"]["requires_model"] is True
    draft = AcceptanceDraft.model_validate_json(json.dumps(fixed))
    assert (
        acceptance_case_feasibility_issues(
            draft.cases,
            fixtures=draft.fixtures,
            request=request,
            criteria=criteria,
        )
        == []
    )


def test_normalize_appends_scratch_json_readback_step():
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )
    from backend.app.schemas.acceptance_plan import (
        AcceptanceDraft,
        acceptance_case_feasibility_issues,
    )

    payload = {
        "launch": "module",
        "fixtures": [],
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
                "case_id": "triage_output",
                "title": "Triage writes output file",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [
                            "triage",
                            "{fixtures}/tickets.json",
                            "--out",
                            "{scratch}/out.json",
                        ],
                        "assertions": [
                            assertion("exit_code", "0"),
                            assertion("stdout_contains", "done"),
                        ],
                    }
                ],
            },
        ],
    }
    fixed = _normalize_acceptance_payload(payload)
    case = fixed["cases"][1]
    assert len(case["steps"]) == 2
    assert case["steps"][1]["argv"][0] == "python"
    assert "{scratch}/out.json" in case["steps"][1]["argv"][2]
    kinds = [a["kind"] for a in case["steps"][1]["assertions"]]
    assert "json_exists" in kinds
    draft = AcceptanceDraft.model_validate_json(json.dumps(fixed))
    issues = acceptance_case_feasibility_issues(draft.cases, fixtures=draft.fixtures)
    assert not any("writes {scratch}" in item for item in issues)


def test_normalize_drops_json_exists_on_plain_text_python_c_probe():
    """python -c that prints CATEGORY_IS_* must not keep a conflicting json_exists."""
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )
    from backend.app.schemas.acceptance_plan import AcceptanceDraft

    probe = (
        "import json; d=json.load(open('{scratch}/triaged_mod.json')); "
        "print('CATEGORY_IS_OTHER' if d[0]['category']=='other' else 'CATEGORY_IS_REFUND')"
    )
    payload = {
        "launch": "module",
        "fixtures": [],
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
                "case_id": "rules_change",
                "title": "Rules change proves category flip",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["python", "-c", probe],
                        "assertions": [
                            assertion("exit_code", "0"),
                            assertion("stdout_contains", "CATEGORY_IS_OTHER"),
                            {
                                "kind": "json_exists",
                                "pointer": "",
                                "basis": (
                                    "Command must also print the JSON written to "
                                    "{scratch}/triaged_mod.json on stdout "
                                    "[normalized scratch json proof]."
                                ),
                            },
                        ],
                    }
                ],
            },
        ],
    }
    fixed = _normalize_acceptance_payload(payload)
    probe_step = next(
        step
        for step in fixed["cases"][1]["steps"]
        if isinstance(step.get("argv"), list)
        and any("CATEGORY_IS_" in str(item) for item in step["argv"])
    )
    kinds = [a["kind"] for a in probe_step["assertions"]]
    assert kinds == ["exit_code", "stdout_contains"]
    AcceptanceDraft.model_validate_json(json.dumps(fixed))


def test_normalize_expands_sample_fixtures_and_splits_scratch_json():
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )

    tickets = [
        {
            "ticket_id": f"T{i:03d}",
            "subject": "refund",
            "content": "x",
        }
        for i in range(1, 6)
    ]
    payload = {
        "launch": "module",
        "fixtures": [
            {
                "path": "tickets.json",
                "content": json.dumps(tickets, ensure_ascii=False),
            }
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
                "case_id": "cli_draft",
                "title": "Draft writes output file",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": True,
                "steps": [
                    {
                        "argv": [
                            "main.py",
                            "draft",
                            "T001",
                            "--output",
                            "{scratch}/draft.json",
                        ],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "json_exists",
                                "pointer": "/draft_content",
                                "basis": "draft JSON includes draft_content",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    request = "提供 10-20 条真实感示例票据。LLM calls must be mockable."
    fixed = _normalize_acceptance_payload(
        payload,
        request=request,
        criteria=["Draft via mockable LLM"],
    )
    grown = json.loads(fixed["fixtures"][0]["content"])
    assert len(grown) >= 10
    assert grown[0]["ticket_id"] == "T001"
    assert len({row["ticket_id"] for row in grown}) == len(grown)
    draft_case = fixed["cases"][1]
    assert draft_case["steps"][0]["argv"][0] == "draft"
    assert "--mock-llm" not in draft_case["steps"][0]["argv"]
    assert len(draft_case["steps"]) == 2
    assert "json_exists" not in [a["kind"] for a in draft_case["steps"][0]["assertions"]]
    assert draft_case["steps"][1]["argv"][0] == "python"
    assert any(a["kind"] == "json_exists" for a in draft_case["steps"][1]["assertions"])


def test_normalize_strips_mock_llm_flag_when_requires_model_true():
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )

    payload = {
        "launch": "module",
        "fixtures": [],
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
                "case_id": "cli_draft_with_mock",
                "title": "Draft with gateway mock",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": True,
                "steps": [
                    {
                        "argv": ["draft", "T001", "--mock-llm"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "json_exists",
                                "pointer": "/draft_content",
                                "basis": "draft JSON",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    fixed = _normalize_acceptance_payload(
        payload,
        request="LLM calls must be mockable.",
        criteria=["Draft via mockable LLM"],
    )
    assert fixed["cases"][1]["requires_model"] is True
    assert "--mock-llm" not in fixed["cases"][1]["steps"][0]["argv"]


def test_requested_sample_count_accepts_unicode_en_dash():
    from backend.app.schemas.acceptance_plan import _requested_sample_count

    # U+2013 en-dash as seen in real user requirements (10–20).
    assert _requested_sample_count("提供 10–20 条真实感示例票据。") == 10
    assert _requested_sample_count("提供 10–20 条真实风格的示例工单数据") == 10
    assert _requested_sample_count("Provide 10-20 sample tickets.") == 10


def test_normalize_expands_tickets_fixture_for_unicode_range_request():
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )

    payload = {
        "launch": "module",
        "fixtures": [
            {
                "path": "tickets.json",
                "content": json.dumps(
                    [{"ticket_id": "T001", "subject": "a"}] * 5, ensure_ascii=False
                )
                + "\n",
            }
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
                "case_id": "ingest",
                "title": "Ingest",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["ingest", "{fixtures}/tickets.json"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            assertion("stdout_contains", "10"),
                        ],
                    }
                ],
            },
        ],
    }
    fixed = _normalize_acceptance_payload(
        payload,
        request="提供 10–20 条真实感示例票据。",
        criteria=["Ingest samples"],
    )
    grown = json.loads(fixed["fixtures"][0]["content"])
    assert len(grown) >= 10


def test_normalize_rewrites_inplace_config_mutation_to_scratch():
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )
    from backend.app.schemas.acceptance_plan import (
        AcceptanceDraft,
        acceptance_case_feasibility_issues,
        rewrite_python_c_inplace_config_mutation,
    )

    probe = (
        "import yaml, subprocess, json, shutil; "
        "shutil.copy('config/rules.yaml', '{scratch}/rules_bak.yaml'); "
        "r=yaml.safe_load(open('config/rules.yaml')); "
        "r['categories']['refund']['keywords']=['NONEXISTENT_KEYWORD_123']; "
        "yaml.dump(r, open('config/rules.yaml', 'w')); "
        "subprocess.run(['python', 'main.py', 'triage', '--input', "
        "'{fixtures}/tickets.json', '--output', '{scratch}/triaged_mod.json'], check=True); "
        "d=json.load(open('{scratch}/triaged_mod.json')); "
        "shutil.copy('{scratch}/rules_bak.yaml', 'config/rules.yaml'); "
        "print('CATEGORY_IS_OTHER' if d[0]['category']=='other' else 'CATEGORY_IS_REFUND')"
    )
    rewritten = rewrite_python_c_inplace_config_mutation(["python", "-c", probe])
    assert rewritten is not None
    body = rewritten[2]
    assert "open('config/rules.yaml', 'w')" not in body
    assert "{scratch}/mutated_rules.yaml" in body
    assert "'--config', '{scratch}/mutated_rules.yaml'" in body
    assert "shutil.copy('{scratch}/rules_bak.yaml', 'config/rules.yaml')" not in body

    payload = {
        "launch": "module",
        "fixtures": [],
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
                "case_id": "rules_change",
                "title": "Rules change via scratch config",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["python", "-c", probe],
                        "assertions": [
                            assertion("exit_code", "0"),
                            assertion("stdout_contains", "CATEGORY_IS_OTHER"),
                        ],
                    }
                ],
            },
        ],
    }
    fixed = _normalize_acceptance_payload(payload)
    probe_argv = next(
        step["argv"]
        for step in fixed["cases"][1]["steps"]
        if isinstance(step.get("argv"), list)
        and len(step["argv"]) >= 3
        and str(step["argv"][1]) == "-c"
        and "CATEGORY_IS_" in str(step["argv"][2])
    )
    body = probe_argv[2]
    assert "open('config/rules.yaml', 'w')" not in body
    assert "{scratch}/mutated_rules.yaml" in body
    draft = AcceptanceDraft.model_validate_json(json.dumps(fixed))
    issues = acceptance_case_feasibility_issues(draft.cases, fixtures=draft.fixtures)
    assert not any("writes project config" in item for item in issues)


def test_not_contains_truncation_rewrites_from_basis_evidence():
    from backend.app.schemas.acceptance_plan import (
        AcceptanceDraft,
        acceptance_case_feasibility_issues,
        suggest_contains_expected,
    )

    assert (
        suggest_contains_expected(
            case_id="cli_draft_command",
            case_kind="behavior",
            assertion_kind="stdout_not_contains",
            title="Draft command succeeds without error output",
            basis="CLI draft should exit cleanly and stdout must not contain error text",
            expected="e",
        )
        == "error"
    )
    assert (
        suggest_contains_expected(
            case_id="application_functionality",
            case_kind="behavior",
            assertion_kind="stdout_not_contains",
            title="Application runs without traceback",
            basis="Functional run must not print traceback on success",
            expected="e",
        )
        == "traceback"
    )

    draft = {
        "launch": "module",
        "fixtures": [],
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
                "case_id": "cli_draft_command",
                "title": "Draft command succeeds without error output",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["draft", "--ticket", "T001"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "stdout_not_contains",
                                "expected": "e",
                                "basis": "stdout must not contain error text",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    batch = AcceptanceDraft.model_validate_json(json.dumps(draft))
    issues = acceptance_case_feasibility_issues(batch.cases, fixtures=batch.fixtures)
    assert any("stdout_not_contains" in item and "error" in item for item in issues)


def test_readme_weak_oracle_not_rewritten_to_ticket_id():
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )
    from backend.app.schemas.acceptance_plan import suggest_contains_expected

    fixtures = [
        {
            "path": "sample.json",
            "content": '[{"ticket_id": "T001", "subject": "退款"}]',
        }
    ]
    assert (
        suggest_contains_expected(
            case_id="readme_documentation",
            case_kind="behavior",
            assertion_kind="stdout_contains",
            title="README provides required documentation sections",
            basis="README should contain installation instructions",
            fixtures=fixtures,
        )
        == "install"
    )
    assert (
        suggest_contains_expected(
            case_id="readme_documentation",
            case_kind="behavior",
            assertion_kind="stdout_contains",
            title="README provides required documentation sections",
            basis="README should mention Ollama setup",
            fixtures=fixtures,
        )
        == "ollama"
    )
    # Truncated / digit placeholders for docs+config criteria must rewrite from
    # evidenced text (YAML/configuration), never fail closed with no suggestion
    # and never fall back to fixture ticket IDs.
    assert (
        suggest_contains_expected(
            case_id="readme_rule_configuration",
            case_kind="behavior",
            assertion_kind="stdout_contains",
            title="README documents editable YAML rule configuration",
            basis="README should explain YAML rule configuration for business users",
            fixtures=fixtures,
            expected="Y",
        )
        == "yaml"
    )
    assert (
        suggest_contains_expected(
            case_id="readme_rule_configuration",
            case_kind="behavior",
            assertion_kind="stdout_contains",
            title="README documents editable YAML rule configuration",
            basis="README should explain YAML rule configuration for business users",
            fixtures=fixtures,
            expected="1",
        )
        == "yaml"
    )

    payload = {
        "launch": "module",
        "fixtures": fixtures,
        "cases": [
            {
                "case_id": "readme_documentation",
                "title": "README provides required documentation sections",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["python", "-c", "print(open('README.md',encoding='utf-8').read())"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "stdout_contains",
                                "expected": "x",
                                "basis": "README should contain installation instructions",
                            },
                            {
                                "kind": "stdout_contains",
                                "expected": "T001",
                                "basis": "README should mention Ollama setup",
                            },
                        ],
                    }
                ],
            }
        ],
    }
    fixed = _normalize_acceptance_payload(payload)
    expected_install = fixed["cases"][0]["steps"][0]["assertions"][1]["expected"]
    expected_ollama = fixed["cases"][0]["steps"][0]["assertions"][2]["expected"]
    assert expected_install == "install"
    assert expected_ollama == "ollama"
    assert expected_install != "T001"
    assert expected_ollama != "T001"


def test_help_weak_oracle_prefers_subcommand_not_ticket_id():
    from backend.app.schemas.acceptance_plan import suggest_contains_expected

    fixtures = [
        {
            "path": "data/sample_tickets.json",
            "content": '[{"ticket_id": "T001", "subject": "退款"}]',
        }
    ]
    assert (
        suggest_contains_expected(
            case_id="startup_help",
            case_kind="startup",
            assertion_kind="stdout_contains",
            argv=["main.py", "--help"],
            title="CLI help displays available commands",
            basis="Help output should list the ingest command",
            fixtures=fixtures,
            expected="t",
        )
        == "ingest"
    )


def test_python_c_object_json_equals_rewrites_to_category_priority_object():
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )
    from backend.app.schemas.acceptance_plan import (
        AcceptanceDraft,
        acceptance_case_feasibility_issues,
        suggest_json_equals_expected,
    )

    argv = [
        "python",
        "-c",
        (
            "import json; data=json.load(open('out.json')); "
            "print(json.dumps({'category': data[0]['category'], "
            "'priority': data[0]['priority']}))"
        ),
    ]
    basis = (
        "T001 has content containing '退款', so category=refund and priority should be P0"
    )
    assert (
        suggest_json_equals_expected(
            case_id="high_amount_refund_p0",
            argv=argv,
            basis=basis,
            pointer="",
            expected="0",
        )
        == '{"category": "refund", "priority": "P0"}'
    )

    payload = {
        "launch": "module",
        "fixtures": [],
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
                "case_id": "high_amount_refund_p0",
                "title": "High amount refund is P0",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": argv,
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "json_equals",
                                "pointer": "",
                                "expected": '"退款"',
                                "basis": basis,
                            },
                        ],
                    }
                ],
            },
        ],
    }
    fixed = _normalize_acceptance_payload(payload)
    expected = fixed["cases"][1]["steps"][0]["assertions"][1]["expected"]
    assert json.loads(expected) == {"category": "refund", "priority": "P0"}
    batch = AcceptanceDraft.model_validate_json(json.dumps(fixed))
    issues = acceptance_case_feasibility_issues(batch.cases, fixtures=batch.fixtures)
    assert not any("json.dumps object" in item for item in issues)


def test_python_c_len_and_bool_json_equals_alignment():
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )

    payload = {
        "launch": "module",
        "fixtures": [],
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
                "title": "Ingest 15 tickets",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [
                            "python",
                            "-c",
                            "import json; data=json.load(open('t.json')); print(len(data))",
                        ],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "json_equals",
                                "pointer": "",
                                "expected": "1",
                                "basis": "tickets.json should contain exactly 15 tickets",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "triage_valid",
                "title": "All triage rows valid",
                "kind": "behavior",
                "criterion_indices": [2],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [
                            "python",
                            "-c",
                            "print('true' if ok else 'false')",
                        ],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "json_equals",
                                "pointer": "",
                                "expected": '"tickets"',
                                "basis": "All tickets should have valid category and priority",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "batch_keys",
                "title": "Batch report has keys",
                "kind": "behavior",
                "criterion_indices": [3],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [
                            "python",
                            "-c",
                            (
                                "import json; data=json.load(open('batch.json')); "
                                "print('category_counts' in data and 'p0_tickets' in data)"
                            ),
                        ],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "json_equals",
                                "pointer": "",
                                "expected": '"ticket"',
                                "basis": "batch_report.json should contain category_counts and p0_tickets keys",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "no_email_im_code",
                "title": "No email or IM auto send",
                "kind": "behavior",
                "criterion_indices": [4],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["python", "-c", "print(open('README.md').read())"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "stdout_contains",
                                "expected": "rejected",
                                "basis": (
                                    "README should state that the system does not connect "
                                    "to real email or IM services"
                                ),
                            },
                        ],
                    }
                ],
            },
        ],
    }
    fixed = _normalize_acceptance_payload(payload)
    assert fixed["cases"][1]["steps"][0]["assertions"][1]["expected"] == "15"
    assert fixed["cases"][2]["steps"][0]["assertions"][1]["expected"] == "true"
    batch_step = fixed["cases"][3]["steps"][0]
    assert batch_step["assertions"][1]["expected"] == "true"
    assert "json.dumps(bool(" in batch_step["argv"][2]
    assert fixed["cases"][4]["steps"][0]["assertions"][1]["expected"] == "email"


def test_suggest_count_basis_prefers_count_over_ticket_id():
    from backend.app.schemas.acceptance_plan import suggest_contains_expected

    assert (
        suggest_contains_expected(
            case_id="ingest_sample_tickets",
            case_kind="behavior",
            assertion_kind="stdout_contains",
            argv=["main.py", "ingest", "{fixtures}/data/sample_tickets.json"],
            title="Ingest sample tickets",
            basis="Output should indicate 15 tickets were parsed",
            fixtures=[
                {
                    "path": "data/sample_tickets.json",
                    "content": '[{"ticket_id":"T001"}]',
                }
            ],
            expected="T001",
        )
        == "15"
    )


def test_suggest_p0_ticket_is_not_count_zero():
    """Regression: build 5158a53c — 'P0 ticket' must not become stdout_contains '0'."""
    from backend.app.schemas.acceptance_plan import (
        _count_from_basis,
        suggest_contains_expected,
    )

    basis = (
        "T001 is a P0 ticket (order_amount=800 >= high_amount=500, category=refund) "
        "and should appear in p0_tickets list"
    )
    assert _count_from_basis(basis) is None
    assert (
        suggest_contains_expected(
            case_id="batch_summary_structure",
            case_kind="behavior",
            assertion_kind="stdout_contains",
            argv=["batch", "{fixtures}/data/sample_tickets.json"],
            title="Run batch and verify summary structure",
            basis=basis,
            expected="0",
        )
        == "T001"
    )


def test_suggest_manual_review_does_not_rewrite_ingest_step_from_case_title():
    from backend.app.schemas.acceptance_plan import suggest_contains_expected

    # Case title mentions review, but this step is ingest — keep count/ticket evidence.
    assert (
        suggest_contains_expected(
            case_id="draft_with_review_prompt",
            case_kind="behavior",
            assertion_kind="stdout_contains",
            argv=["main.py", "ingest", "{fixtures}/data/sample_tickets.json"],
            title="Draft with manual review prompt",
            basis="ingest should parse 15 tickets",
            fixtures=[
                {
                    "path": "data/sample_tickets.json",
                    "content": '[{"ticket_id":"T001"}]',
                }
            ],
            expected="T001",
        )
        == "15"
    )
    assert (
        suggest_contains_expected(
            case_id="draft_with_review_prompt",
            case_kind="behavior",
            assertion_kind="stdout_contains",
            argv=["main.py", "draft", "T001"],
            title="Draft with manual review prompt",
            basis="draft command should output manual review prompt",
            expected="T001",
        )
        == "review"
    )


def test_normalize_7cce_style_plan_clears_feasibility():
    """Regression: build 7cce29fe-style weak/truncated oracles must normalize cleanly."""
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )
    from backend.app.schemas.acceptance_plan import (
        AcceptanceDraft,
        acceptance_case_feasibility_issues,
    )

    payload = {
        "launch": "script",
        "fixtures": [
            {
                "path": "data/sample_tickets.json",
                "content": '[{"ticket_id":"T001","content":"退款","order_amount":1000}]',
            }
        ],
        "cases": [
            {
                "case_id": "startup_help",
                "title": "Help lists commands",
                "kind": "startup",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["main.py", "--help"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "stdout_contains",
                                "expected": "ticket_id",
                                "basis": "Help output should list the ingest command",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "ingest_sample_tickets",
                "title": "Ingest sample tickets",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["main.py", "ingest", "{fixtures}/data/sample_tickets.json"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "stdout_contains",
                                "expected": "T001",
                                "basis": "Output should indicate 15 tickets were parsed",
                            },
                        ],
                    },
                    {
                        "argv": [
                            "python",
                            "-c",
                            "import json; data=json.load(open('tickets.json')); print(len(data))",
                        ],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "json_equals",
                                "expected": "1",
                                "pointer": "",
                                "basis": "tickets.json should contain exactly 15 tickets",
                            },
                        ],
                    },
                ],
            },
            {
                "case_id": "high_amount_refund_p0",
                "title": "High amount refund is P0",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [
                            "python",
                            "-c",
                            (
                                "import json; t={'category':'refund','priority':'P0'}; "
                                "print(json.dumps({'category': t['category'], "
                                "'priority': t['priority']}))"
                            ),
                        ],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "json_equals",
                                "expected": '"退款"',
                                "pointer": "",
                                "basis": (
                                    "T001 has order_amount=1000 and content contains '退款', "
                                    "so category=refund and priority should be P0"
                                ),
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "draft_with_review_prompt",
                "title": "Draft with manual review prompt",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["main.py", "ingest", "{fixtures}/data/sample_tickets.json"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "stdout_contains",
                                "expected": "T001",
                                "basis": "ingest should parse 15 tickets",
                            },
                        ],
                    },
                    {
                        "argv": ["main.py", "draft", "T001"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "stdout_contains",
                                "expected": "T001",
                                "basis": "draft command should output manual review prompt",
                            },
                        ],
                    },
                ],
            },
        ],
    }
    fixed = _normalize_acceptance_payload(payload)
    assert fixed["cases"][0]["steps"][0]["assertions"][1]["expected"] == "ingest"
    assert fixed["cases"][1]["steps"][0]["assertions"][1]["expected"] == "15"
    assert fixed["cases"][1]["steps"][1]["assertions"][1]["expected"] == "15"
    assert json.loads(fixed["cases"][2]["steps"][0]["assertions"][1]["expected"]) == {
        "category": "refund",
        "priority": "P0",
    }
    assert fixed["cases"][3]["steps"][0]["assertions"][1]["expected"] == "15"
    assert fixed["cases"][3]["steps"][1]["assertions"][1]["expected"] == "review"
    draft = AcceptanceDraft.model_validate_json(json.dumps(fixed))
    assert acceptance_case_feasibility_issues(draft.cases, fixtures=draft.fixtures) == []


def test_config_change_requires_post_change_result_proof():
    from backend.app.schemas.acceptance_plan import (
        AcceptanceDraft,
        acceptance_case_feasibility_issues,
    )

    help_case = {
        "case_id": "startup_help",
        "title": "Help",
        "kind": "startup",
        "criterion_indices": [],
        "requires_model": False,
        "steps": [step(["--help"], "usage")],
    }
    weak = {
        "launch": "module",
        "fixtures": [
            {"path": "config/rules.yaml", "content": "rules: []\n"},
            {"path": "config/modified_rules.yaml", "content": "rules: []\n"},
        ],
        "cases": [
            help_case,
            {
                "case_id": "config_change_triage",
                "title": "Modified config changes classification",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [
                            "main.py",
                            "triage",
                            "--config",
                            "{fixtures}/config/rules.yaml",
                        ],
                        "assertions": [
                            assertion("exit_code", "0"),
                            assertion("stdout_contains", "triage"),
                        ],
                    },
                    {
                        "argv": [
                            "main.py",
                            "triage",
                            "--config",
                            "{fixtures}/config/modified_rules.yaml",
                        ],
                        "assertions": [
                            assertion("exit_code", "0"),
                            assertion("stdout_contains", "triage"),
                        ],
                    },
                ],
            },
        ],
    }
    draft = AcceptanceDraft.model_validate_json(json.dumps(weak))
    issues = acceptance_case_feasibility_issues(draft.cases, fixtures=draft.fixtures)
    assert any("multiple config files" in item for item in issues)

    strong = {
        "launch": "module",
        "fixtures": weak["fixtures"],
        "cases": [
            help_case,
            {
                **weak["cases"][1],
                "steps": weak["cases"][1]["steps"]
                + [
                    {
                        "argv": [
                            "python",
                            "-c",
                            "import json; print(json.load(open('triage_results.json'))[0]['category'])",
                        ],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "json_equals",
                                "expected": '"other"',
                                "pointer": "",
                                "basis": "After modified config, category becomes other",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    ok = AcceptanceDraft.model_validate_json(json.dumps(strong))
    ok_issues = acceptance_case_feasibility_issues(ok.cases, fixtures=ok.fixtures)
    assert not any("multiple config files" in item for item in ok_issues)


def test_normalize_rewrites_fixture_paths_empty_argv_summary_pointers_and_meta_contains():
    """Regression for build 55dfab95: fixture paths, empty argv, /summary/*, meta contains."""
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )
    from backend.app.schemas.acceptance_plan import (
        AcceptanceDraft,
        acceptance_case_feasibility_issues,
    )

    payload = {
        "launch": "script",
        "fixtures": [
            {
                "path": "data/sample_tickets.json",
                "content": '[{"ticket_id":"T001"},{"ticket_id":"T015"}]',
            },
            {
                "path": "data/boundary_tickets.json",
                "content": (
                    '[{"ticket_id":"B1","order_amount":600},'
                    '{"ticket_id":"B2","order_amount":10}]'
                ),
            },
            {"path": "config/rules.yaml", "content": "rules: []\n"},
            {
                "path": "scripts/verify_readme.py",
                "content": "print('All README checks passed')\n",
            },
        ],
        "cases": [
            {
                "case_id": "startup_help",
                "title": "Help",
                "kind": "startup",
                "criterion_indices": [],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["--help"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            assertion("stdout_contains", "usage"),
                        ],
                    }
                ],
            },
            {
                "case_id": "priority_boundary_and_determinism",
                "title": "Priority boundary rules",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [
                            "triage",
                            "data/boundary_tickets.json",
                            "--rules",
                            "config/rules.yaml",
                        ],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "json_equals",
                                "expected": '"P0"',
                                "pointer": "/0/priority",
                                "basis": "order_amount >= 500 yields P0",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "batch_summary_structure",
                "title": "Run batch and verify summary structure",
                "kind": "behavior",
                "criterion_indices": [2],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["batch", "{fixtures}/data/sample_tickets.json"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "json_exists",
                                "expected": None,
                                "pointer": "/summary/total",
                                "basis": "batch output must include summary.total field",
                            },
                            {
                                "kind": "json_exists",
                                "expected": None,
                                "pointer": "/summary/by_category",
                                "basis": (
                                    "batch output must include summary.by_category field"
                                ),
                            },
                            {
                                "kind": "json_exists",
                                "expected": None,
                                "pointer": "/summary/p0_tickets",
                                "basis": (
                                    "batch output must include summary.p0_tickets field"
                                ),
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "missing_fields_handling",
                "title": "Missing optional fields",
                "kind": "behavior",
                "criterion_indices": [3],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["ingest", "data/sample_tickets.json"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "stdout_contains",
                                "expected": "tickets",
                                "basis": (
                                    "T015 missing fields should still appear "
                                    "in tickets output"
                                ),
                            },
                        ],
                    },
                    {
                        "argv": ["triage", "data/sample_tickets.json"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "stdout_contains",
                                "expected": "triaged",
                                "basis": "T015 should be triaged successfully",
                            },
                        ],
                    },
                ],
            },
            {
                "case_id": "readme_content_verification",
                "title": "Verify README.md contains installation steps",
                "kind": "behavior",
                "criterion_indices": [4],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [],
                        "assertions": [
                            assertion("exit_code", "0"),
                            assertion(
                                "stdout_contains", "All README checks passed"
                            ),
                        ],
                    }
                ],
            },
        ],
    }

    fixed = _normalize_acceptance_payload(payload)
    boundary = fixed["cases"][1]["steps"][0]["argv"]
    assert boundary[1] == "{fixtures}/data/boundary_tickets.json"
    assert boundary[3] == "{fixtures}/config/rules.yaml"

    batch_asserts = fixed["cases"][2]["steps"][0]["assertions"]
    assert batch_asserts[1]["pointer"] == "/total"
    assert batch_asserts[2]["pointer"] == "/by_category"
    assert batch_asserts[3]["pointer"] == "/p0_tickets"
    assert "document wrapper" in (batch_asserts[1].get("basis") or "")

    miss0 = fixed["cases"][3]["steps"][0]["assertions"][1]
    miss1 = fixed["cases"][3]["steps"][1]["assertions"][1]
    assert miss0["expected"] == "T015" or (
        miss0["kind"] == "json_exists" and miss0.get("pointer") == "/0"
    )
    assert miss1["expected"] == "T015" or (
        miss1["kind"] == "json_exists" and miss1.get("pointer") == "/0"
    )
    assert "json-cli meta" in (miss0.get("basis") or "")
    assert "json-cli meta" in (miss1.get("basis") or "")

    readme_argv = fixed["cases"][4]["steps"][0]["argv"]
    assert readme_argv, "empty argv must be healed"
    assert any("verify_readme" in str(item) for item in readme_argv)

    draft = AcceptanceDraft.model_validate_json(json.dumps(fixed))
    issues = acceptance_case_feasibility_issues(
        draft.cases, fixtures=draft.fixtures
    )
    assert not any("argv is empty" in item for item in issues)
    assert not any("without {fixtures}/ prefix" in item for item in issues)


def test_normalize_rewrites_exit_code_residue_contains_to_ticket_id():
    """Regression: batch stdout_contains expected='0' with T001 basis must become T001."""
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )
    from backend.app.schemas.acceptance_plan import (
        AcceptanceDraft,
        acceptance_case_feasibility_issues,
    )

    payload = {
        "launch": "script",
        "fixtures": [
            {
                "path": "data/sample_tickets.json",
                "content": '[{"ticket_id":"T001","order_amount":800}]',
            }
        ],
        "cases": [
            {
                "case_id": "startup_help",
                "title": "Help",
                "kind": "startup",
                "criterion_indices": [],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["--help"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            assertion("stdout_contains", "usage"),
                        ],
                    }
                ],
            },
            {
                "case_id": "batch_summary_structure",
                "title": "Run batch and verify summary",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["batch", "{fixtures}/data/sample_tickets.json"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "json_exists",
                                "expected": None,
                                "pointer": "/p0_tickets",
                                "basis": "summary includes p0_tickets",
                            },
                            {
                                "kind": "stdout_contains",
                                "expected": "0",
                                "basis": (
                                    "T001 is a P0 ticket and should appear "
                                    "in p0_tickets list"
                                ),
                            },
                        ],
                    }
                ],
            },
        ],
    }
    fixed = _normalize_acceptance_payload(payload)
    contains = fixed["cases"][1]["steps"][0]["assertions"][2]
    assert contains["kind"] == "stdout_contains"
    assert contains["expected"] == "T001"
    draft = AcceptanceDraft.model_validate_json(json.dumps(fixed))
    issues = acceptance_case_feasibility_issues(
        draft.cases, fixtures=draft.fixtures
    )
    assert not any("expected='0'" in item or 'expected="0"' in item for item in issues)


def test_feasibility_flags_empty_argv_and_bare_fixture_paths():
    from backend.app.schemas.acceptance_plan import (
        AcceptanceDraft,
        acceptance_case_feasibility_issues,
    )

    draft = AcceptanceDraft.model_validate_json(
        json.dumps(
            {
                "launch": "script",
                "fixtures": [
                    {"path": "data/boundary_tickets.json", "content": "[]"},
                ],
                "cases": [
                    {
                        "case_id": "startup_help",
                        "title": "Help",
                        "kind": "startup",
                        "criterion_indices": [],
                        "requires_model": False,
                        "steps": [
                            {
                                "argv": ["--help"],
                                "assertions": [
                                    assertion("exit_code", "0"),
                                    assertion("stdout_contains", "usage"),
                                ],
                            }
                        ],
                    },
                    {
                        "case_id": "bare_fixture",
                        "title": "Uses bare fixture path",
                        "kind": "behavior",
                        "criterion_indices": [1],
                        "requires_model": False,
                        "steps": [
                            {
                                "argv": ["triage", "data/boundary_tickets.json"],
                                "assertions": [
                                    assertion("exit_code", "0"),
                                    assertion("stdout_contains", "P0"),
                                ],
                            },
                            {
                                "argv": [],
                                "assertions": [
                                    assertion("exit_code", "0"),
                                    assertion("stdout_contains", "ok"),
                                ],
                            },
                        ],
                    },
                ],
            }
        )
    )
    issues = acceptance_case_feasibility_issues(
        draft.cases, fixtures=draft.fixtures
    )
    assert any("without {fixtures}/ prefix" in item for item in issues)
    assert any("argv is empty" in item for item in issues)


def test_normalize_drops_unittest_discover_and_rewrites_tip_word():
    """Regression: brittle 错误 tip + unittest discover must not reach acceptance."""
    from backend.app.agents.generator.acceptance_planning_prompt import AcceptanceBatch
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )
    from backend.app.schemas.acceptance_plan import acceptance_case_feasibility_issues

    basis = "准则要求输出清楚的中文提示，如包含'错误'或'失败'或'无法连接'"
    raw = {
        "launch": "script",
        "fixtures": [{"path": "sample.txt", "content": "会议编号：MTG-2024-001\n"}],
        "cases": [
            {
                "case_id": "startup_help",
                "title": "help",
                "kind": "startup",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["--help"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            assertion("stdout_contains", "usage"),
                        ],
                    }
                ],
            },
            {
                "case_id": "remind_without_model",
                "title": "remind 子命令在无本地模型时输出中文错误提示",
                "kind": "negative",
                "criterion_indices": [5],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["remind", "{fixtures}/sample.txt", "--owner", "张三"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            {
                                "kind": "stdout_contains",
                                "expected": "错误",
                                "basis": basis,
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "unittest_discover",
                "title": "all unit tests pass",
                "kind": "behavior",
                "criterion_indices": [8],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["-m", "unittest", "discover", "tests"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            assertion("stdout_contains", "OK"),
                        ],
                    }
                ],
            },
        ],
    }
    fixed = _normalize_acceptance_payload(raw)
    case_ids = {case["case_id"] for case in fixed["cases"]}
    assert "unittest_discover" not in case_ids
    assert "remind_without_model" in case_ids
    remind = next(case for case in fixed["cases"] if case["case_id"] == "remind_without_model")
    contains = [
        item
        for item in remind["steps"][0]["assertions"]
        if item["kind"] == "stdout_contains"
    ][0]
    assert contains["expected"] == "无法连接"
    batch = AcceptanceBatch.model_validate_json(json.dumps(fixed))
    assert acceptance_case_feasibility_issues(batch.cases) == []


def test_normalize_drops_engineering_suite_case_by_identity():
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )

    raw = {
        "launch": "script",
        "fixtures": [],
        "cases": [
            {
                "case_id": "startup_help",
                "title": "help",
                "kind": "startup",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["--help"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            assertion("stdout_contains", "usage"),
                        ],
                    }
                ],
            },
            {
                "case_id": "pytest_all_pass",
                "title": "All pytest tests pass",
                "kind": "behavior",
                "criterion_indices": [2],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["status"],
                        "assertions": [
                            assertion("exit_code", "0"),
                            assertion("stdout_contains", "ok"),
                        ],
                    }
                ],
            },
        ],
    }
    fixed = _normalize_acceptance_payload(raw)
    assert "pytest_all_pass" not in {case["case_id"] for case in fixed["cases"]}
