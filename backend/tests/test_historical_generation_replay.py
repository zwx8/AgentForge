from __future__ import annotations

import pytest

from build_outputs.verify_historical_generation_replay import (
    HISTORY_PATH,
    PLANNING,
    read_json,
    replay,
    verify,
)


@pytest.fixture(scope="module")
def historical_report():
    paths = (
        HISTORY_PATH,
        PLANNING / "project_plan.json",
        HISTORY_PATH.parent / "repaired_plans" / "repair_01.json",
        PLANNING / "input_context.json",
    )
    if not all(path.is_file() for path in paths):
        pytest.skip("Historical replay artifacts are not available.")
    return replay(*(read_json(path) for path in paths))


@pytest.mark.parametrize(
    "check",
    [
        "six_candidates_rejected",
        "missing_interfaces",
        "undeclared_dependencies",
        "undefined_candidate_name",
        "historical_syntax_errors",
        "accepted_test_undefined_name",
        "historical_policy_actions",
        "both_plans_checked",
    ],
)
def test_historical_replay(historical_report, check):
    assert verify(historical_report)["checks"][check]


def test_replay_does_not_claim_semantic_or_runtime_success(historical_report):
    assert historical_report["semantic_review"] == "not_performed"
    assert historical_report["generated_code_execution"] is False
    assert all(
        row.get("semantic_review_performed") is not True for row in historical_report["plans"]
    )
