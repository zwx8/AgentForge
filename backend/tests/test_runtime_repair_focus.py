"""Unit tests for pytest failure focus extraction used by runtime repair."""

from backend.app.agents.generator.runtime_repair_focus import (
    apply_unique_edit,
    collect_failure_snippets,
    extract_pytest_failure_focus,
)


SAMPLE_STDOUT = """
Looking in links: /wheelhouse
Successfully installed pytest-9.2.0 pyyaml-6.0.4
........................................................................ [ 38%]
.................................F..........                             [100%]
=================================== FAILURES ===================================
____________________ test_overdue_keywords_are_configurable ____________________
tests/test_triage_engine.py:411: in test_overdue_keywords_are_configurable
    assert score_priority(ticket, priority_rules, "logistics") == "P2"
E   AssertionError: assert 'P1' == 'P2'
E     
E     - P2
E     + P1
=========================== short test summary info ============================
FAILED tests/test_triage_engine.py::test_overdue_keywords_are_configurable - ...
1 failed, 187 passed in 1.03s
"""


def test_extract_pytest_failure_focus_reads_node_and_assertion():
    focus = extract_pytest_failure_focus(SAMPLE_STDOUT)
    assert focus["failed_node_ids"] == [
        "tests/test_triage_engine.py::test_overdue_keywords_are_configurable"
    ]
    assert focus["traceback_frames"][0]["path"] == "tests/test_triage_engine.py"
    assert focus["traceback_frames"][0]["function"] == (
        "test_overdue_keywords_are_configurable"
    )
    assert any("P1" in msg and "P2" in msg for msg in focus["assertion_messages"])
    assert "FAILURES" in focus["failures_excerpt"]


def test_collect_failure_snippets_pulls_test_fixture_and_constant():
    files = {
        "tests/test_triage_engine.py": '''
import pytest

@pytest.fixture
def priority_rules(sample_priority_rules):
    return sample_priority_rules

def test_overdue_keywords_are_configurable(priority_rules):
    ticket = {"content": "还没发货"}
    assert score_priority(ticket, priority_rules, "logistics") == "P2"
    rules = dict(priority_rules)
    rules["overdue_keywords"] = list(rules["overdue_keywords"]) + ["还没发货"]
    assert score_priority(ticket, rules, "logistics") == "P1"
''',
        "tests/conftest.py": '''
PRIORITY_RULES = {
    "overdue_keywords": ["超时", "未发货", "还没发货"],
}

@pytest.fixture
def sample_priority_rules():
    return dict(PRIORITY_RULES)
''',
        "triage_engine.py": "def score_priority(ticket, rules, category):\n    return 'P1'\n",
    }
    focus = extract_pytest_failure_focus(SAMPLE_STDOUT)
    snippets = collect_failure_snippets(files, focus)
    labels = {(item["path"], item["label"]) for item in snippets}
    assert (
        "tests/test_triage_engine.py",
        "test_overdue_keywords_are_configurable",
    ) in labels
    assert ("tests/conftest.py", "PRIORITY_RULES") in labels or (
        "tests/conftest.py",
        "sample_priority_rules",
    ) in labels
    joined = "\n".join(item["content"] for item in snippets)
    assert "还没发货" in joined


def test_apply_unique_edit_tolerates_crlf():
    content = "alpha\r\nbeta\r\ngamma\r\n"
    updated = apply_unique_edit(content, "beta\n", "BETA\n")
    assert "BETA" in updated
    assert updated.count("BETA") == 1


def test_apply_unique_edit_rejects_ambiguous_anchor():
    try:
        apply_unique_edit("x = 1\nx = 1\n", "x = 1\n", "x = 2\n")
    except ValueError as exc:
        assert "exactly once" in str(exc)
    else:
        raise AssertionError("expected ValueError")
