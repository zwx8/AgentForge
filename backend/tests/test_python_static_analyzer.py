from dataclasses import FrozenInstanceError

import pytest

from backend.app.agents.generator.python_static_analyzer import (
    MAX_DIAGNOSTICS,
    MAX_SOURCE_BYTES,
    PythonStaticAnalyzer,
    PythonStaticIssue,
)


@pytest.fixture
def analyzer():
    return PythonStaticAnalyzer()


def issue_codes(result):
    return {issue.code for issue in result.issues}


def test_valid_python(analyzer):
    result = analyzer.analyze(
        "main.py",
        "def run(value):\n    return value * 2\n",
    )

    assert result.passed
    assert result.issue_count == 0
    assert result.issues == ()


def test_undefined_name(analyzer):
    result = analyzer.analyze(
        "main.py",
        "def run():\n    return missing_value\n",
    )

    assert not result.passed
    assert "UNDEFINED_NAME" in issue_codes(result)
    assert "missing_value" in result.to_feedback()


def test_removed_import_regression(analyzer):
    source = (
        "def test_example():\n"
        "    with pytest.raises(ValueError):\n"
        "        raise ValueError('example')\n"
    )

    result = analyzer.analyze("test_example.py", source)

    assert not result.passed
    assert "UNDEFINED_NAME" in issue_codes(result)
    assert "pytest" in result.to_feedback()


def test_removed_numpy_import_regression(analyzer):
    source = "def convert(values):\n    return np.array(values)\n"

    result = analyzer.analyze("custom_logic.py", source)

    assert not result.passed
    assert "UNDEFINED_NAME" in issue_codes(result)
    assert "'np'" in result.to_feedback()


def test_valid_import_alias(analyzer):
    result = analyzer.analyze(
        "main.py",
        "import math as m\ndef run(value):\n    return m.sqrt(value)\n",
    )

    assert result.passed


def test_valid_external_import_not_executed(analyzer):
    result = analyzer.analyze(
        "main.py",
        "import imaginary_external_package\n"
        "def run():\n"
        "    return imaginary_external_package.run()\n",
    )

    assert result.passed


def test_builtin_names(analyzer):
    result = analyzer.analyze(
        "main.py",
        "def run(values):\n    return len(list(values))\n",
    )

    assert result.passed


def test_function_parameters(analyzer):
    result = analyzer.analyze(
        "main.py",
        "def run(a, b=1, *args, **kwargs):\n    return a, b, args, kwargs\n",
    )

    assert result.passed


def test_nested_scope(analyzer):
    result = analyzer.analyze(
        "main.py",
        "def outer(value):\n    def inner():\n        return value\n    return inner()\n",
    )

    assert result.passed


def test_global_scope(analyzer):
    result = analyzer.analyze(
        "main.py",
        "VALUE = 10\ndef run():\n    return VALUE\n",
    )

    assert result.passed


def test_nonlocal_scope(analyzer):
    result = analyzer.analyze(
        "main.py",
        "def outer():\n"
        "    value = 0\n"
        "    def inner():\n"
        "        nonlocal value\n"
        "        value += 1\n"
        "        return value\n"
        "    return inner()\n",
    )

    assert result.passed


def test_comprehension_scope(analyzer):
    result = analyzer.analyze(
        "main.py",
        "def run(values):\n    return [value * 2 for value in values]\n",
    )

    assert result.passed


def test_class_scope(analyzer):
    result = analyzer.analyze(
        "main.py",
        "class Example:\n"
        "    def __init__(self, value):\n"
        "        self.value = value\n"
        "    def run(self):\n"
        "        return self.value\n",
    )

    assert result.passed


def test_undefined_local(analyzer):
    result = analyzer.analyze(
        "main.py",
        "value = 10\ndef run():\n    print(value)\n    value = 20\n    return value\n",
    )

    assert not result.passed
    assert "UNDEFINED_LOCAL" in issue_codes(result)


def test_unused_import_is_nonblocking(analyzer):
    result = analyzer.analyze(
        "main.py",
        "import os\ndef run():\n    return 1\n",
    )

    assert result.passed


def test_unused_variable_is_nonblocking(analyzer):
    result = analyzer.analyze(
        "main.py",
        "def run():\n    unused_value = 1\n    return 2\n",
    )

    assert result.passed


def test_invalid_syntax(analyzer):
    result = analyzer.analyze(
        "main.py",
        "def run(:\n    return 1\n",
    )

    assert not result.passed
    assert "PYTHON_SYNTAX_ERROR" in issue_codes(result)


def test_unterminated_string(analyzer):
    result = analyzer.analyze(
        "main.py",
        "value = 'unterminated\n",
    )

    assert not result.passed
    assert "PYTHON_SYNTAX_ERROR" in issue_codes(result)


def test_duplicate_arguments(analyzer):
    result = analyzer.analyze(
        "main.py",
        "def run(value, value):\n    return value\n",
    )

    assert not result.passed
    assert "PYTHON_SYNTAX_ERROR" in issue_codes(result)


def test_return_outside_function(analyzer):
    result = analyzer.analyze(
        "main.py",
        "return 1\n",
    )

    assert not result.passed


def test_valid_future_annotations(analyzer):
    result = analyzer.analyze(
        "main.py",
        "from __future__ import annotations\n"
        "class Node:\n"
        "    def child(self) -> Node:\n"
        "        return self\n",
    )

    assert result.passed


def test_invalid_future_import(analyzer):
    result = analyzer.analyze(
        "main.py",
        "value = 1\nfrom __future__ import annotations\n",
    )

    assert not result.passed


def test_star_import_ambiguity(analyzer):
    result = analyzer.analyze(
        "main.py",
        "from math import *\ndef run():\n    return sqrt(4)\n",
    )

    assert not result.passed
    assert "AMBIGUOUS_STAR_IMPORT" in issue_codes(result)


def test_multiple_undefined_names(analyzer):
    result = analyzer.analyze(
        "main.py",
        "def run():\n    return missing_a + missing_b\n",
    )

    assert result.issue_count == 2


def test_diagnostic_location(analyzer):
    result = analyzer.analyze(
        "main.py",
        "def run():\n    return missing\n",
    )

    issue = result.issues[0]

    assert issue.line == 2
    assert issue.column == 12


def test_feedback_format(analyzer):
    result = analyzer.analyze(
        "main.py",
        "print(missing)\n",
    )

    feedback = result.to_feedback()

    assert "[UNDEFINED_NAME]" in feedback
    assert "line 1" in feedback
    assert "missing" in feedback


def test_valid_feedback_is_empty(analyzer):
    result = analyzer.analyze(
        "main.py",
        "value = 1\n",
    )

    assert result.to_feedback() == ""


@pytest.mark.parametrize("source", ["", " ", "\n\t"])
def test_empty_source(analyzer, source):
    result = analyzer.analyze("main.py", source)

    assert not result.passed
    assert "EMPTY_PYTHON_SOURCE" in issue_codes(result)


@pytest.mark.parametrize("source", [None, 123, {}, []])
def test_invalid_source_type(analyzer, source):
    with pytest.raises(TypeError):
        analyzer.analyze("main.py", source)


@pytest.mark.parametrize("path", ["", " ", None, 123])
def test_invalid_path(analyzer, path):
    with pytest.raises(ValueError):
        analyzer.analyze(path, "value = 1\n")


def test_source_size_limit(analyzer):
    result = analyzer.analyze(
        "main.py",
        "#" + "x" * MAX_SOURCE_BYTES,
    )

    assert not result.passed
    assert "SOURCE_TOO_LARGE" in issue_codes(result)


def test_invalid_utf8_source(analyzer):
    result = analyzer.analyze(
        "main.py",
        "value = '\ud800'",
    )

    assert not result.passed
    assert "INVALID_SOURCE_ENCODING" in issue_codes(result)


def test_diagnostic_limit(analyzer):
    source = "\n".join(f"print(undefined_{index})" for index in range(MAX_DIAGNOSTICS + 20))

    result = analyzer.analyze("main.py", source)

    assert result.issue_count == MAX_DIAGNOSTICS
    assert result.issues[-1].code == "DIAGNOSTICS_TRUNCATED"


def test_diagnostics_sorted(analyzer):
    result = analyzer.analyze(
        "main.py",
        "print(z_missing)\nprint(a_missing)\n",
    )

    assert result.issues[0].line == 1
    assert result.issues[1].line == 2


def test_source_is_not_executed(analyzer, tmp_path):
    marker = tmp_path / "execution_marker.txt"

    source = f"from pathlib import Path\nPath({str(marker)!r}).write_text('executed')\n"

    result = analyzer.analyze("main.py", source)

    assert result.passed
    assert not marker.exists()


def test_static_analyzer_failure_is_blocking(
    analyzer,
    monkeypatch,
):
    def broken_checker(*args, **kwargs):
        raise RuntimeError("Internal failure")

    monkeypatch.setattr(
        "backend.app.agents.generator.python_static_analyzer.Checker",
        broken_checker,
    )

    result = analyzer.analyze(
        "main.py",
        "value = 1\n",
    )

    assert not result.passed
    assert "STATIC_ANALYSIS_ERROR" in issue_codes(result)


def test_issue_is_immutable():
    issue = PythonStaticIssue(
        code="UNDEFINED_NAME",
        message="Undefined name.",
    )

    with pytest.raises(FrozenInstanceError):
        issue.code = "OTHER"


def test_result_is_immutable(analyzer):
    result = analyzer.analyze(
        "main.py",
        "value = 1\n",
    )

    with pytest.raises(FrozenInstanceError):
        result.path = "other.py"


def test_result_independence(analyzer):
    first = analyzer.analyze(
        "first.py",
        "print(missing)\n",
    )

    second = analyzer.analyze(
        "second.py",
        "value = 1\n",
    )

    assert not first.passed
    assert second.passed
    assert first.path == "first.py"
    assert second.path == "second.py"
