from unittest.mock import Mock

import pytest

from backend.app.agents.generator.code_generation_context import (
    CodeGenerationContext,
)
from backend.app.agents.generator.file_code_generator import (
    FileCodeGenerator,
    GeneratedContentError,
)
from backend.app.agents.generator.generated_file_validator import (
    GeneratedFileValidator,
    validate_configuration_content,
)


VALID_TOML = """
[project]
name = "example-agent"
version = "0.1.0"
dependencies = ["httpx>=0.27,<1.0"]
"""


INVALID_TOML = """
[project]
name = "example-agent"

authors = [
    { name = "Example Author" }

keywords = [
    "agent",
]
"""


@pytest.mark.parametrize(
    "path, content",
    [
        ("pyproject.toml", VALID_TOML),
        ("settings.toml", "[agent]\nmax_steps = 12"),
        ("requirements.txt", "httpx>=0.27,<1.0"),
        ("README.md", "# Example Agent"),
    ],
)
def test_valid_configuration(path, content):
    validate_configuration_content(path, content)


@pytest.mark.parametrize(
    "path, content",
    [
        ("pyproject.toml", INVALID_TOML),
        ("settings.toml", "values = [1, 2"),
        ("settings.TOML", "values = [1, 2"),
        ("settings.toml", "value = 1\nvalue = 2"),
        ("requirements.txt", "invalid requirement !!!"),
        (
            "requirements.txt",
            "--index-url https://example.invalid/simple",
        ),
        (
            "pyproject.toml",
            '[project]\ndependencies = ["invalid !!!"]',
        ),
    ],
)
def test_invalid_configuration(path, content):
    with pytest.raises(ValueError):
        validate_configuration_content(path, content)


def test_generator_accepts_valid_toml():
    FileCodeGenerator._validate_content(
        "pyproject.toml",
        VALID_TOML,
    )


def test_generator_rejects_invalid_toml():
    with pytest.raises(
        GeneratedContentError,
        match="Invalid TOML",
    ):
        FileCodeGenerator._validate_content(
            "pyproject.toml",
            INVALID_TOML,
        )


def test_validator_rejects_invalid_toml():
    context = Mock(spec=CodeGenerationContext)
    context.target_path = "pyproject.toml"

    result = GeneratedFileValidator().validate(
        context,
        INVALID_TOML,
    )

    assert not result.passed
    assert result.issues[0].code == "INVALID_CONFIGURATION"


def test_validator_accepts_valid_toml():
    context = Mock(spec=CodeGenerationContext)
    context.target_path = "pyproject.toml"

    result = GeneratedFileValidator().validate(
        context,
        VALID_TOML,
    )

    assert result.passed
