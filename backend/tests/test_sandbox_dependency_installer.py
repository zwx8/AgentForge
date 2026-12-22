from __future__ import annotations

import pytest

from backend.app.sandbox.dependency_installer import (
    DependencyInstaller,
    DependencyResolutionError,
    DependencyResolver,
    _dependency_install_failure_message,
    _disk_exhausted,
    _missing_binary_wheel,
    _pip_trusted_hosts,
    _transient_pip_failure,
)


def test_requirements_resolution():
    files = {
        "requirements.txt": ("# Runtime dependencies\nrequests>=2.31,<3\npytest>=8.0\n"),
    }

    manifest = DependencyResolver.resolve(files)

    assert manifest.dependency_count == 2
    assert any(item.startswith("requests") for item in manifest.requirements)


def test_pyproject_resolution():
    files = {
        "pyproject.toml": (
            "[project]\n"
            'dependencies = ["requests>=2.31"]\n'
            "[project.optional-dependencies]\n"
            'dev = ["pytest>=8.0"]\n'
        ),
    }

    manifest = DependencyResolver.resolve(files)

    assert "requests>=2.31" in manifest.requirements
    assert "pytest>=8.0" in manifest.requirements


def test_duplicate_requirements():
    files = {
        "requirements.txt": "requests>=2.31\n",
        "pyproject.toml": ('[project]\ndependencies = ["requests>=2.31"]\n'),
    }

    manifest = DependencyResolver.resolve(files)

    assert manifest.requirements.count("requests>=2.31") == 1


def test_runtime_only():
    manifest = DependencyResolver.resolve(
        {"requirements.txt": "requests>=2.31\n"},
        include_test_dependencies=False,
    )

    assert manifest.requirements == ("requests>=2.31",)


def test_default_test_dependency():
    manifest = DependencyResolver.resolve({})

    assert manifest.requirements == ("pytest>=8.0",)


@pytest.mark.parametrize(
    "requirement",
    [
        "-r other.txt",
        "--index-url https://example.com",
        "-e .",
        "../package",
        "requests @ https://example.com/package.whl",
        "package @ git+https://example.com/repo.git",
        "package @ file:///tmp/package",
    ],
)
def test_unsafe_requirements_rejected(requirement):
    with pytest.raises(DependencyResolutionError):
        DependencyResolver.resolve({"requirements.txt": requirement})


def test_invalid_pyproject():
    with pytest.raises(DependencyResolutionError):
        DependencyResolver.resolve({"pyproject.toml": "[invalid"})


def test_dynamic_dependencies_rejected():
    with pytest.raises(DependencyResolutionError):
        DependencyResolver.resolve({"pyproject.toml": ('[project]\ndynamic = ["dependencies"]\n')})


def test_download_command_binary_then_prefer_binary():
    binary = DependencyInstaller._download_command(
        ("httpx>=0.27",),
        only_binary=True,
        trusted_hosts=(),
        index_url="https://pypi.org/simple",
    )
    relaxed = DependencyInstaller._download_command(
        ("httpx>=0.27",),
        only_binary=False,
        trusted_hosts=("pypi.org", "files.pythonhosted.org"),
        index_url="https://pypi.org/simple",
    )
    assert "--only-binary=:all:" in binary
    assert "--prefer-binary" in binary
    assert "--only-binary=:all:" not in relaxed
    assert "--prefer-binary" in relaxed
    assert relaxed.count("--trusted-host") == 2


def test_pip_failure_classifiers():
    assert _transient_pip_failure("SSLError(SSLEOFError(8))")
    assert _missing_binary_wheel("ERROR: No matching distribution found for demo")
    assert _pip_trusted_hosts("https://pypi.org/simple")[:1] == ("pypi.org",)


@pytest.mark.parametrize(
    "requirement",
    [
        "sentence-transformers>=2.2.0",
        "torch>=2.0",
        "transformers==4.40.0",
        "nvidia-cublas==13.4.1.3",
        "faiss-gpu>=1.7.0",
    ],
)
def test_heavy_ml_requirements_rejected(requirement):
    with pytest.raises(DependencyResolutionError, match="forbidden in sandbox builds"):
        DependencyResolver.resolve({"requirements.txt": requirement})


def test_lightweight_rag_requirements_allowed():
    manifest = DependencyResolver.resolve(
        {
            "requirements.txt": (
                "httpx>=0.24.0\n"
                "faiss-cpu>=1.7.0\n"
                "pypdf>=3.0.0\n"
            ),
        },
        include_test_dependencies=False,
    )
    assert any(item.startswith("httpx") for item in manifest.requirements)
    assert any(item.startswith("faiss-cpu") for item in manifest.requirements)


def test_disk_exhausted_install_message():
    assert _disk_exhausted("OSError: [Errno 28] No space left on device")
    message = _dependency_install_failure_message(
        "OSError: [Errno 28] No space left on device\nCollecting torch"
    )
    assert "disk exhausted" in message.casefold()
    assert "sentence-transformers" in message.casefold() or "ollama" in message.casefold()
