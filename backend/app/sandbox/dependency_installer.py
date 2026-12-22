from __future__ import annotations

import os
import shutil
import tempfile
import time
import tomllib
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from packaging.requirements import InvalidRequirement, Requirement

from backend.app.schemas.dependency_policy import sandbox_forbidden_package_reason
from backend.app.sandbox.executor import (
    DockerSandboxExecutor,
    SandboxExecutionConfig,
    SandboxExecutionResult,
)
from backend.app.sandbox.workspace import (
    SandboxWorkspace,
    SandboxWorkspaceManager,
)


def _pip_index_url() -> str:
    try:
        from backend.app.core.config import get_settings

        configured = get_settings().pip_index_url
        if configured and configured.strip():
            return configured.strip()
    except Exception:
        pass
    return os.getenv("AGENTFORGE_PIP_INDEX_URL", "https://pypi.org/simple").strip() or "https://pypi.org/simple"


def _pip_install_retries() -> int:
    try:
        from backend.app.core.config import get_settings

        return int(get_settings().pip_install_retries)
    except Exception:
        raw = os.getenv("AGENTFORGE_PIP_INSTALL_RETRIES", "3")
        try:
            value = int(raw)
        except ValueError:
            return 3
        return max(1, min(value, 8))


def _pip_trusted_hosts(index_url: str) -> tuple[str, ...]:
    try:
        from backend.app.core.config import get_settings

        configured = getattr(get_settings(), "pip_trusted_host", None)
        if configured and str(configured).strip():
            return tuple(
                part.strip()
                for part in str(configured).split(",")
                if part.strip()
            )
    except Exception:
        pass
    raw = os.getenv("AGENTFORGE_PIP_TRUSTED_HOST", "").strip()
    if raw:
        return tuple(part.strip() for part in raw.split(",") if part.strip())
    host = urlparse(index_url).hostname
    hosts = []
    if host:
        hosts.append(host)
    # Common PyPI CDN host paired with the simple index.
    if host in {"pypi.org", "pypi.python.org"}:
        hosts.append("files.pythonhosted.org")
    return tuple(dict.fromkeys(hosts))


def _host_wheelhouse_dir() -> Path | None:
    try:
        from backend.app.core.config import get_settings

        configured = getattr(get_settings(), "wheelhouse_dir", None)
        if configured and str(configured).strip():
            path = Path(str(configured).strip())
            if path.is_dir():
                return path.resolve()
    except Exception:
        pass
    raw = os.getenv("AGENTFORGE_WHEELHOUSE_DIR", "").strip()
    if not raw:
        return None
    path = Path(raw)
    return path.resolve() if path.is_dir() else None


def _is_dependency_artifact(path: Path) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    name = path.name.lower()
    return name.endswith(".whl") or name.endswith(".tar.gz") or name.endswith(".zip")


def _seed_host_wheelhouse(destination: Path) -> int:
    source = _host_wheelhouse_dir()
    if source is None:
        return 0
    copied = 0
    for path in source.iterdir():
        if not _is_dependency_artifact(path):
            continue
        target = destination / path.name
        if target.exists():
            continue
        shutil.copy2(path, target)
        copied += 1
    return copied


def _transient_pip_failure(text: str) -> bool:
    lowered = text.lower()
    return any(
        token in text or token.lower() in lowered
        for token in (
            "SSLError",
            "SSLEOFError",
            "CERTIFICATE_VERIFY_FAILED",
            "Max retries exceeded",
            "Connection reset",
            "Temporary failure",
            "Read timed out",
            "Connection aborted",
        )
    )


def _missing_binary_wheel(text: str) -> bool:
    lowered = text.lower()
    return any(
        token in lowered
        for token in (
            "no matching distribution",
            "from versions: none",
            "is not a supported wheel",
            "only binary",
            "--only-binary",
        )
    )


def _disk_exhausted(text: str) -> bool:
    lowered = (text or "").lower()
    return any(
        token in lowered
        for token in (
            "no space left on device",
            "errno 28",
            "enospc",
            "disk quota exceeded",
        )
    )


def _dependency_install_failure_message(detail: str) -> str:
    """Build an actionable install failure message from pip/sandbox stderr."""
    cleaned = (detail or "").strip()
    head = cleaned[:500]
    if _disk_exhausted(cleaned):
        return (
            "Dependency download failed: sandbox/Docker disk exhausted while "
            "fetching wheels (often torch/CUDA pulled by local embedding stacks). "
            "Prefer httpx against the local Ollama/OpenAI-compatible endpoint "
            "instead of sentence-transformers/torch, free Docker disk "
            "(`docker system prune`), or seed AGENTFORGE_WHEELHOUSE_DIR with "
            "prebuilt lightweight wheels."
            + (f" Detail: {head}" if head else "")
        )
    return (
        "Dependency download failed."
        + (f" {head}" if head else "")
        + " Check network/SSL access to the pip index, set"
        " AGENTFORGE_PIP_INDEX_URL / AGENTFORGE_PIP_TRUSTED_HOST,"
        " or seed AGENTFORGE_WHEELHOUSE_DIR with local wheels."
    )


MAX_REQUIREMENTS = 60
MAX_REQUIREMENT_LENGTH = 1024
MAX_WHEELHOUSE_BYTES = 512 * 1024 * 1024


class DependencyResolutionError(ValueError):
    """Invalid or unsupported dependency declaration."""


class DependencyInstallationError(RuntimeError):
    """Dependency preparation failed."""

    def __init__(
        self,
        message: str,
        *,
        result: SandboxExecutionResult | None = None,
    ) -> None:
        super().__init__(message)
        self.result = result


@dataclass(frozen=True, slots=True)
class DependencyManifest:
    requirements: tuple[str, ...]

    @property
    def dependency_count(self) -> int:
        return len(self.requirements)


@dataclass(frozen=True, slots=True)
class PreparedDependencies:
    manifest: DependencyManifest
    wheelhouse: Path
    download_result: SandboxExecutionResult
    wheel_count: int
    total_bytes: int


class DependencyResolver:
    """Resolve standard package requirements without executing code."""

    @staticmethod
    def _normalize(value: str) -> str:
        if not isinstance(value, str):
            raise DependencyResolutionError("Dependency must be a string.")

        value = value.strip()

        if not value or len(value) > MAX_REQUIREMENT_LENGTH:
            raise DependencyResolutionError("Invalid dependency length.")

        if value.startswith("-") or "\\" in value:
            raise DependencyResolutionError("Pip options and path dependencies are forbidden.")

        if any(char in value for char in ("\n", "\r", "\x00")):
            raise DependencyResolutionError("Invalid dependency characters.")

        try:
            requirement = Requirement(value)
        except InvalidRequirement as exc:
            raise DependencyResolutionError(f"Invalid requirement: {value!r}") from exc

        if requirement.url is not None:
            raise DependencyResolutionError("Direct URL dependencies are forbidden.")

        forbidden = sandbox_forbidden_package_reason(requirement.name)
        if forbidden:
            raise DependencyResolutionError(forbidden)

        return str(requirement)

    @classmethod
    def resolve(
        cls,
        files: Mapping[str, str],
        *,
        include_test_dependencies: bool = True,
    ) -> DependencyManifest:
        requirements: list[str] = []

        dependency_files = ["requirements.txt"]

        if include_test_dependencies:
            dependency_files.extend(
                [
                    "requirements-dev.txt",
                    "requirements-test.txt",
                ]
            )

        for filename in dependency_files:
            if filename not in files:
                continue

            for line in files[filename].splitlines():
                line = line.split("#", 1)[0].strip()

                if line:
                    requirements.append(cls._normalize(line))

        if "pyproject.toml" in files:
            try:
                document = tomllib.loads(files["pyproject.toml"])
            except tomllib.TOMLDecodeError as exc:
                raise DependencyResolutionError("Invalid pyproject.toml.") from exc

            project = document.get("project", {})

            if not isinstance(project, dict):
                raise DependencyResolutionError("Invalid project metadata.")

            dynamic = project.get("dynamic", [])

            if "dependencies" in dynamic:
                raise DependencyResolutionError("Dynamic dependencies are unsupported.")

            runtime = project.get("dependencies", [])

            if not isinstance(runtime, list):
                raise DependencyResolutionError("Project dependencies must be a list.")

            requirements.extend(cls._normalize(value) for value in runtime)

            if include_test_dependencies:
                optional = project.get(
                    "optional-dependencies",
                    {},
                )

                if not isinstance(optional, dict):
                    raise DependencyResolutionError("Invalid optional dependencies.")

                for group in ("dev", "test", "tests"):
                    values = optional.get(group, [])

                    if not isinstance(values, list):
                        raise DependencyResolutionError("Optional dependencies must be lists.")

                    requirements.extend(cls._normalize(value) for value in values)

        if include_test_dependencies:
            requirements.append("pytest>=8.0")

        unique = tuple(dict.fromkeys(requirements))

        if len(unique) > MAX_REQUIREMENTS:
            raise DependencyResolutionError("Too many project dependencies.")

        return DependencyManifest(requirements=unique)


class _WheelDownloadExecutor(DockerSandboxExecutor):
    """Trusted downloader; never receives generated project files."""

    def __init__(
        self,
        wheelhouse: Path,
        config: SandboxExecutionConfig,
    ) -> None:
        super().__init__(config)
        self._wheelhouse = wheelhouse.resolve()

    def _build_docker_command(
        self,
        *,
        workspace: SandboxWorkspace,
        command: tuple[str, ...],
        container_name: str,
    ) -> list[str]:
        arguments = super()._build_docker_command(
            workspace=workspace,
            command=command,
            container_name=container_name,
        )

        arguments[arguments.index("--network") + 1] = "bridge"

        source = str(self._wheelhouse)

        if "," in source or '"' in source:
            raise DependencyInstallationError("Unsupported wheelhouse path.")

        index = arguments.index("--entrypoint")

        arguments[index:index] = [
            "--mount",
            f"type=bind,source={source},target=/wheelhouse",
        ]

        return arguments


class DependencyInstaller:
    """Download packages in a dedicated container into a local wheelhouse."""

    def __init__(
        self,
        *,
        image: str = "python:3.12-slim",
        timeout_seconds: int = 300,
    ) -> None:
        self._config = SandboxExecutionConfig(
            image=image,
            timeout_seconds=timeout_seconds,
            memory_mb=1024,
        )

    @staticmethod
    def _download_command(
        requirements: tuple[str, ...],
        *,
        only_binary: bool,
        trusted_hosts: tuple[str, ...],
        index_url: str,
    ) -> list[str]:
        command = [
            "python",
            "-I",
            "-m",
            "pip",
            "--isolated",
            "--disable-pip-version-check",
            "--no-cache-dir",
            "download",
        ]
        if only_binary:
            command.append("--only-binary=:all:")
        command.extend(
            [
                "--prefer-binary",
                "--index-url",
                index_url,
                "--dest",
                "/wheelhouse",
            ]
        )
        for host in trusted_hosts:
            command.extend(["--trusted-host", host])
        command.append("--")
        command.extend(requirements)
        return command

    @contextmanager
    def prepare(
        self,
        manifest: DependencyManifest,
    ) -> Iterator[PreparedDependencies]:
        if not isinstance(manifest, DependencyManifest):
            raise TypeError("Expected DependencyManifest.")

        requirements = tuple(
            DependencyResolver._normalize(value) for value in manifest.requirements
        )

        if len(requirements) > MAX_REQUIREMENTS:
            raise DependencyResolutionError("Too many project dependencies.")

        with tempfile.TemporaryDirectory(prefix="agentforge-wheels-") as directory:
            wheelhouse = Path(directory).resolve()
            _seed_host_wheelhouse(wheelhouse)

            manager = SandboxWorkspaceManager()

            # Only trusted placeholder content is mounted.
            # Generated project code is never exposed here.
            with manager.managed({"README.md": "Trusted dependency downloader.\n"}) as workspace:
                executor = _WheelDownloadExecutor(
                    wheelhouse,
                    self._config,
                )

                index_url = _pip_index_url()
                configured_trusted = _pip_trusted_hosts(index_url)
                # Auto-derived hosts are only attached after an SSL failure.
                auto_trusted = configured_trusted
                explicit_trusted = bool(os.getenv("AGENTFORGE_PIP_TRUSTED_HOST", "").strip())
                try:
                    from backend.app.core.config import get_settings

                    explicit_trusted = explicit_trusted or bool(
                        getattr(get_settings(), "pip_trusted_host", None)
                    )
                except Exception:
                    pass
                result = None

                if requirements:
                    retries = _pip_install_retries()
                    modes = (True, False)  # binary-only first, then prefer-binary + sdist
                    use_trusted = explicit_trusted
                    for only_binary in modes:
                        for attempt in range(1, retries + 1):
                            command = self._download_command(
                                requirements,
                                only_binary=only_binary,
                                trusted_hosts=(auto_trusted if use_trusted else ()),
                                index_url=index_url,
                            )
                            result = executor.execute(workspace, command)
                            if result.succeeded:
                                break
                            detail = ((result.stderr or "") + (result.stdout or ""))
                            ssl_failure = any(
                                token in detail
                                for token in (
                                    "SSLError",
                                    "SSLEOFError",
                                    "CERTIFICATE_VERIFY_FAILED",
                                )
                            )
                            if ssl_failure and not use_trusted and auto_trusted:
                                use_trusted = True
                                time.sleep(min(2 ** (attempt - 1), 8))
                                continue
                            if _transient_pip_failure(detail) and attempt < retries:
                                time.sleep(min(2 ** (attempt - 1), 8))
                                continue
                            if only_binary and _missing_binary_wheel(detail):
                                break  # fall through to prefer-binary / sdist mode
                            break
                        if result is not None and result.succeeded:
                            break
                else:
                    result = executor.execute(
                        workspace,
                        ["python", "-I", "-c", "print('No dependencies')"],
                    )

            if result is None or not result.succeeded:
                detail = ""
                if result is not None:
                    detail = (result.stderr or result.stdout or "").strip()
                raise DependencyInstallationError(
                    _dependency_install_failure_message(detail),
                    result=result,
                )

            total_bytes = 0
            wheel_count = 0

            for path in wheelhouse.iterdir():
                if not _is_dependency_artifact(path):
                    raise DependencyInstallationError("Unexpected dependency artifact.")

                total_bytes += path.stat().st_size
                wheel_count += 1

                if total_bytes > MAX_WHEELHOUSE_BYTES:
                    raise DependencyInstallationError("Downloaded dependencies exceed size limit.")

            if requirements and wheel_count == 0:
                raise DependencyInstallationError(
                    "Dependency download produced no installable artifacts."
                )

            yield PreparedDependencies(
                manifest=DependencyManifest(requirements),
                wheelhouse=wheelhouse,
                download_result=result,
                wheel_count=wheel_count,
                total_bytes=total_bytes,
            )
