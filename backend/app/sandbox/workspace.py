from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from backend.app.schemas.project_plan import validate_project_path

MAX_WORKSPACE_FILES = 50
MAX_FILE_BYTES = 512 * 1024
MAX_WORKSPACE_BYTES = 5 * 1024 * 1024


class SandboxWorkspaceError(RuntimeError):
    """Raised when sandbox workspace management fails."""


@dataclass(frozen=True, slots=True)
class SandboxWorkspace:
    workspace_id: str
    root: Path
    project_dir: Path
    file_count: int
    total_bytes: int

    @property
    def exists(self) -> bool:
        return self.root.is_dir() and self.project_dir.is_dir()


class SandboxWorkspaceManager:
    """Manage isolated directories for generated project files.

    Workspace isolation alone is not a security sandbox.
    Generated code must be executed by an isolated executor.
    """

    def __init__(
        self,
        base_dir: str | Path | None = None,
    ) -> None:
        if base_dir is None:
            base_dir = Path(tempfile.gettempdir()) / "agentforge-sandboxes"

        self._base_dir = Path(base_dir).resolve()

        try:
            self._base_dir.mkdir(
                parents=True,
                exist_ok=True,
            )
        except OSError as exc:
            raise SandboxWorkspaceError("Unable to initialize sandbox directory.") from exc

        self._active: dict[str, SandboxWorkspace] = {}

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    @property
    def active_count(self) -> int:
        return len(self._active)

    @staticmethod
    def _validate_files(
        files: Mapping[str, str],
    ) -> dict[str, bytes]:
        if not isinstance(files, Mapping):
            raise TypeError("Project files must be a mapping.")

        if not files:
            raise SandboxWorkspaceError("Project files cannot be empty.")

        if len(files) > MAX_WORKSPACE_FILES:
            raise SandboxWorkspaceError("Project exceeds workspace file count limit.")

        validated: dict[str, bytes] = {}
        normalized_paths: set[str] = set()
        total_bytes = 0

        for path, content in files.items():
            if not isinstance(path, str):
                raise SandboxWorkspaceError("Project file paths must be strings.")

            if not isinstance(content, str):
                raise SandboxWorkspaceError("Project file content must be a string.")

            try:
                validate_project_path(path)
            except ValueError as exc:
                raise SandboxWorkspaceError(f"Invalid project file path: {path!r}") from exc

            normalized = path.casefold()

            if normalized in normalized_paths:
                raise SandboxWorkspaceError(f"Conflicting project file path: {path!r}")

            try:
                encoded = content.encode("utf-8")
            except UnicodeError as exc:
                raise SandboxWorkspaceError(f"Invalid file encoding: {path!r}") from exc

            if len(encoded) > MAX_FILE_BYTES:
                raise SandboxWorkspaceError(f"Project file exceeds size limit: {path!r}")

            total_bytes += len(encoded)

            if total_bytes > MAX_WORKSPACE_BYTES:
                raise SandboxWorkspaceError("Project exceeds workspace size limit.")

            normalized_paths.add(normalized)
            validated[path] = encoded

        for path in normalized_paths:
            parts = path.split("/")

            for index in range(1, len(parts)):
                parent = "/".join(parts[:index])

                if parent in normalized_paths:
                    raise SandboxWorkspaceError("Project contains a file-directory conflict.")

        return validated

    def create(
        self,
        files: Mapping[str, str],
    ) -> SandboxWorkspace:
        validated = self._validate_files(files)

        workspace_id = uuid4().hex
        root = self._base_dir / workspace_id
        project_dir = root / "project"

        try:
            root.mkdir(exist_ok=False)
        except OSError as exc:
            raise SandboxWorkspaceError("Unable to create sandbox workspace.") from exc

        try:
            project_dir.mkdir(exist_ok=False)

            for relative_path, content in validated.items():
                destination = (project_dir / relative_path).resolve()

                if not destination.is_relative_to(project_dir):
                    raise SandboxWorkspaceError("Project file escapes workspace.")

                destination.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                with destination.open("xb") as handle:
                    handle.write(content)

            workspace = SandboxWorkspace(
                workspace_id=workspace_id,
                root=root,
                project_dir=project_dir,
                file_count=len(validated),
                total_bytes=sum(len(content) for content in validated.values()),
            )

            self._active[workspace_id] = workspace

            return workspace

        except Exception as exc:
            try:
                shutil.rmtree(root)
            except OSError as cleanup_error:
                raise SandboxWorkspaceError(
                    "Workspace creation failed and partial workspace cleanup failed."
                ) from cleanup_error

            if isinstance(exc, SandboxWorkspaceError):
                raise

            raise SandboxWorkspaceError("Unable to write project into workspace.") from exc

    def get(
        self,
        workspace_id: str,
    ) -> SandboxWorkspace:
        workspace = self._active.get(workspace_id)

        if workspace is None:
            raise SandboxWorkspaceError("Unknown sandbox workspace.")

        return workspace

    def cleanup(
        self,
        workspace_id: str,
    ) -> None:
        workspace = self.get(workspace_id)
        root = workspace.root

        if root.parent != self._base_dir:
            raise SandboxWorkspaceError("Invalid workspace cleanup path.")

        if root.name != workspace_id:
            raise SandboxWorkspaceError("Workspace identity mismatch.")

        if root.is_symlink():
            raise SandboxWorkspaceError("Refusing to remove a symbolic-link workspace.")

        try:
            if root.exists():
                shutil.rmtree(root)
        except OSError as exc:
            raise SandboxWorkspaceError("Unable to clean up sandbox workspace.") from exc

        del self._active[workspace_id]

    @contextmanager
    def managed(
        self,
        files: Mapping[str, str],
    ) -> Iterator[SandboxWorkspace]:
        workspace = self.create(files)

        try:
            yield workspace
        finally:
            self.cleanup(workspace.workspace_id)
