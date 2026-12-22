from __future__ import annotations

from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

MAX_FILES = 50
MAX_FILE_SIZE = 512 * 1024
MAX_TOTAL_SIZE = 5 * 1024 * 1024


def _validate_project_files(
    files: dict[str, str],
) -> dict[str, str]:
    """Validate project paths and contents before exporting."""

    if not isinstance(files, dict) or not files:
        raise ValueError("Project files cannot be empty.")

    if len(files) > MAX_FILES:
        raise ValueError("Project contains too many files.")

    validated: dict[str, str] = {}
    total_size = 0

    for raw_path, content in files.items():
        if (
            not isinstance(raw_path, str)
            or not raw_path
            or "\\" in raw_path
            or ":" in raw_path
            or "\x00" in raw_path
        ):
            raise ValueError(f"Invalid project file path: {raw_path!r}")

        path = PurePosixPath(raw_path)

        if (
            path.is_absolute()
            or any(part in {"", ".", ".."} for part in path.parts)
            or not path.parts
        ):
            raise ValueError(f"Unsafe project file path: {raw_path}")

        if not isinstance(content, str):
            raise ValueError(f"Project file content must be a string: {raw_path}")

        size = len(content.encode("utf-8"))

        if size > MAX_FILE_SIZE:
            raise ValueError(f"Project file exceeds size limit: {raw_path}")

        total_size += size

        if total_size > MAX_TOTAL_SIZE:
            raise ValueError("Project exceeds total export size limit.")

        normalized_path = path.as_posix()

        if normalized_path in validated:
            raise ValueError(f"Duplicate project file path: {normalized_path}")

        validated[normalized_path] = content

    return validated


def export_project_to_directory(
    files: dict[str, str],
    output_dir: str | Path,
) -> Path:
    """
    Write generated project files into an independent directory.

    Existing unrelated files are not deleted.
    Existing generated files with matching names are overwritten.
    """

    validated = _validate_project_files(files)

    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    if not root.is_dir():
        raise ValueError("Project output path must be a directory.")

    for relative_path, content in validated.items():
        target = root.joinpath(*PurePosixPath(relative_path).parts)

        parent = target.parent
        parent.mkdir(parents=True, exist_ok=True)

        resolved_parent = parent.resolve()

        try:
            resolved_parent.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Project path escapes output directory: {relative_path}") from exc

        if target.is_symlink():
            raise ValueError(f"Symbolic links are not allowed: {relative_path}")

        resolved_target = target.resolve()

        try:
            resolved_target.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Project path escapes output directory: {relative_path}") from exc

        if resolved_target.exists() and not resolved_target.is_file():
            raise ValueError(f"Project target must be a regular file: {relative_path}")

        resolved_target.write_text(
            content,
            encoding="utf-8",
            newline="\n",
        )

    return root


def create_project_zip(
    files: dict[str, str],
) -> bytes:
    """Create an in-memory ZIP archive of a generated Agent project."""

    validated = _validate_project_files(files)

    buffer = BytesIO()

    with ZipFile(
        buffer,
        mode="w",
        compression=ZIP_DEFLATED,
    ) as archive:
        for relative_path, content in validated.items():
            archive.writestr(
                relative_path,
                content.encode("utf-8"),
            )

    return buffer.getvalue()
