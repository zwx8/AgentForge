from __future__ import annotations

import pytest

from backend.app.sandbox.workspace import (
    MAX_FILE_BYTES,
    MAX_WORKSPACE_FILES,
    SandboxWorkspaceError,
    SandboxWorkspaceManager,
)


@pytest.fixture
def manager(tmp_path):
    return SandboxWorkspaceManager(
        base_dir=tmp_path / "sandboxes",
    )


@pytest.fixture
def project_files():
    return {
        "main.py": "print('Hello AgentForge')\n",
        "agent/__init__.py": "",
        "agent/core.py": ("def run(value):\n    return value.upper()\n"),
        "README.md": "# Generated Agent\n",
    }


def test_create_workspace(manager, project_files):
    workspace = manager.create(project_files)

    assert workspace.exists
    assert workspace.file_count == len(project_files)
    assert manager.active_count == 1

    for path, content in project_files.items():
        destination = workspace.project_dir / path

        assert destination.is_file()
        assert destination.read_bytes() == content.encode("utf-8")

    manager.cleanup(workspace.workspace_id)


def test_workspace_isolation(manager, project_files):
    first = manager.create(project_files)
    second = manager.create(project_files)

    assert first.workspace_id != second.workspace_id
    assert first.root != second.root

    (first.project_dir / "main.py").write_text(
        "modified",
        encoding="utf-8",
    )

    assert (second.project_dir / "main.py").read_bytes() == project_files["main.py"].encode("utf-8")

    manager.cleanup(first.workspace_id)
    manager.cleanup(second.workspace_id)


def test_cleanup(manager, project_files):
    workspace = manager.create(project_files)

    manager.cleanup(workspace.workspace_id)

    assert not workspace.root.exists()
    assert manager.active_count == 0


def test_managed_workspace(manager, project_files):
    with manager.managed(project_files) as workspace:
        assert workspace.exists
        assert manager.active_count == 1

    assert not workspace.root.exists()
    assert manager.active_count == 0


def test_cleanup_after_exception(manager, project_files):
    with pytest.raises(RuntimeError, match="test failure"):
        with manager.managed(project_files) as workspace:
            raise RuntimeError("test failure")

    assert not workspace.root.exists()
    assert manager.active_count == 0


@pytest.mark.parametrize(
    "path",
    [
        "../escape.py",
        "/absolute.py",
        "C:/escape.py",
        "folder/../../escape.py",
        "folder\\escape.py",
    ],
)
def test_invalid_paths(manager, path):
    with pytest.raises(SandboxWorkspaceError):
        manager.create({path: "invalid"})

    assert manager.active_count == 0
    assert not list(manager.base_dir.iterdir())


def test_empty_project_rejected(manager):
    with pytest.raises(
        SandboxWorkspaceError,
        match="cannot be empty",
    ):
        manager.create({})


def test_duplicate_case_paths(manager):
    with pytest.raises(
        SandboxWorkspaceError,
        match="Conflicting",
    ):
        manager.create(
            {
                "main.py": "first",
                "MAIN.py": "second",
            }
        )


def test_file_directory_conflict(manager):
    with pytest.raises(
        SandboxWorkspaceError,
        match="file-directory conflict",
    ):
        manager.create(
            {
                "agent": "file",
                "agent/core.py": "source",
            }
        )


def test_file_size_limit(manager):
    with pytest.raises(
        SandboxWorkspaceError,
        match="file exceeds size limit",
    ):
        manager.create(
            {
                "large.py": "x" * (MAX_FILE_BYTES + 1),
            }
        )


def test_file_count_limit(manager):
    files = {f"file_{index}.py": "print(1)" for index in range(MAX_WORKSPACE_FILES + 1)}

    with pytest.raises(
        SandboxWorkspaceError,
        match="file count limit",
    ):
        manager.create(files)


def test_unknown_workspace(manager):
    with pytest.raises(
        SandboxWorkspaceError,
        match="Unknown",
    ):
        manager.get("unknown")


def test_get_workspace(manager, project_files):
    with manager.managed(project_files) as workspace:
        assert manager.get(workspace.workspace_id) == workspace


def test_utf8_content(manager):
    content = "# 实验室设备排程 Agent\n"

    with manager.managed({"README.md": content}) as workspace:
        assert workspace.total_bytes == len(content.encode("utf-8"))

        assert (workspace.project_dir / "README.md").read_text(encoding="utf-8") == content


def test_generated_code_is_not_executed(manager):
    with manager.managed({"main.py": ("raise RuntimeError('Must not execute')\n")}) as workspace:
        assert (workspace.project_dir / "main.py").is_file()
