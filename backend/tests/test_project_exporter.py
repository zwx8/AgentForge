from io import BytesIO
from zipfile import ZipFile

import pytest

from backend.app.agents.generator.exporter import (
    create_project_zip,
    export_project_to_directory,
)


@pytest.fixture
def project_files():
    return {
        "main.py": 'print("Hello AgentForge")\n',
        "agent.py": "class Agent:\n    pass\n",
        "config.py": "MODEL = 'qwen3:4b-instruct'\n",
        "README.md": "# Generated Agent\n",
        "agent_spec.json": '{"name": "test_agent"}\n',
    }


def test_exporter_writes_project_files(
    tmp_path,
    project_files,
):
    output_dir = tmp_path / "generated_agent"

    result = export_project_to_directory(
        project_files,
        output_dir,
    )

    assert result == output_dir.resolve()

    for relative_path, content in project_files.items():
        exported_file = output_dir / relative_path

        assert exported_file.is_file()
        assert exported_file.read_text(encoding="utf-8") == content


def test_exporter_creates_nested_directories(tmp_path):
    files = {
        "src/agent/main.py": "print('Agent')\n",
        "src/agent/config.py": "MODEL = 'test'\n",
    }

    output_dir = tmp_path / "project"

    export_project_to_directory(
        files,
        output_dir,
    )

    assert (output_dir / "src/agent/main.py").is_file()

    assert (output_dir / "src/agent/config.py").is_file()


def test_exporter_does_not_delete_unrelated_files(
    tmp_path,
    project_files,
):
    output_dir = tmp_path / "project"
    output_dir.mkdir()

    unrelated = output_dir / "notes.txt"
    unrelated.write_text("Keep me.", encoding="utf-8")

    export_project_to_directory(
        project_files,
        output_dir,
    )

    assert unrelated.read_text(encoding="utf-8") == "Keep me."


def test_exporter_rejects_path_traversal(tmp_path):
    files = {
        "../outside.py": "print('unsafe')",
    }

    with pytest.raises(ValueError):
        export_project_to_directory(
            files,
            tmp_path / "project",
        )


def test_exporter_rejects_empty_files():
    with pytest.raises(ValueError):
        export_project_to_directory({}, "generated_agent")


def test_exporter_rejects_non_string_content():
    with pytest.raises(ValueError):
        export_project_to_directory(
            {"main.py": 123},
            "generated_agent",
        )


def test_exporter_creates_valid_zip(project_files):
    zip_bytes = create_project_zip(project_files)

    assert isinstance(zip_bytes, bytes)
    assert len(zip_bytes) > 0

    with ZipFile(BytesIO(zip_bytes)) as archive:
        names = set(archive.namelist())

        assert names == set(project_files)

        for filename, content in project_files.items():
            assert archive.read(filename).decode("utf-8") == content


def test_zip_exporter_rejects_path_traversal():
    with pytest.raises(ValueError):
        create_project_zip(
            {
                "../../outside.py": "unsafe",
            }
        )


def test_zip_exporter_rejects_oversized_file():
    with pytest.raises(ValueError):
        create_project_zip(
            {
                "large.txt": "x" * (512 * 1024 + 1),
            }
        )
