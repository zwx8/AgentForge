from unittest.mock import Mock

import pytest

from backend.app.tools.exceptions import ToolExecutionError
from backend.app.tools.word_parser import WordParserTool


@pytest.fixture
def loader():
    return Mock(return_value=b"fake-docx")


@pytest.fixture
def tool(loader):
    return WordParserTool(load_document=loader)


def test_definition(tool):
    definition = tool.definition

    assert definition.name == "word_parser"
    assert definition.requires_approval is True
    assert definition.timeout_seconds == 30


def test_execute_extracts_paragraphs(tool, loader, monkeypatch):
    class FakeParagraph:
        def __init__(self, text):
            self.text = text

    class FakeDocument:
        paragraphs = [
            FakeParagraph("AgentForge"),
            FakeParagraph("Enterprise Knowledge Agent"),
        ]
        tables = []

    monkeypatch.setattr(
        "backend.app.tools.word_parser.Document",
        lambda *args, **kwargs: FakeDocument(),
    )

    result = tool.execute({"document_id": "doc-001"})

    assert result["document_id"] == "doc-001"
    assert result["paragraph_count"] == 2
    assert result["table_count"] == 0
    assert "AgentForge" in result["text"]
    assert "Enterprise Knowledge Agent" in result["text"]

    loader.assert_called_once_with("doc-001")


def test_execute_extracts_tables(tool, monkeypatch):
    class FakeCell:
        def __init__(self, text):
            self.text = text

    class FakeRow:
        cells = [
            FakeCell("Order ID"),
            FakeCell("Order Status"),
        ]

    class FakeTable:
        rows = [FakeRow()]

    class FakeDocument:
        paragraphs = []
        tables = [FakeTable()]

    monkeypatch.setattr(
        "backend.app.tools.word_parser.Document",
        lambda *args, **kwargs: FakeDocument(),
    )

    result = tool.execute({"document_id": "doc-001"})

    assert result["table_count"] == 1
    assert "Order ID" in result["text"]
    assert "Order Status" in result["text"]


def test_execute_rejects_empty_document(tool, loader):
    loader.return_value = b""

    with pytest.raises(ToolExecutionError):
        tool.execute({"document_id": "doc-001"})


def test_execute_rejects_oversized_document(tool, loader):
    loader.return_value = b"x" * (20 * 1024 * 1024 + 1)

    with pytest.raises(ToolExecutionError):
        tool.execute({"document_id": "doc-001"})


def test_execute_handles_loader_failure(tool, loader):
    loader.side_effect = FileNotFoundError()

    with pytest.raises(ToolExecutionError):
        tool.execute({"document_id": "doc-001"})


def test_execute_handles_invalid_docx(tool, monkeypatch):
    def fail_document(*args, **kwargs):
        raise ValueError("Invalid DOCX")

    monkeypatch.setattr(
        "backend.app.tools.word_parser.Document",
        fail_document,
    )

    with pytest.raises(ToolExecutionError):
        tool.execute({"document_id": "doc-001"})
