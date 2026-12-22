from unittest.mock import Mock

import pytest

from backend.app.tools.exceptions import ToolExecutionError
from backend.app.tools.pdf_parser import PDFParserTool


@pytest.fixture
def loader():
    return Mock(return_value=b"%PDF-test")


@pytest.fixture
def tool(loader):
    return PDFParserTool(load_document=loader)


def test_definition(tool):
    definition = tool.definition

    assert definition.name == "pdf_parser"
    assert definition.requires_approval is True
    assert definition.timeout_seconds == 30


def test_execute_extracts_text(tool, loader, monkeypatch):
    class FakePage:
        def extract_text(self):
            return "AgentForge PDF content"

    class FakeReader:
        is_encrypted = False
        pages = [FakePage(), FakePage()]

    monkeypatch.setattr(
        "backend.app.tools.pdf_parser.PdfReader",
        lambda *args, **kwargs: FakeReader(),
    )

    result = tool.execute({"document_id": "doc-001"})

    assert result["document_id"] == "doc-001"
    assert result["total_pages"] == 2
    assert result["parsed_pages"] == 2
    assert result["truncated"] is False
    assert "AgentForge PDF content" in result["text"]

    loader.assert_called_once_with("doc-001")


def test_execute_limits_pages(tool, monkeypatch):
    class FakePage:
        def extract_text(self):
            return "page content"

    class FakeReader:
        is_encrypted = False
        pages = [FakePage() for _ in range(5)]

    monkeypatch.setattr(
        "backend.app.tools.pdf_parser.PdfReader",
        lambda *args, **kwargs: FakeReader(),
    )

    result = tool.execute(
        {
            "document_id": "doc-001",
            "max_pages": 2,
        }
    )

    assert result["total_pages"] == 5
    assert result["parsed_pages"] == 2
    assert result["truncated"] is True


def test_execute_rejects_empty_document(tool, loader):
    loader.return_value = b""

    with pytest.raises(ToolExecutionError):
        tool.execute({"document_id": "doc-001"})


def test_execute_rejects_oversized_document(tool, loader):
    loader.return_value = b"x" * (20 * 1024 * 1024 + 1)

    with pytest.raises(ToolExecutionError):
        tool.execute({"document_id": "doc-001"})


def test_execute_rejects_encrypted_pdf(tool, monkeypatch):
    class FakeReader:
        is_encrypted = True

    monkeypatch.setattr(
        "backend.app.tools.pdf_parser.PdfReader",
        lambda *args, **kwargs: FakeReader(),
    )

    with pytest.raises(ToolExecutionError):
        tool.execute({"document_id": "doc-001"})


def test_execute_handles_loader_failure(tool, loader):
    loader.side_effect = FileNotFoundError()

    with pytest.raises(ToolExecutionError):
        tool.execute({"document_id": "doc-001"})
