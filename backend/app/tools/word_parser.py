from collections.abc import Callable
from io import BytesIO
from typing import Any

from docx import Document

from backend.app.tools.base import BaseTool, ToolDefinition
from backend.app.tools.exceptions import ToolExecutionError

MAX_DOCUMENT_BYTES = 20 * 1024 * 1024
MAX_TEXT_CHARACTERS = 200_000


class WordParserTool(BaseTool):
    """
    Extract text from an authorized DOCX document.

    Document loading is delegated to a trusted server-side loader.
    The loader must enforce document access authorization.
    """

    def __init__(
        self,
        *,
        load_document: Callable[[str], bytes],
    ) -> None:
        if not callable(load_document):
            raise ValueError("load_document must be callable.")

        self._load_document = load_document

        self._definition = ToolDefinition(
            name="word_parser",
            description=(
                "Extract text from an authorized Word document identified by document_id."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "document_id": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 128,
                    },
                },
                "required": ["document_id"],
                "additionalProperties": False,
            },
            requires_approval=True,
            timeout_seconds=30,
        )

    @property
    def definition(self) -> ToolDefinition:
        return self._definition

    def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        document_id = arguments["document_id"]

        try:
            document_bytes = self._load_document(document_id)

        except Exception as exc:
            raise ToolExecutionError("Unable to retrieve the authorized document.") from exc

        if not isinstance(document_bytes, bytes):
            raise ToolExecutionError("Document loader returned an invalid payload.")

        if not document_bytes:
            raise ToolExecutionError("Word document is empty.")

        if len(document_bytes) > MAX_DOCUMENT_BYTES:
            raise ToolExecutionError("Word document exceeds the maximum allowed size.")

        try:
            document = Document(BytesIO(document_bytes))

            text_parts: list[str] = []
            remaining_characters = MAX_TEXT_CHARACTERS

            def append_text(value: str) -> None:
                nonlocal remaining_characters

                if remaining_characters <= 0:
                    return

                value = value[:remaining_characters]

                text_parts.append(value)
                remaining_characters -= len(value)

            # Extract paragraphs, including headings.
            for paragraph in document.paragraphs:
                append_text(paragraph.text)

                if remaining_characters <= 0:
                    break

            # Extract table contents.
            if remaining_characters > 0:
                for table in document.tables:
                    for row in table.rows:
                        append_text(" | ".join(cell.text for cell in row.cells))

                        if remaining_characters <= 0:
                            break

                    if remaining_characters <= 0:
                        break

            extracted_text = "\n".join(part for part in text_parts if part.strip())

            return {
                "document_id": document_id,
                "paragraph_count": len(document.paragraphs),
                "table_count": len(document.tables),
                "truncated": remaining_characters <= 0,
                "text": extracted_text,
            }

        except Exception as exc:
            raise ToolExecutionError("Failed to parse Word document.") from exc
