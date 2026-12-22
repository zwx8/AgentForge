from collections.abc import Callable
from io import BytesIO
from typing import Any

from pypdf import PdfReader

from backend.app.tools.base import BaseTool, ToolDefinition
from backend.app.tools.exceptions import ToolExecutionError

MAX_DOCUMENT_BYTES = 20 * 1024 * 1024
DEFAULT_MAX_PAGES = 50
MAX_TEXT_CHARACTERS = 200_000


class PDFParserTool(BaseTool):
    """
    Extract text from an authorized PDF document.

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
            name="pdf_parser",
            description=("Extract text from an authorized PDF document identified by document_id."),
            input_schema={
                "type": "object",
                "properties": {
                    "document_id": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 128,
                    },
                    "max_pages": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 500,
                        "default": DEFAULT_MAX_PAGES,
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
        max_pages = arguments.get("max_pages", DEFAULT_MAX_PAGES)

        try:
            document_bytes = self._load_document(document_id)

        except Exception as exc:
            raise ToolExecutionError("Unable to retrieve the authorized document.") from exc

        if not isinstance(document_bytes, bytes):
            raise ToolExecutionError("Document loader returned an invalid payload.")

        if not document_bytes:
            raise ToolExecutionError("PDF document is empty.")

        if len(document_bytes) > MAX_DOCUMENT_BYTES:
            raise ToolExecutionError("PDF document exceeds the maximum allowed size.")

        try:
            reader = PdfReader(
                BytesIO(document_bytes),
                strict=False,
            )

            if reader.is_encrypted:
                raise ToolExecutionError("Encrypted PDF documents are not supported.")

            total_pages = len(reader.pages)

            if total_pages == 0:
                raise ToolExecutionError("PDF document contains no pages.")

            pages_to_parse = min(total_pages, max_pages)

            extracted_pages: list[dict[str, Any]] = []
            text_parts: list[str] = []
            remaining_characters = MAX_TEXT_CHARACTERS

            for page_index in range(pages_to_parse):
                page_text = reader.pages[page_index].extract_text() or ""

                page_text = page_text[:remaining_characters]

                remaining_characters -= len(page_text)

                extracted_pages.append(
                    {
                        "page": page_index + 1,
                        "text": page_text,
                    }
                )

                text_parts.append(page_text)

                if remaining_characters <= 0:
                    break

            return {
                "document_id": document_id,
                "total_pages": total_pages,
                "parsed_pages": len(extracted_pages),
                "truncated": (len(extracted_pages) < total_pages or remaining_characters <= 0),
                "text": "\n\n".join(text_parts),
                "pages": extracted_pages,
            }

        except ToolExecutionError:
            raise

        except Exception as exc:
            raise ToolExecutionError("Failed to parse PDF document.") from exc
