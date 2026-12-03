"""Document ingestion for PDF, DOCX, Markdown, and plain text."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Literal

from docx import Document as DocxDocument
from pydantic import BaseModel, Field
from pypdf import PdfReader

DocumentFormat = Literal["pdf", "docx", "md", "txt"]


class UnsupportedDocumentError(ValueError):
    """Raised when an uploaded document format is not supported or unreadable."""


class ParsedDocument(BaseModel):
    """Normalized document content extracted from PDF, DOCX, MD, or TXT."""

    filename: str
    format: DocumentFormat
    title: str
    raw_text: str
    lines: list[str] = Field(default_factory=list)
    page_count: int = 1
    word_count: int = 0
    is_complex: bool = False


def parse_document(data: bytes, filename: str) -> ParsedDocument:
    """Parse PDF, DOCX, MD, or TXT bytes into a normalized ParsedDocument."""
    suffix = Path(filename).suffix.lower().lstrip(".")
    if suffix == "markdown":
        suffix = "md"
    if suffix not in {"pdf", "docx", "md", "txt"}:
        raise UnsupportedDocumentError(
            f"Unsupported document extension {suffix!r} for {filename!r}; expected pdf, docx, md, or txt."
        )

    fmt: DocumentFormat = suffix  # type: ignore[assignment]
    page_count = 1
    if fmt == "pdf":
        raw_text, page_count = _extract_pdf(data)
    elif fmt == "docx":
        raw_text = _extract_docx(data)
    else:
        raw_text = data.decode("utf-8", errors="replace")

    normalized_lines = _clean_lines(raw_text)
    cleaned_text = "\n".join(normalized_lines)
    title = _infer_title(normalized_lines, filename)
    word_count = len(re.findall(r"\S+", cleaned_text))
    is_complex = page_count > 3 or word_count > 800 or len(normalized_lines) > 25

    return ParsedDocument(
        filename=filename,
        format=fmt,
        title=title,
        raw_text=cleaned_text,
        lines=normalized_lines,
        page_count=page_count,
        word_count=word_count,
        is_complex=is_complex,
    )


def _extract_pdf(data: bytes) -> tuple[str, int]:
    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        return "\n".join(p for p in pages if p), max(1, len(reader.pages))
    except Exception as exc:
        raise UnsupportedDocumentError(f"Failed to parse PDF document: {exc}") from exc


def _extract_docx(data: bytes) -> str:
    try:
        doc = DocxDocument(io.BytesIO(data))
        parts: list[str] = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        return "\n".join(parts)
    except Exception as exc:
        raise UnsupportedDocumentError(f"Failed to parse DOCX document: {exc}") from exc


def _clean_lines(raw_text: str) -> list[str]:
    lines: list[str] = []
    for raw_line in raw_text.splitlines():
        cleaned = raw_line.strip()
        if cleaned:
            lines.append(cleaned)
    return lines


def _infer_title(lines: list[str], filename: str) -> str:
    for line in lines:
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
            if heading:
                return heading
        if not re.match(r"^(?:\d+[.)]|[-*+])\s+", line):
            return line[:120]
    return Path(filename).stem or "Untitled Guide"
