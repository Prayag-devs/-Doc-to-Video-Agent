"""Document upload and parsing preview endpoint."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from app.services.doc_parser import UnsupportedDocumentError, parse_document

router = APIRouter(prefix="/uploads", tags=["uploads"])


class UploadParseResponse(BaseModel):
    """Normalized preview returned after parsing an uploaded document."""

    filename: str
    format: str
    title: str
    page_count: int
    word_count: int
    is_complex: bool
    raw_text: str


@router.post("/parse", response_model=UploadParseResponse)
async def parse_uploaded_doc(file: Annotated[UploadFile, File(...)]) -> UploadParseResponse:
    """Parse an uploaded PDF, DOCX, MD, or TXT document into normalized text."""
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded document is empty.")
    filename = file.filename or "instructions.txt"
    try:
        parsed = parse_document(data, filename)
    except UnsupportedDocumentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return UploadParseResponse(
        filename=parsed.filename,
        format=parsed.format,
        title=parsed.title,
        page_count=parsed.page_count,
        word_count=parsed.word_count,
        is_complex=parsed.is_complex,
        raw_text=parsed.raw_text,
    )
