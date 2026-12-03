"""Unit tests for Module 3: PDF/DOCX/MD/TXT ingestion and StubPlanner/OpenAIPlanner."""

from __future__ import annotations

import io
import json
from typing import Any

import httpx2
import pytest
from docx import Document as DocxDocument

from app.agents.planner import OpenAIPlanner, StubPlanner
from app.services.doc_parser import UnsupportedDocumentError, parse_document
from app.services.openai_client import OpenAIResponsesClient


def _build_minimal_pdf(text: str) -> bytes:
    """Build a valid single-page PDF containing `text` without external dependencies."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream_data = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET\n".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream_data)} >> stream\n".encode("latin-1")
        + stream_data
        + b"endstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return bytes(out)


def _build_docx(lines: list[str]) -> bytes:
    doc = DocxDocument()
    for line in lines:
        doc.add_paragraph(line)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_parse_pdf_docx_md_txt_formats() -> None:
    md_doc = parse_document(b"# Onboarding Guide\n1. Click Settings\n2. Click Save\n", "guide.md")
    assert md_doc.format == "md"
    assert md_doc.title == "Onboarding Guide"
    assert len(md_doc.lines) == 3

    txt_doc = parse_document(b"Project Setup\n1. Open Dashboard\n", "notes.txt")
    assert txt_doc.format == "txt"
    assert txt_doc.title == "Project Setup"

    docx_bytes = _build_docx(["Account Guide", "1. Enter username", "2. Click Save"])
    docx_doc = parse_document(docx_bytes, "account.docx")
    assert docx_doc.format == "docx"
    assert "Enter username" in docx_doc.raw_text

    pdf_bytes = _build_minimal_pdf("1. Open Billing Page")
    pdf_doc = parse_document(pdf_bytes, "billing.pdf")
    assert pdf_doc.format == "pdf"
    assert "Open Billing Page" in pdf_doc.raw_text

    with pytest.raises(UnsupportedDocumentError):
        parse_document(b"binary", "guide.exe")


@pytest.mark.asyncio
async def test_stub_planner_handles_secrets_ambiguities_and_irreversible_flags() -> None:
    raw = (
        "# Admin Cleanup\n"
        '1. Fill password into Password\n'
        '2. Fill "Project Alpha" into Project Name\n'
        "3. Click the button\n"
        '4. Click "Delete Workspace"\n'
    )
    doc = parse_document(raw.encode("utf-8"), "cleanup.md")
    planner = StubPlanner()
    plan = await planner.build_plan(
        doc,
        target_url="http://127.0.0.1:8000",
        secret_keys=["password"],
        requires_auth=True,
    )

    assert plan.requires_auth is True
    assert len(plan.steps) == 4
    assert plan.steps[0].input_value == "{{secret:password}}"
    assert plan.steps[1].input_value == "Project Alpha"
    assert plan.steps[3].confirmed is False
    assert any(a.severity == "warning" and a.step_id == "step-3" for a in plan.ambiguities)
    assert any(a.severity == "blocking" and a.step_id == "step-4" for a in plan.ambiguities)


@pytest.mark.asyncio
async def test_openai_planner_structured_output_and_no_raw_secrets_sent() -> None:
    sent_bodies: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        raw_body = request.content.decode("utf-8")
        sent_bodies.append(raw_body)
        parsed_plan = {
            "doc_title": "User Settings Flow",
            "requires_auth": True,
            "steps": [
                {
                    "id": "step-1",
                    "order": 1,
                    "title": "Open Settings",
                    "intent": "Navigate to settings",
                    "target_description": "Settings link",
                    "action_hint": "click",
                    "input_value": None,
                    "expected_outcome": "Settings heading visible",
                    "critical": True,
                    "confirmed": False,
                    "chapter_title": "Open Settings",
                },
                {
                    "id": "step-2",
                    "order": 2,
                    "title": "Update API password",
                    "intent": "Enter password",
                    "target_description": "Password input",
                    "action_hint": "fill",
                    "input_value": "{{secret:password}}",
                    "expected_outcome": "Password updated",
                    "critical": True,
                    "confirmed": False,
                    "chapter_title": "Update password",
                },
            ],
            "ambiguities": [],
            "notes": "Clean plan",
        }
        return httpx2.Response(
            200,
            json={
                "id": "resp_123",
                "object": "response",
                "created_at": 1700000000,
                "model": "gpt-6.2-sol",
                "status": "completed",
                "output": [
                    {
                        "id": "msg_123",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps(parsed_plan),
                                "annotations": [],
                            }
                        ],
                    }
                ],
                "usage": {
                    "input_tokens": 100,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens": 50,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 150,
                },
            },
        )

    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    resp_client = OpenAIResponsesClient(api_key="sk-test-key", http_client=http_client)
    planner = OpenAIPlanner(resp_client)
    doc = parse_document(b"# Settings\n1. Open Settings\n2. Enter password\n", "settings.md")

    try:
        plan = await planner.build_plan(
            doc,
            target_url="http://127.0.0.1:8000",
            secret_keys=["password"],
            requires_auth=True,
        )
    finally:
        await resp_client.aclose()

    assert len(sent_bodies) == 1
    body_json: dict[str, Any] = json.loads(sent_bodies[0])
    assert body_json["model"] == "gpt-6.2-sol"
    assert "{{secret:password}}" in sent_bodies[0]
    assert plan.model_used == "gpt-6.2-sol"
    assert len(plan.steps) == 2
    assert plan.steps[1].input_value == "{{secret:password}}"
