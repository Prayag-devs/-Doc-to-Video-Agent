"""Unit tests for Module 3: PDF/DOCX/MD/TXT ingestion and StubPlanner/OpenAIPlanner."""

from __future__ import annotations

import io
import json
from typing import Any

import httpx2
import pytest
from docx import Document as DocxDocument

from app.agents.planner import OpenAIPlanner, StubPlanner, _postprocess_plan
from app.models.plan import AmbiguityFlag, PlanStep
from app.services.app_discovery import AppDiscoveryMap, DiscoveredRoute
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


@pytest.mark.asyncio
async def test_openai_planner_fallback_and_complex_whole_app_escalation() -> None:
    requested_models: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = str(body["model"])
        requested_models.append(model)
        if model == "gpt-6-luna":
            return httpx2.Response(400, json={"error": {"message": "unsupported for responses"}})

        if "chapters" in json.dumps(body.get("text", {})):
            payload: dict[str, Any] = {
                "doc_title": "Whole App Walkthrough",
                "requires_auth": False,
                "chapters": [
                    {
                        "chapter_id": "chap-dash",
                        "chapter_title": "Dashboard",
                        "route_url": "http://127.0.0.1:8000/dashboard",
                        "goal": "Review workspace",
                        "source_excerpt": "Open Dashboard",
                    },
                    {
                        "chapter_id": "chap-settings",
                        "chapter_title": "Settings",
                        "route_url": "http://127.0.0.1:8000/settings",
                        "goal": "Save display name",
                        "source_excerpt": "Add Acme at once",
                    },
                ],
                "notes": "Expanded whole app",
            }
        else:
            payload = {
                "doc_title": "Settings Flow",
                "requires_auth": False,
                "steps": [
                    {
                        "id": "s1",
                        "order": 1,
                        "title": "Fill Display Name at once",
                        "intent": "Add Acme Corp at once",
                        "target_description": "Display Name",
                        "action_hint": "fill",
                        "input_value": "Acme Corp",
                        "expected_outcome": "Display Name filled",
                        "critical": True,
                        "confirmed": True,
                        "input_mode": "fill_at_once",
                    }
                ],
                "ambiguities": [],
                "notes": None,
            }
        return httpx2.Response(
            200,
            json={
                "id": "resp_ok",
                "object": "response",
                "created_at": 1700000000,
                "model": model,
                "status": "completed",
                "output": [
                    {
                        "id": "msg_ok",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": json.dumps(payload), "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
            },
        )

    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    resp_client = OpenAIResponsesClient(api_key="sk-test-key", http_client=http_client)
    planner = OpenAIPlanner(
        resp_client,
        default_model="gpt-6-luna",
        basic_fallback_model="gpt-6.2-sol",
        complex_model="gpt-6.2-astra",
    )
    try:
        # 1. Basic task tries gpt-6-luna, gracefully falls back to gpt-6.2-sol if rejected
        basic_doc = parse_document(b"# Quick\n1. Click Save\n", "quick.md")
        basic_plan = await planner.build_plan(basic_doc, target_url="http://127.0.0.1:8000")
        assert requested_models == ["gpt-6-luna", "gpt-6.2-sol"]
        assert basic_plan.model_used == "gpt-6.2-sol"

        # 2. Whole-app mode with >3 routes escalates to gpt-6.2-astra hierarchical chunked planning
        requested_models.clear()
        app_map = AppDiscoveryMap(
            base_url="http://127.0.0.1:8000",
            routes=[
                DiscoveredRoute(url=f"http://127.0.0.1:8000/r{i}", path=f"/r{i}", title=f"Route {i}")
                for i in range(4)
            ],
            avg_load_ms=1800,
            overall_performance_tier="slow",
        )
        whole_plan = await planner.build_plan(
            basic_doc,
            target_url="http://127.0.0.1:8000",
            app_map=app_map,
            workflow_scope="whole_app",
        )
        assert all(m == "gpt-6.2-astra" for m in requested_models)
        assert whole_plan.model_used == "gpt-6.2-astra"
        assert whole_plan.workflow_scope == "whole_app"
        assert len(whole_plan.steps) == 2
        assert whole_plan.steps[0].chapter_id == "chap-dash"
        assert whole_plan.steps[1].input_mode == "fill_at_once"
    finally:
        await resp_client.aclose()


@pytest.mark.asyncio
async def test_stub_planner_detects_fill_at_once_chapters_and_whole_app_map() -> None:
    md = (
        "# App Tour\n"
        "## Dashboard\n"
        '1. Add "Acme Corp" into Project Name at once\n'
        "## Settings\n"
        '2. Click "Save Settings"\n'
    )
    doc = parse_document(md.encode("utf-8"), "tour.md")
    planner = StubPlanner()
    plan = await planner.build_plan(doc, target_url="http://127.0.0.1:8000")
    assert plan.steps[0].input_mode == "fill_at_once"
    assert plan.steps[0].chapter_title == "Dashboard"
    assert plan.steps[0].chapter_id == "chap-1"
    assert plan.steps[1].chapter_title == "Settings"
    assert plan.steps[1].chapter_id == "chap-2"

    empty_doc = parse_document(b"# Whole App\n", "whole.md")
    app_map = AppDiscoveryMap(
        base_url="http://127.0.0.1:8000",
        routes=[
            DiscoveredRoute(url="http://127.0.0.1:8000/dashboard", path="/dashboard", title="Dashboard", load_ms=2200, performance_tier="slow"),
            DiscoveredRoute(url="http://127.0.0.1:8000/settings", path="/settings", title="Settings", load_ms=120, performance_tier="fast"),
        ],
        avg_load_ms=1160,
        overall_performance_tier="slow",
    )
    whole_plan = await planner.build_plan(
        empty_doc,
        target_url="http://127.0.0.1:8000",
        app_map=app_map,
        workflow_scope="whole_app",
    )
    assert [s.action_hint for s in whole_plan.steps] == ["goto", "wait_for", "goto"]


@pytest.mark.asyncio
async def test_test_environment_missing_data_notification_and_prompt_refinement() -> None:
    steps = [
        PlanStep(
            id="step-1",
            order=1,
            title="Enter Contact Name",
            intent="Fill Contact Name",
            target_description="Contact Name",
            action_hint="fill",
            input_value="Sample entry",
            expected_outcome="Contact entered",
        ),
        PlanStep(
            id="step-2",
            order=2,
            title="Delete Customer",
            intent="Delete test customer",
            target_description="Delete Customer",
            action_hint="click",
            expected_outcome="Customer deleted",
        ),
    ]
    raw_ambs = [
        AmbiguityFlag(
            step_id="enter-contact-name",
            severity="blocking",
            message="The guide provides no contact person details and remaining tool values are not specified.",
            suggestion="Supply details before creating record.",
        )
    ]
    post_plan = _postprocess_plan(
        plan_id="plan-test-env",
        target_url="http://127.0.0.1:8000",
        doc_title="Customer Flow",
        requires_auth=False,
        steps=steps,
        ambiguities=raw_ambs,
        notes=None,
        model_used="gpt-6-luna",
        test_environment=True,
    )
    # Missing-data blocker is downgraded to warning in test_environment, while irreversible stays blocking.
    missing_flags = [a for a in post_plan.ambiguities if a.kind == "missing_data"]
    assert len(missing_flags) == 1
    assert missing_flags[0].severity == "warning"
    assert "step-1" in post_plan.missing_data_step_ids
    irrev_flags = [a for a in post_plan.ambiguities if a.kind == "irreversible"]
    assert irrev_flags and irrev_flags[0].severity == "blocking"

    planner = StubPlanner()
    with_test_data = await planner.refine_plan_with_prompt(
        plan=post_plan,
        prompt="",
        use_agent_test_data=True,
        test_environment=True,
    )
    assert with_test_data.test_data_applied is True
    assert with_test_data.missing_data_step_ids == []
    assert with_test_data.steps[0].input_value not in {None, "", "Sample entry"}
    assert all(a.kind != "missing_data" for a in with_test_data.ambiguities)

    prompted = await planner.refine_plan_with_prompt(
        plan=with_test_data,
        prompt='Set Contact Name to "Jane Test" and add click "Save Customer"',
        test_environment=True,
    )
    assert prompted.steps[0].input_value == "Jane Test"
    assert any("Save Customer" in s.target_description for s in prompted.steps)


@pytest.mark.asyncio
async def test_openai_hierarchical_plan_preserves_prompt_across_chapters_and_autofills_test_data() -> None:
    sent_prompts: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content.decode("utf-8"))
        sent_prompts.append(json.dumps(body))
        if "chapters" in json.dumps(body.get("text", {})):
            payload: dict[str, Any] = {
                "doc_title": "Long Flow",
                "requires_auth": True,
                "chapters": [
                    {"chapter_id": "c1", "chapter_title": "Login", "goal": "Sign in", "source_excerpt": "Login"},
                    {"chapter_id": "c2", "chapter_title": "Customer", "goal": "Add customer", "source_excerpt": "Add customer"},
                ],
                "notes": "Outline",
            }
        else:
            payload = {
                "doc_title": "Chapter",
                "requires_auth": True,
                "steps": [
                    {
                        "id": "s1",
                        "order": 1,
                        "title": "Enter Contact Email",
                        "intent": "Fill email",
                        "target_description": "Contact Email",
                        "action_hint": "fill",
                        "input_value": "",
                        "expected_outcome": "Email entered",
                        "critical": False,
                        "confirmed": False,
                    }
                ],
                "ambiguities": [],
                "notes": None,
            }
        return httpx2.Response(
            200,
            json={
                "id": "resp_h",
                "object": "response",
                "status": "completed",
                "output": [
                    {
                        "id": "msg_h",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": json.dumps(payload), "annotations": []}],
                    }
                ],
                "usage": {
                    "input_tokens": 50,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens": 30,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 80,
                },
            },
        )

    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    resp_client = OpenAIResponsesClient(api_key="sk-test-key", http_client=http_client)
    planner = OpenAIPlanner(
        resp_client,
        default_model="gpt-6-luna",
        basic_fallback_model="gpt-6.2-sol",
        complex_model="gpt-6.2-astra",
    )
    long_text = "# Long App\n## Chapter 1\n1. Log in\n## Chapter 2\n" + ("Step detail line.\n" * 400)
    doc = parse_document(long_text.encode("utf-8"), "long.md")
    try:
        plan = await planner.build_plan(
            doc,
            target_url="http://127.0.0.1:8000/login",
            agent_prompt="this is test environment, add test data for emails and all",
            test_environment=True,
        )
    finally:
        await resp_client.aclose()

    assert len(sent_prompts) == 3
    assert "add test data for emails and all" in sent_prompts[1]
    assert "add test data for emails and all" in sent_prompts[2]
    assert "ALREADY logged in from Chapter 1" in sent_prompts[2]
    assert plan.test_data_applied is True
    assert all(s.critical is True for s in plan.steps)
    assert all(s.input_value for s in plan.steps)


@pytest.mark.asyncio
async def test_replan_from_state_keeps_modal_ignores_login_and_preserves_suffix() -> None:
    captured_prompt = ""

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal captured_prompt
        body = json.loads(request.content.decode("utf-8"))
        captured_prompt = json.dumps(body)
        payload = {
            "doc_title": "Recovery",
            "requires_auth": False,
            "steps": [
                {
                    "id": "bad-login",
                    "order": 1,
                    "title": "Navigate to Login",
                    "intent": "Re-login",
                    "target_description": "http://127.0.0.1:8000/login",
                    "action_hint": "goto",
                    "expected_outcome": "Login page",
                    "critical": True,
                    "confirmed": False,
                },
                {
                    "id": "fix-save",
                    "order": 2,
                    "title": "Save Customer",
                    "intent": "Click Save button in modal",
                    "target_description": "Save Customer",
                    "action_hint": "click",
                    "expected_outcome": "Customer saved",
                    "critical": True,
                    "confirmed": True,
                },
            ],
            "ambiguities": [],
            "notes": None,
        }
        return httpx2.Response(
            200,
            json={
                "id": "resp_r",
                "object": "response",
                "status": "completed",
                "output": [
                    {
                        "id": "msg_r",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": json.dumps(payload), "annotations": []}],
                    }
                ],
                "usage": {
                    "input_tokens": 20,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens": 10,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 30,
                },
            },
        )

    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    resp_client = OpenAIResponsesClient(api_key="sk-test-key", http_client=http_client)
    planner = OpenAIPlanner(
        resp_client,
        default_model="gpt-6-luna",
        basic_fallback_model="gpt-6.2-sol",
        complex_model="gpt-6.2-astra",
    )
    from app.models.plan import Plan, PlanStep

    plan = Plan(
        id="p1",
        target_url="http://127.0.0.1:8000/login",
        steps=[
            PlanStep(
                id="step-16",
                order=16,
                title="Save Customer",
                intent="Save",
                target_description="Save Customer",
                action_hint="click",
                expected_outcome="Customer modal closes",
            ),
            PlanStep(
                id="step-17",
                order=17,
                title="Search Customer",
                intent="Search",
                target_description="Search",
                action_hint="fill",
                input_value="DNK-001",
                expected_outcome="Search displays customer",
            ),
            PlanStep(
                id="step-18",
                order=18,
                title="Open Tool Master",
                intent="Go Tools",
                target_description="Tools",
                action_hint="click",
                expected_outcome="Tool Master opens",
            ),
        ],
    )
    large_aria = ("- generic:\n" + ("  - row \"Row item\"\n" * 500)) + '- dialog "Add Customer":\n  - button "Save Customer"\n'
    try:
        adapted = await planner.replan_from_state(
            plan=plan,
            failed_step=plan.steps[0],
            current_url="http://127.0.0.1:8000/masters/customers",
            aria_snapshot=large_aria,
            error_reason="Modal button obscured",
            remaining_steps=plan.steps[1:],
        )
    finally:
        await resp_client.aclose()

    assert 'dialog \\"Add Customer\\"' in captured_prompt
    assert [s.id for s in adapted] == ["fix-save", "step-17", "step-18"]


@pytest.mark.asyncio
async def test_openai_responses_client_retries_without_reasoning_on_bad_request() -> None:
    seen_reasoning: list[object] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_reasoning.append(body.get("reasoning"))
        if "reasoning" in body:
            return httpx2.Response(
                400,
                json={"error": {"message": "Unsupported parameter: 'reasoning' is not supported with this model."}},
            )
        payload = {
            "doc_title": "Recovered Flow",
            "requires_auth": False,
            "steps": [],
            "ambiguities": [],
            "notes": None,
        }
        return httpx2.Response(
            200,
            json={
                "id": "resp_retry",
                "object": "response",
                "status": "completed",
                "output": [
                    {
                        "id": "msg_retry",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": json.dumps(payload), "annotations": []}],
                    }
                ],
                "usage": {
                    "input_tokens": 10,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens": 5,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 15,
                },
            },
        )

    from app.agents.planner import _PlannerOutputSchema

    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    resp_client = OpenAIResponsesClient(api_key="sk-test-key", http_client=http_client)
    try:
        parsed = await resp_client.parse_structured(
            model="gpt-6.2-sol",
            instructions="Return empty plan",
            input_items="Test",
            response_model=_PlannerOutputSchema,
        )
    finally:
        await resp_client.aclose()

    assert seen_reasoning == [{"effort": "low"}, None]
    assert parsed.doc_title == "Recovered Flow"


@pytest.mark.asyncio
async def test_replan_from_state_filters_assert_steps_and_avoids_verify_loops() -> None:
    def handler(_request: httpx2.Request) -> httpx2.Response:
        payload = {
            "doc_title": "Customer Flow",
            "requires_auth": False,
            "steps": [
                {
                    "id": "verify-only",
                    "order": 1,
                    "title": "Verify the Draft Without Editing",
                    "intent": "Verify without mutating",
                    "target_description": "Add Customer dialog",
                    "action_hint": "assert",
                    "expected_outcome": "Draft verified",
                    "critical": True,
                }
            ],
            "ambiguities": [],
            "notes": None,
        }
        return httpx2.Response(
            200,
            json={
                "id": "resp_assert_only",
                "object": "response",
                "status": "completed",
                "output": [
                    {
                        "id": "msg_assert_only",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": json.dumps(payload), "annotations": []}],
                    }
                ],
                "usage": {
                    "input_tokens": 10,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens": 5,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 15,
                },
            },
        )

    from app.models.plan import Plan, PlanStep

    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    resp_client = OpenAIResponsesClient(api_key="sk-test-key", http_client=http_client)
    planner = OpenAIPlanner(
        resp_client,
        default_model="gpt-6-luna",
        basic_fallback_model="gpt-6.2-sol",
        complex_model="gpt-6.2-sol",
    )
    plan = Plan(
        id="plan-assert-loop",
        target_url="http://127.0.0.1:8000/masters/customers",
        steps=[
            PlanStep(
                id="adapt-3-1",
                order=1,
                title="Close the Supplier Picker",
                intent="Close picker",
                target_description="Add Customer heading",
                action_hint="click",
                expected_outcome="Picker closed",
            ),
            PlanStep(
                id="step-23",
                order=2,
                title="Save Customer",
                intent="Save the new customer",
                target_description="Save Customer button",
                action_hint="click",
                expected_outcome="Customer saved",
            ),
        ],
    )
    try:
        adapted = await planner.replan_from_state(
            plan=plan,
            failed_step=plan.steps[0],
            current_url="http://127.0.0.1:8000/masters/customers",
            aria_snapshot='- dialog "Add Customer":\n  - button "Save Customer"\n',
            error_reason="Verification failed",
            remaining_steps=plan.steps[1:],
        )
    finally:
        await resp_client.aclose()

    assert [s.id for s in adapted] == ["step-23"]


@pytest.mark.asyncio
async def test_no_hardcoded_static_test_data_and_openai_handles_autofill() -> None:
    from datetime import UTC, datetime

    from app.agents.planner import _generate_test_value_for_step, scan_plan_issues
    from app.models.plan import Plan, PlanStep

    forbidden_literals = {
        "Standard",
        "Germany",
        "Active",
        "Default",
        "test.user@example.com",
        "+1-555-0142",
        "Alex Morgan",
        "Test Supplier Ltd",
        "Test Auto Corp",
        "TEST-001",
        "2026-12-07",
        "Sample entry",
    }

    select_step = PlanStep(
        id="s-sel",
        order=1,
        title="Select Country",
        intent="Choose country from dropdown",
        target_description="Country",
        action_hint="select",
        expected_outcome="Country chosen",
    )
    assert _generate_test_value_for_step(select_step, "https://acme-app.example.org") == "random"

    field_steps = [
        PlanStep(
            id=f"s-{i}",
            order=i + 1,
            title=title,
            intent=title,
            target_description=target,
            action_hint="fill",
            expected_outcome=f"{target} filled",
        )
        for i, (title, target) in enumerate(
            [
                ("Enter Email", "Contact Email"),
                ("Enter Phone", "Mobile Number"),
                ("Enter Contact", "Contact Person"),
                ("Enter Supplier", "Supplier Name"),
                ("Enter Customer", "Customer Name"),
                ("Enter Tool Code", "Tool SKU"),
                ("Enter Date", "Start Date"),
                ("Enter Price", "Unit Price"),
            ]
        )
    ]
    generated = [_generate_test_value_for_step(s, "https://portal.optimo-demo.org") for s in field_steps]
    for val in generated:
        assert val not in forbidden_literals
        assert val.strip() != ""
    assert generated[0].endswith("@portal.optimo-demo.org")
    assert generated[6] == datetime.now(UTC).date().isoformat()
    assert generated[7].isdigit()

    # OpenAIPlanner uses the LLM even when use_agent_test_data=True with empty prompt
    llm_calls = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal llm_calls
        llm_calls += 1
        del request
        payload = {
            "doc_title": "Customer Form",
            "requires_auth": False,
            "steps": [
                {
                    "id": "step-1",
                    "order": 1,
                    "title": "Select Country",
                    "intent": "Choose country",
                    "target_description": "Country dropdown",
                    "action_hint": "select",
                    "input_value": "random",
                    "expected_outcome": "Country selected",
                    "critical": True,
                    "confirmed": True,
                },
                {
                    "id": "step-2",
                    "order": 2,
                    "title": "Enter Company",
                    "intent": "Fill company",
                    "target_description": "Company Name",
                    "action_hint": "fill",
                    "input_value": "Vertex Precision Industries",
                    "expected_outcome": "Company entered",
                    "critical": True,
                    "confirmed": True,
                },
            ],
            "ambiguities": [],
            "notes": "AI-generated contextual values",
        }
        return httpx2.Response(
            200,
            json={
                "id": "resp_ai_td",
                "object": "response",
                "status": "completed",
                "output": [
                    {
                        "id": "msg_ai_td",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": json.dumps(payload), "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            },
        )

    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    resp_client = OpenAIResponsesClient(api_key="sk-test-key", http_client=http_client)
    planner = OpenAIPlanner(resp_client)
    raw_plan = Plan(
        id="plan-llm-td",
        target_url="https://portal.optimo-demo.org/customers",
        steps=[select_step, field_steps[4].model_copy(update={"id": "step-2", "order": 2})],
    )
    try:
        updated = await planner.refine_plan_with_prompt(
            plan=raw_plan,
            prompt="",
            use_agent_test_data=True,
            test_environment=True,
        )
    finally:
        await resp_client.aclose()

    assert llm_calls == 1
    assert updated.steps[0].input_value == "random"
    assert updated.steps[1].input_value == "Vertex Precision Industries"

    # Resolve + rescan lifecycle clears fixable errors and keeps unconfirmed destructive blockers
    dirty_plan = Plan(
        id="plan-dirty",
        target_url="https://portal.optimo-demo.org",
        steps=[
            PlanStep(
                id="step-1",
                order=1,
                title="Open Customers",
                intent="Click Customers link",
                target_description="Customers",
                action_hint="goto",
                expected_outcome="Customers page",
            ),
            PlanStep(
                id="step-2",
                order=2,
                title="Enter Customer Email",
                intent="Fill email",
                target_description="button",
                action_hint="fill",
                expected_outcome="Email filled",
            ),
            PlanStep(
                id="step-3",
                order=3,
                title="Delete Old Record",
                intent="Delete record",
                target_description="Delete",
                action_hint="click",
                expected_outcome="Deleted",
                confirmed=False,
            ),
        ],
    )
    scanned_before = scan_plan_issues(dirty_plan, fresh_scan=True)
    assert len(scanned_before.ambiguities) >= 3

    stub = StubPlanner()
    resolved = await stub.resolve_plan_issues(plan=scanned_before, test_environment=True)
    rescanned = await stub.scan_plan(plan=resolved, test_environment=True)
    assert rescanned.steps[0].action_hint == "click"
    assert rescanned.steps[1].input_value not in {None, ""}
    assert rescanned.steps[1].target_description != "button"
    # Unconfirmed destructive step still triggers blocking warning on rescan
    assert any(a.kind == "irreversible" and a.severity == "blocking" for a in rescanned.ambiguities)
    # Confirming the destructive step makes rescan report zero warnings
    confirmed_plan = rescanned.model_copy(
        update={"steps": [s.model_copy(update={"confirmed": True}) for s in rescanned.steps]}
    )
    clean_scan = await stub.scan_plan(plan=confirmed_plan, test_environment=True)
    assert clean_scan.ambiguities == []
    assert clean_scan.missing_data_step_ids == []


@pytest.mark.asyncio
async def test_hierarchical_plan_keeps_late_doc_content_and_replan_keeps_more_than_four_steps() -> None:
    sent_bodies: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content.decode("utf-8"))
        sent_bodies.append(json.dumps(body))
        if "chapters" in json.dumps(body.get("text", {})):
            payload: dict[str, Any] = {
                "doc_title": "Full App Guide",
                "requires_auth": False,
                "chapters": [
                    {
                        "chapter_id": "c1",
                        "chapter_title": "Late Customer Form",
                        "goal": "Fill Customer and Save",
                        "source_excerpt": "Short outline summary",
                    }
                ],
                "notes": None,
            }
        else:
            payload = {
                "doc_title": "Chapter Recovery",
                "requires_auth": False,
                "steps": [
                    {
                        "id": f"r-{i}",
                        "order": i,
                        "title": title,
                        "intent": title,
                        "target_description": title,
                        "action_hint": "click" if i == 6 else "fill",
                        "input_value": None if i == 6 else f"val-{i}",
                        "expected_outcome": f"{title} done",
                        "critical": True,
                        "confirmed": True,
                    }
                    for i, title in enumerate(
                        [
                            "Enter Customer Name",
                            "Enter Location",
                            "Enter Contact Person",
                            "Enter Contact Number",
                            "Enter Email",
                            "Save Customer",
                        ],
                        start=1,
                    )
                ],
                "ambiguities": [],
                "notes": None,
            }
        return httpx2.Response(
            200,
            json={
                "id": "resp_h2",
                "object": "response",
                "status": "completed",
                "output": [
                    {
                        "id": "msg_h2",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": json.dumps(payload), "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
            },
        )

    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    resp_client = OpenAIResponsesClient(api_key="sk-test-key", http_client=http_client)
    planner = OpenAIPlanner(
        resp_client,
        default_model="gpt-6.2-sol",
        basic_fallback_model="gpt-6-luna",
        complex_model="gpt-6.2-sol",
    )
    doc_text = (
        "# App Guide\n## Intro\n1. Open App\n"
        + ("Filler detail line for testing chunk length.\n" * 350)
        + "\n## Late Customer Form\n- Type UniqueLateFieldMarker into Contact Person\n- Click Save Customer\n"
    )
    assert len(doc_text) > 15000
    doc = parse_document(doc_text.encode("utf-8"), "large.md")
    try:
        built = await planner.build_plan(doc, target_url="https://example.org")
        assert "UniqueLateFieldMarker" in sent_bodies[0]
        assert "UniqueLateFieldMarker" in sent_bodies[1]
        assert len(built.steps) == 6
        assert built.steps[-1].title == "Save Customer"

        adapted = await planner.replan_from_state(
            plan=built,
            failed_step=built.steps[-1],
            current_url="https://example.org/customers",
            aria_snapshot='- dialog "Add Customer":\n  - textbox "Customer Name"\n  - button "Save Customer"',
            error_reason="Validation: Customer name is required | Contact person is required",
            remaining_steps=[
                PlanStep(
                    id="step-search",
                    order=7,
                    title="Find Saved Customer",
                    intent="Search customer",
                    target_description="Search",
                    action_hint="fill",
                    input_value="Acme",
                    expected_outcome="Found",
                )
            ],
        )
        # All 6 recovery steps (5 fills + Save Customer) are preserved without [:4] chopping Save off!
        assert any(s.title == "Save Customer" for s in adapted[:-1])
        assert adapted[-1].id == "step-search"
    finally:
        await resp_client.aclose()


@pytest.mark.asyncio
async def test_resolve_plan_issues_preserves_all_steps_when_llm_returns_single_step() -> None:
    def handler(_request: httpx2.Request) -> httpx2.Response:
        # Simulate LLM returning ONLY the single focused step-10 instead of all 10 steps
        payload = {
            "doc_title": "Optimo360 Workflow",
            "requires_auth": True,
            "steps": [
                {
                    "id": "step-10",
                    "order": 1,
                    "title": "Save New Customer",
                    "intent": "Click Save button cleanly",
                    "target_description": "Save",
                    "action_hint": "click",
                    "input_value": None,
                    "expected_outcome": "Modal closes",
                    "critical": True,
                    "confirmed": True,
                }
            ],
            "ambiguities": [],
            "notes": "Replaced only step-10",
        }
        return httpx2.Response(
            200,
            json={
                "id": "resp_single_slice",
                "object": "response",
                "status": "completed",
                "output": [
                    {
                        "id": "msg_single_slice",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": json.dumps(payload), "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            },
        )

    from app.models.plan import Plan, PlanStep

    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    resp_client = OpenAIResponsesClient(api_key="sk-test-key", http_client=http_client)
    planner = OpenAIPlanner(resp_client)

    steps = [
        PlanStep(
            id=f"step-{i}",
            order=i,
            title=f"Step {i}" if i != 1 else "Open Login",
            intent=f"Intent {i}",
            target_description=f"Target {i}",
            action_hint="goto" if i == 1 else "click",
            input_value="https://example.org/login" if i == 1 else None,
            expected_outcome=f"Done {i}",
            confirmed=i != 10,
        )
        for i in range(1, 13)
    ]
    full_plan = Plan(
        id="plan-full-12",
        target_url="https://example.org/login",
        requires_auth=True,
        steps=steps,
        ambiguities=[
            AmbiguityFlag(
                step_id="step-10",
                severity="blocking",
                kind="general",
                message="Confirm Save step",
            )
        ],
    )
    try:
        fixed_focused = await planner.resolve_plan_issues(
            plan=full_plan,
            step_id="step-10",
            issue_message="Confirm Save step",
            test_environment=True,
        )
        # All 12 steps preserved (login step-1 through step-12), only step-10 patched!
        assert len(fixed_focused.steps) == 12
        assert fixed_focused.steps[0].id == "step-1"
        assert fixed_focused.steps[0].action_hint == "goto"
        assert fixed_focused.steps[9].title == "Save New Customer"
        assert fixed_focused.steps[9].confirmed is True
        assert fixed_focused.steps[-1].id == "step-12"

        # Even without step_id, returning a 1-step subset preserves all 12 steps
        fixed_global = await planner.resolve_plan_issues(
            plan=full_plan,
            test_environment=True,
        )
        assert len(fixed_global.steps) == 12
        assert fixed_global.steps[0].id == "step-1"
        assert fixed_global.steps[9].title == "Save New Customer"
    finally:
        await resp_client.aclose()

