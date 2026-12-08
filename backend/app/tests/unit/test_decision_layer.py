"""Contract and unit tests for Module 2: JevClient, OpenAIDecisionsClient, and StubDecisionClient."""

from __future__ import annotations

import io
import json
from typing import Any

import httpx
import httpx2
import pytest
from PIL import Image as PILImage

from app.models.decisions import (
    BoxQuestion,
    BoxResult,
    ChoiceQuestion,
    ChoiceResult,
    NoulQuestion,
    NoulResult,
    RefusalResult,
)
from app.services.decision_client import ImageValidationError, StubDecisionClient, validate_decision_image
from app.services.jev_client import DANGER_ZONE_IMAGES_HEADER, JevClient
from app.services.openai_client import OpenAIDecisionsClient


def _make_image_bytes(fmt: str = "PNG", size: tuple[int, int] = (320, 320)) -> bytes:
    buf = io.BytesIO()
    PILImage.new("RGB", size, color=(30, 80, 160)).save(buf, format=fmt)
    return buf.getvalue()


def test_image_validation_enforces_format_and_dimensions() -> None:
    png_ok = validate_decision_image("screen", _make_image_bytes("PNG", (256, 256)))
    assert png_ok.content_type == "image/png"
    assert png_ok.width == 256

    jpg_ok = validate_decision_image("screen_jpg", _make_image_bytes("JPEG", (300, 260)))
    assert jpg_ok.content_type == "image/jpeg"

    with pytest.raises(ImageValidationError, match="unsupported format"):
        validate_decision_image("bad_gif", _make_image_bytes("GIF", (300, 300)))

    with pytest.raises(ImageValidationError, match="below minimum"):
        validate_decision_image("too_small", _make_image_bytes("PNG", (255, 300)))


@pytest.mark.asyncio
async def test_jev_client_sdk_sends_danger_zone_header_and_multipart_images() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.append(
            {
                "path": request.url.path,
                "headers": {k.lower(): v for k, v in request.headers.items()},
                "content_type": request.headers.get("content-type", ""),
                "body": request.content,
            }
        )
        return httpx2.Response(
            200,
            json={
                "model": "jev-1.14.0",
                "usage": {"input_tokens": 110, "output_tokens": 8},
                "answers": {
                    "action": {
                        "type": "choice",
                        "choice": "click",
                        "confidence": 0.92,
                        "probabilities": {"click": 0.92, "fill": 0.08},
                    },
                    "present": {"type": "noul", "noul": 0.89},
                    "target_box": {
                        "type": "box",
                        "box": {"top": 0.1, "bottom": 0.25, "left": 0.3, "right": 0.6},
                        "confidence": 0.84,
                    },
                },
            },
        )

    sdk_http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    client = JevClient(api_key="ts_test_key", model="jev-1.14.0", sdk_http_client=sdk_http)
    img = validate_decision_image("viewport", _make_image_bytes("PNG", (320, 320)))

    try:
        result = await client.decide(
            state={"snapshot": "- button \"Save\" [ref=e2]", "screen": "viewport"},
            questions={
                "action": ChoiceQuestion(
                    instructions="Pick action",
                    criteria={"click": "Click button", "fill": "Type text"},
                ),
                "present": NoulQuestion(instructions="Is Save visible in viewport?"),
                "target_box": BoxQuestion(instructions="Locate Save button in viewport", image_name="viewport"),
            },
            images=[img, img],  # duplicate image reference must only be sent once
        )
    finally:
        await client.aclose()

    assert len(captured) == 1
    req = captured[0]
    assert req["path"] == "/v1/systemone"
    assert req["headers"].get(DANGER_ZONE_IMAGES_HEADER.lower()) == "true"
    assert "multipart/form-data" in req["content_type"]
    assert req["body"].count(b'Content-Disposition: form-data; name="asset-0"') == 1
    assert b'name="asset-1"' not in req["body"]
    assert result.provider == "jev"
    assert isinstance(result.answers["action"], ChoiceResult)
    assert result.answers["action"].choice == "click"
    assert isinstance(result.answers["present"], NoulResult)
    assert result.answers["present"].noul == pytest.approx(0.89)
    assert isinstance(result.answers["target_box"], BoxResult)
    assert result.answers["target_box"].box.top == pytest.approx(0.1)


@pytest.mark.asyncio
async def test_jev_client_httpx_fallback_contract() -> None:
    seen_headers: dict[str, str] = {}
    seen_multipart = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_headers, seen_multipart
        seen_headers = {k.lower(): v for k, v in request.headers.items()}
        seen_multipart = "multipart/form-data" in request.headers.get("content-type", "")
        return httpx.Response(
            200,
            json={
                "model": "jev-1.14.0",
                "usage": {"input_tokens": 90, "output_tokens": 4},
                "answers": {
                    "present": {"type": "noul", "noul": 0.85},
                    "rescue": {
                        "type": "box",
                        "box": {"top": 0.2, "bottom": 0.4, "left": 0.1, "right": 0.5},
                        "confidence": 0.77,
                    },
                },
            },
        )

    async_client = httpx.AsyncClient(
        base_url="https://api.typesafe.ai",
        transport=httpx.MockTransport(handler),
    )
    client = JevClient(
        api_key="ts_test_key",
        prefer_httpx_fallback=True,
        fallback_http_client=async_client,
    )
    img = validate_decision_image("page_shot", _make_image_bytes("PNG", (300, 300)))
    try:
        res = await client.decide(
            state={"note": "Find button in page_shot"},
            questions={
                "present": NoulQuestion(instructions="Is button present?"),
                "rescue": BoxQuestion(instructions="Locate button", image_name="page_shot"),
            },
            images=[img],
        )
    finally:
        await async_client.aclose()
        await client.aclose()

    assert seen_multipart is True
    assert seen_headers.get(DANGER_ZONE_IMAGES_HEADER.lower()) == "true"
    assert res.raw_metadata["transport"] == "httpx_fallback"
    assert isinstance(res.answers["rescue"], BoxResult)
    assert res.answers["rescue"].box.left == pytest.approx(0.1)


@pytest.mark.asyncio
async def test_openai_decisions_adapter_contract() -> None:
    posted_payloads: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content.decode("utf-8"))
        posted_payloads.append(body)
        return httpx2.Response(
            200,
            json={
                "model": "gpt-6-luna",
                "usage": {
                    "input_tokens": 50,
                    "input_tokens_details": {"cache_write_tokens": 0, "cached_tokens": 0},
                    "output_tokens": 5,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 55,
                },
                "answers": [
                    {
                        "type": "choice",
                        "name": "action",
                        "choice": "fill",
                        "confidence": 0.88,
                        "probabilities": [
                            {"value": "click", "probability": 0.12},
                            {"value": "fill", "probability": 0.88},
                        ],
                    },
                    {"type": "predicate", "name": "present", "probability": 0.93},
                ],
            },
        )

    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    client = OpenAIDecisionsClient(api_key="sk-test-openai", http_client=http_client)
    try:
        res = await client.decide(
            state={"aria_snapshot": "- textbox \"Email\" [ref=e2]"},
            questions={
                "action": ChoiceQuestion(
                    instructions="Pick next action",
                    criteria={"click": "Click element", "fill": "Type into input"},
                ),
                "present": NoulQuestion(instructions="Is Email textbox present?"),
                "box_unsupported": BoxQuestion(instructions="Locate Email textbox"),
            },
        )
    finally:
        await client.aclose()

    assert len(posted_payloads) == 1
    assert posted_payloads[0]["model"] == "gpt-6-luna"
    assert isinstance(res.answers["action"], ChoiceResult)
    assert res.answers["action"].choice == "fill"
    assert isinstance(res.answers["present"], NoulResult)
    assert res.answers["present"].noul == pytest.approx(0.93)
    assert isinstance(res.answers["box_unsupported"], RefusalResult)


@pytest.mark.asyncio
async def test_stub_decision_client_selects_expected_ref_and_popup() -> None:
    stub = StubDecisionClient()
    snapshot = (
        '- dialog "Cookie Banner" [ref=e1]:\n'
        '  - button "Accept All" [ref=e2]\n'
        '- textbox "Email" [ref=e3]\n'
        '- button "Sign In" [ref=e4]\n'
    )
    res = await stub.decide(
        state={
            "aria_snapshot": snapshot,
            "target_description": "Email textbox",
            "action_hint": "fill",
            "expected_outcome": "Email entered",
        },
        questions={
            "action": ChoiceQuestion(instructions="Next action", criteria={"click": None, "fill": None}),
            "ref": ChoiceQuestion(
                instructions="Element ref",
                criteria={"e2": 'button "Accept All"', "e3": 'textbox "Email"', "e4": 'button "Sign In"'},
            ),
            "popup_present": NoulQuestion(instructions="Is a popup or cookie banner blocking the page?"),
            "target_present": NoulQuestion(instructions="Is the target element present?"),
        },
    )
    assert isinstance(res.answers["action"], ChoiceResult)
    assert res.answers["action"].choice == "fill"
    assert isinstance(res.answers["ref"], ChoiceResult)
    assert res.answers["ref"].choice == "e3"
    assert isinstance(res.answers["popup_present"], NoulResult)
    assert res.answers["popup_present"].noul >= 0.70
    assert isinstance(res.answers["target_present"], NoulResult)
    assert res.answers["target_present"].noul >= 0.70


@pytest.mark.asyncio
async def test_jev_client_scales_oversized_1080p_image_before_sending() -> None:
    sent_sizes: list[tuple[int, int]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        raw = request.content
        png_idx = raw.find(b"\x89PNG\r\n\x1a\n")
        assert png_idx != -1
        png_end = raw.find(b"\r\n--", png_idx)
        png_slice = raw[png_idx:png_end] if png_end != -1 else raw[png_idx:]
        with PILImage.open(io.BytesIO(png_slice)) as im:
            sent_sizes.append(im.size)
        return httpx2.Response(
            200,
            json={
                "model": "jev-1.14.0",
                "usage": {"input_tokens": 50, "output_tokens": 5},
                "answers": {
                    "rescue": {
                        "type": "box",
                        "box": {"top": 0.1, "bottom": 0.2, "left": 0.1, "right": 0.2},
                        "confidence": 0.9,
                    }
                },
            },
        )

    sdk_http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    client = JevClient(api_key="ts_test_key", model="jev-1.14.0", sdk_http_client=sdk_http)
    img_1080p = validate_decision_image("viewport", _make_image_bytes("PNG", (1920, 1080)))
    try:
        res = await client.decide(
            state={"image": "viewport"},
            questions={"rescue": BoxQuestion(instructions="Find Login", image_name="viewport")},
            images=[img_1080p],
        )
    finally:
        await client.aclose()

    assert sent_sizes == [(1280, 720)]
    assert isinstance(res.answers["rescue"], BoxResult)
