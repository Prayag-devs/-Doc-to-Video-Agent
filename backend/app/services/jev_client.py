"""TypeSafe Jev decision client (typesafe-sdk first, httpx multipart fallback)."""

from __future__ import annotations

import io
import json
import time
from collections.abc import Mapping, Sequence
from typing import Any

import httpx
import httpx2
from PIL import Image as PILImage
from typesafe_sdk import AsyncTypeSafeClient, Box, Choice, Image, Noul, NoulCriteria, Score, SystemOneResponse
from typesafe_sdk._core.errors import TypeSafeError

from app.core.logging import get_logger
from app.models.decisions import (
    BatchDecisionResponse,
    BoxCoords,
    BoxQuestion,
    BoxResult,
    ChoiceQuestion,
    ChoiceResult,
    DecisionImage,
    DecisionQuestion,
    DecisionResult,
    NoulQuestion,
    NoulResult,
    ScoreQuestion,
    ScoreResult,
)
from app.services.decision_client import DecisionClient, ensure_unique_images, validate_decision_image

DANGER_ZONE_IMAGES_HEADER = "TypeSafe-Danger-Zone-Images"
DANGER_ZONE_LONG_CONTEXT_HEADER = "TypeSafe-Danger-Zone-Long-Context"
TYPESAFE_MIN_IMAGE_DIM = 300
TYPESAFE_MAX_IMAGE_DIM = 1280
logger = get_logger("jev_client")


class JevClient(DecisionClient):
    """DecisionClient backed by TypeSafe Jev (`jev-1.14.0`).

    Uses `typesafe_sdk.AsyncTypeSafeClient` by default and supports an explicit `httpx`
    multipart fallback for environments or custom transports where direct HTTP is needed.
    """

    provider_name = "jev"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.typesafe.ai",
        model: str = "jev-1.14.0",
        prefer_httpx_fallback: bool = False,
        sdk_http_client: httpx2.AsyncClient | None = None,
        fallback_http_client: httpx.AsyncClient | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.model_name = model
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._prefer_httpx_fallback = prefer_httpx_fallback
        self._timeout_seconds = timeout_seconds
        self._sdk_client = AsyncTypeSafeClient(
            api_key=api_key,
            base_url=self._base_url,
            model=model,
            http_client=sdk_http_client,
            timeout=timeout_seconds,
        )
        self._owns_httpx = fallback_http_client is None
        self._httpx_client = fallback_http_client or httpx.AsyncClient(
            base_url=self._base_url,
            timeout=timeout_seconds,
        )

    async def aclose(self) -> None:
        await self._sdk_client.aclose()
        if self._owns_httpx:
            await self._httpx_client.aclose()

    async def decide(
        self,
        state: str | dict[str, Any] | list[Any],
        questions: Mapping[str, DecisionQuestion],
        *,
        images: Sequence[DecisionImage] = (),
    ) -> BatchDecisionResponse:
        if not questions:
            raise ValueError("At least one question is required.")

        validated_images = _normalize_images_for_typesafe(
            [validate_decision_image(img.name, img.data) for img in ensure_unique_images(images)]
        )
        needs_image_header = bool(validated_images) or any(
            isinstance(q, BoxQuestion) for q in questions.values()
        )

        started = time.perf_counter()
        if self._prefer_httpx_fallback:
            return await self._decide_via_httpx(
                state, questions, validated_images, needs_image_header, started
            )

        try:
            return await self._decide_via_sdk(
                state, questions, validated_images, needs_image_header, started
            )
        except TypeSafeError as exc:
            if needs_image_header:
                logger.warning("typesafe-sdk failed on image/box request; using httpx fallback: %s", exc)
                return await self._decide_via_httpx(
                    state, questions, validated_images, needs_image_header, started
                )
            raise

    async def _decide_via_sdk(
        self,
        state: str | dict[str, Any] | list[Any],
        questions: Mapping[str, DecisionQuestion],
        images: list[DecisionImage],
        needs_image_header: bool,
        started: float,
    ) -> BatchDecisionResponse:
        sdk_questions: dict[str, Any] = {}
        for name, q in questions.items():
            if isinstance(q, ChoiceQuestion):
                sdk_questions[name] = Choice(instructions=q.instructions, criteria=q.criteria)
            elif isinstance(q, NoulQuestion):
                criteria: NoulCriteria | None = None
                if q.true_description is not None or q.false_description is not None:
                    criteria = {"true": q.true_description, "false": q.false_description}
                sdk_questions[name] = Noul(instructions=q.instructions, criteria=criteria)
            elif isinstance(q, BoxQuestion):
                instr = q.instructions
                if q.image_name and q.image_name not in instr:
                    instr = f"{instr} (image: {q.image_name})"
                sdk_questions[name] = Box(instructions=instr)
            elif isinstance(q, ScoreQuestion):
                sdk_questions[name] = Score(instructions=q.instructions, criteria=q.criteria)

        assets = {img.name: Image(img.data) for img in images} if images else None
        extra_headers: dict[str, str] = {}
        if needs_image_header:
            extra_headers[DANGER_ZONE_IMAGES_HEADER] = "true"
        if len(json.dumps(state, default=str)) > 20_000:
            extra_headers[DANGER_ZONE_LONG_CONTEXT_HEADER] = "true"

        response: SystemOneResponse = await self._sdk_client.system_one(
            state=state,
            questions=sdk_questions,
            model=self.model_name,
            assets=assets,
            extra_headers=extra_headers or None,
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        answers = _map_system_one_answers(response.model_dump(mode="python").get("answers", {}))
        return BatchDecisionResponse(
            provider=self.provider_name,
            model=response.model,
            answers=answers,
            latency_ms=latency_ms,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )

    async def _decide_via_httpx(
        self,
        state: str | dict[str, Any] | list[Any],
        questions: Mapping[str, DecisionQuestion],
        images: list[DecisionImage],
        needs_image_header: bool,
        started: float,
    ) -> BatchDecisionResponse:
        headers: dict[str, str] = {"Authorization": f"Bearer {self._api_key}"}
        if needs_image_header:
            headers[DANGER_ZONE_IMAGES_HEADER] = "true"
        if len(json.dumps(state, default=str)) > 20_000:
            headers[DANGER_ZONE_LONG_CONTEXT_HEADER] = "true"

        wire_questions = {name: _question_to_wire(q) for name, q in questions.items()}
        body: dict[str, Any] = {
            "model": self.model_name,
            "state": state,
            "questions": wire_questions,
        }

        if images:
            assets_meta: dict[str, dict[str, str]] = {}
            files: list[tuple[str, tuple[str, bytes, str]]] = []
            for idx, img in enumerate(images):
                part_name = f"asset-{idx}"
                assets_meta[img.name] = {"type": "image", "part": part_name}
                ext = "png" if img.content_type == "image/png" else "jpg"
                files.append((part_name, (f"{img.name}.{ext}", img.data, img.content_type)))
            body["assets"] = assets_meta
            files.insert(0, ("request", ("request.json", json.dumps(body).encode("utf-8"), "application/json")))
            resp = await self._httpx_client.post("/v1/systemone", headers=headers, files=files)
        else:
            resp = await self._httpx_client.post("/v1/systemone", headers=headers, json=body)

        if resp.is_error:
            logger.warning("TypeSafe httpx request failed (%s): %s", resp.status_code, resp.text[:300])
        resp.raise_for_status()
        payload = resp.json()
        latency_ms = (time.perf_counter() - started) * 1000.0
        usage = payload.get("usage", {})
        return BatchDecisionResponse(
            provider=self.provider_name,
            model=str(payload.get("model", self.model_name)),
            answers=_map_system_one_answers(payload.get("answers", {})),
            latency_ms=latency_ms,
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            raw_metadata={"transport": "httpx_fallback"},
        )


def _normalize_images_for_typesafe(images: list[DecisionImage]) -> list[DecisionImage]:
    """Scale oversized (>1280px) or tiny (<300px) screenshots to TypeSafe /v1/systemone limits."""
    normalized: list[DecisionImage] = []
    for img in images:
        w, h = img.width, img.height
        if TYPESAFE_MIN_IMAGE_DIM <= w <= TYPESAFE_MAX_IMAGE_DIM and TYPESAFE_MIN_IMAGE_DIM <= h <= TYPESAFE_MAX_IMAGE_DIM:
            normalized.append(img)
            continue

        scale = 1.0
        if max(w, h) > TYPESAFE_MAX_IMAGE_DIM:
            scale = TYPESAFE_MAX_IMAGE_DIM / max(w, h)
        elif min(w, h) < TYPESAFE_MIN_IMAGE_DIM:
            scale = TYPESAFE_MIN_IMAGE_DIM / min(w, h)
            if max(w * scale, h * scale) > TYPESAFE_MAX_IMAGE_DIM:
                scale = TYPESAFE_MAX_IMAGE_DIM / max(w, h)

        new_w = max(TYPESAFE_MIN_IMAGE_DIM, min(TYPESAFE_MAX_IMAGE_DIM, round(w * scale)))
        new_h = max(TYPESAFE_MIN_IMAGE_DIM, min(TYPESAFE_MAX_IMAGE_DIM, round(h * scale)))

        with PILImage.open(io.BytesIO(img.data)) as pil_img:
            resized = pil_img.resize((new_w, new_h), PILImage.Resampling.LANCZOS)
            out = io.BytesIO()
            fmt = "PNG" if img.content_type == "image/png" else "JPEG"
            resized.save(out, format=fmt)

        normalized.append(
            DecisionImage(
                name=img.name,
                data=out.getvalue(),
                content_type=img.content_type,
                width=new_w,
                height=new_h,
            )
        )
    return normalized


def _question_to_wire(q: DecisionQuestion) -> dict[str, Any]:
    if isinstance(q, ChoiceQuestion):
        return {"type": "choice", "instructions": q.instructions, "criteria": q.criteria}
    if isinstance(q, NoulQuestion):
        wire: dict[str, Any] = {"type": "noul", "instructions": q.instructions}
        if q.true_description is not None or q.false_description is not None:
            wire["criteria"] = {"true": q.true_description, "false": q.false_description}
        return wire
    if isinstance(q, BoxQuestion):
        instr = q.instructions
        if q.image_name and q.image_name not in instr:
            instr = f"{instr} (image: {q.image_name})"
        return {"type": "box", "instructions": instr}
    return {"type": "score", "instructions": q.instructions, "criteria": q.criteria}


def _map_system_one_answers(raw_answers: Mapping[str, Any]) -> dict[str, DecisionResult]:
    mapped: dict[str, DecisionResult] = {}
    for name, raw in raw_answers.items():
        atype = raw.get("type")
        if atype == "choice":
            mapped[name] = ChoiceResult(
                choice=str(raw["choice"]),
                confidence=float(raw["confidence"]),
                probabilities={str(k): float(v) for k, v in raw.get("probabilities", {}).items()},
            )
        elif atype == "noul":
            mapped[name] = NoulResult(noul=float(raw["noul"]))
        elif atype == "box":
            coords = raw["box"]
            mapped[name] = BoxResult(
                box=BoxCoords(
                    top=float(coords["top"]),
                    bottom=float(coords["bottom"]),
                    left=float(coords["left"]),
                    right=float(coords["right"]),
                ),
                confidence=float(raw["confidence"]) if raw.get("confidence") is not None else None,
            )
        elif atype == "score":
            mapped[name] = ScoreResult(
                score=float(raw["score"]),
                confidence=float(raw["confidence"]),
                probabilities={str(k): float(v) for k, v in raw.get("probabilities", {}).items()},
            )
    return mapped
