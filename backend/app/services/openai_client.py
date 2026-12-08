"""OpenAI Decisions API adapter and Responses API structured-output client."""

from __future__ import annotations

import base64
import json
import time
from collections.abc import Mapping, Sequence
from typing import Any, TypeVar

import httpx2
from openai import AsyncOpenAI, BadRequestError
from pydantic import BaseModel

from app.models.decisions import (
    BatchDecisionResponse,
    BoxQuestion,
    ChoiceQuestion,
    ChoiceResult,
    DecisionImage,
    DecisionQuestion,
    DecisionResult,
    NoulQuestion,
    NoulResult,
    RefusalResult,
    ScoreQuestion,
    ScoreResult,
)
from app.services.decision_client import DecisionClient, ensure_unique_images, validate_decision_image

ParsedModelT = TypeVar("ParsedModelT", bound=BaseModel)


class OpenAIDecisionsClient(DecisionClient):
    """DecisionClient adapter backed by OpenAI's Decisions API (`POST /v1/decisions`)."""

    provider_name = "openai_decisions"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gpt-6-luna",
        base_url: str | None = None,
        http_client: httpx2.AsyncClient | None = None,
        timeout_seconds: float = 120.0,
        max_retries: int = 1,
    ) -> None:
        self.model_name = model
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            http_client=http_client,
            timeout=timeout_seconds,
            max_retries=max_retries,
        )

    async def aclose(self) -> None:
        await self._client.close()

    async def decide(
        self,
        state: str | dict[str, Any] | list[Any],
        questions: Mapping[str, DecisionQuestion],
        *,
        images: Sequence[DecisionImage] = (),
    ) -> BatchDecisionResponse:
        if not questions:
            raise ValueError("At least one question is required.")

        validated_images = [
            validate_decision_image(img.name, img.data) for img in ensure_unique_images(images)
        ]

        answers: dict[str, DecisionResult] = {}
        api_questions: list[dict[str, Any]] = []
        single_choice_answers: dict[str, ChoiceResult] = {}

        for name, q in questions.items():
            if isinstance(q, BoxQuestion):
                answers[name] = RefusalResult(
                    reason="OpenAI Decisions API does not support Box bounding-box questions."
                )
            elif isinstance(q, ChoiceQuestion):
                keys = list(q.criteria.keys())
                if len(keys) == 1:
                    # OpenAI Decisions requires 2..255 choices; a 1-option choice is deterministic.
                    only_key = keys[0]
                    single_choice_answers[name] = ChoiceResult(
                        choice=only_key,
                        confidence=1.0,
                        probabilities={only_key: 1.0},
                    )
                    continue
                choices_payload = []
                for k, desc in q.criteria.items():
                    entry: dict[str, Any] = {"value": k}
                    if desc:
                        entry["description"] = desc
                    choices_payload.append(entry)
                api_questions.append(
                    {
                        "type": "choice",
                        "name": name,
                        "instructions": q.instructions,
                        "choices": choices_payload[:255],
                    }
                )
            elif isinstance(q, NoulQuestion):
                instr = q.instructions
                if q.true_description or q.false_description:
                    instr = f"{instr} (true: {q.true_description or 'yes'}; false: {q.false_description or 'no'})"
                api_questions.append({"type": "predicate", "name": name, "instructions": instr})
            elif isinstance(q, ScoreQuestion):
                levels = [{"label": str(i), "description": desc} for i, desc in enumerate(q.criteria)]
                api_questions.append(
                    {
                        "type": "score",
                        "name": name,
                        "instructions": q.instructions,
                        "levels": levels,
                    }
                )

        started = time.perf_counter()
        input_tokens = 0
        output_tokens = 0
        used_model = self.model_name

        if api_questions:
            wire_input = _build_decisions_input(state, validated_images)
            decision = await self._client.decisions.create(
                model=self.model_name,
                input=wire_input,  # type: ignore[arg-type]
                questions=api_questions,  # type: ignore[arg-type]
            )
            used_model = decision.model
            input_tokens = decision.usage.input_tokens
            output_tokens = decision.usage.output_tokens
            for idx, ans in enumerate(decision.answers):
                q_name = ans.name or str(api_questions[idx]["name"])
                if ans.type == "predicate":
                    answers[q_name] = NoulResult(noul=float(ans.probability))
                elif ans.type == "choice":
                    probs = {str(p.value): float(p.probability) for p in ans.probabilities}
                    answers[q_name] = ChoiceResult(
                        choice=str(ans.choice),
                        confidence=float(ans.confidence),
                        probabilities=probs,
                    )
                elif ans.type == "score":
                    probs = {p.label: float(p.probability) for p in ans.probabilities}
                    answers[q_name] = ScoreResult(
                        score=float(ans.score),
                        confidence=float(ans.confidence),
                        probabilities=probs,
                    )
                else:
                    answers[q_name] = RefusalResult(reason="model_refusal")

        answers.update(single_choice_answers)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return BatchDecisionResponse(
            provider=self.provider_name,
            model=used_model,
            answers=answers,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )


def _build_decisions_input(
    state: str | dict[str, Any] | list[Any],
    images: list[DecisionImage],
) -> str | list[dict[str, Any]]:
    if not images and isinstance(state, str):
        return state
    parts: list[dict[str, Any]] = []
    if isinstance(state, str):
        parts.append({"type": "input_text", "text": state})
    elif isinstance(state, dict):
        parts.append({"type": "input_json", "data": state})
    else:
        parts.append({"type": "input_text", "text": json.dumps(state)})

    for img in images:
        b64 = base64.b64encode(img.data).decode("ascii")
        parts.append({"type": "input_text", "text": f"Image reference: {img.name}"})
        parts.append(
            {
                "type": "input_image",
                "image_url": f"data:{img.content_type};base64,{b64}",
                "detail": "high",
            }
        )
    return [{"type": "message", "role": "user", "content": parts}]


class OpenAIResponsesClient:
    """Thin wrapper over `AsyncOpenAI.responses.parse` for Planner and Vision Fallback."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str | None = None,
        http_client: httpx2.AsyncClient | None = None,
        timeout_seconds: float = 120.0,
        max_retries: int = 1,
    ) -> None:
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            http_client=http_client,
            timeout=timeout_seconds,
            max_retries=max_retries,
        )

    async def parse_structured(
        self,
        *,
        model: str,
        instructions: str,
        input_items: str | list[dict[str, Any]],
        response_model: type[ParsedModelT],
        reasoning_effort: str | None = "low",
    ) -> ParsedModelT:
        """Invoke Responses API with strict structured Pydantic output."""
        parse_kwargs: dict[str, Any] = {
            "model": model,
            "instructions": instructions,
            "input": input_items,
            "text_format": response_model,
        }
        if reasoning_effort:
            parse_kwargs["reasoning"] = {"effort": reasoning_effort}
        try:
            response = await self._client.responses.parse(**parse_kwargs)
        except BadRequestError as exc:
            if "reasoning" in parse_kwargs and "reasoning" in str(exc).lower():
                parse_kwargs.pop("reasoning", None)
                response = await self._client.responses.parse(**parse_kwargs)
            else:
                raise
        parsed = response.output_parsed
        if parsed is None:
            raise ValueError("OpenAI Responses API returned empty output_parsed.")
        if not isinstance(parsed, response_model):
            return response_model.model_validate(parsed)
        return parsed

    async def aclose(self) -> None:
        await self._client.close()
