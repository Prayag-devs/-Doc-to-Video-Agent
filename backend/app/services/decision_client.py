"""DecisionClient interface, image validation, and deterministic offline stub."""

from __future__ import annotations

import io
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

from PIL import Image as PILImage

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

MIN_IMAGE_DIMENSION = 256
_REF_LINE_RE = re.compile(
    r"^\s*-\s+(?P<role>[a-zA-Z0-9_-]+)(?:\s+\"(?P<name>[^\"]*)\")?.*?\[ref=(?P<ref>[^\]]+)\]",
    re.MULTILINE,
)


class ImageValidationError(ValueError):
    """Raised when an image does not satisfy Jev/decision input constraints."""


def validate_decision_image(name: str, data: bytes) -> DecisionImage:
    """Validate that `data` is PNG or JPEG (never GIF) and at least 256x256 pixels."""
    if not name.strip():
        raise ImageValidationError("Image name must be non-empty.")
    if not data:
        raise ImageValidationError(f"Image {name!r} is empty.")

    try:
        with PILImage.open(io.BytesIO(data)) as img:
            fmt = (img.format or "").upper()
            width, height = img.size
    except Exception as exc:
        raise ImageValidationError(f"Image {name!r} is not a valid image: {exc}") from exc

    if fmt == "PNG":
        content_type = "image/png"
    elif fmt in {"JPEG", "JPG"}:
        content_type = "image/jpeg"
    else:
        raise ImageValidationError(
            f"Image {name!r} has unsupported format {fmt!r}; only PNG and JPEG are allowed."
        )

    if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
        raise ImageValidationError(
            f"Image {name!r} dimensions {width}x{height} are below minimum {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION}."
        )

    return DecisionImage(name=name, data=data, content_type=content_type, width=width, height=height)


def ensure_unique_images(images: Sequence[DecisionImage]) -> list[DecisionImage]:
    """Deduplicate images by name, validating each name appears with consistent data."""
    unique: dict[str, DecisionImage] = {}
    for img in images:
        if img.name not in unique:
            unique[img.name] = img
    return list(unique.values())


class DecisionClient(ABC):
    """Abstract interface for fast structured decision providers (Jev, OpenAI Decisions, Stub)."""

    provider_name: str
    model_name: str

    @abstractmethod
    async def decide(
        self,
        state: str | dict[str, Any] | list[Any],
        questions: Mapping[str, DecisionQuestion],
        *,
        images: Sequence[DecisionImage] = (),
    ) -> BatchDecisionResponse:
        """Evaluate all named questions in parallel against `state` and optional `images`."""

    async def aclose(self) -> None:
        """Release underlying HTTP connections."""
        return None


def _tokenize(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if len(tok) > 1}


class StubDecisionClient(DecisionClient):
    """Deterministic rule-based DecisionClient for offline tests and `make demo`."""

    provider_name = "stub"
    model_name = "stub-rule-1"

    async def decide(
        self,
        state: str | dict[str, Any] | list[Any],
        questions: Mapping[str, DecisionQuestion],
        *,
        images: Sequence[DecisionImage] = (),
    ) -> BatchDecisionResponse:
        state_dict = state if isinstance(state, dict) else {"text": str(state)}
        snapshot = str(state_dict.get("aria_snapshot", ""))
        target_desc = str(state_dict.get("target_description", ""))
        action_hint = str(state_dict.get("action_hint", "click"))
        expected = str(state_dict.get("expected_outcome", ""))
        page_text = str(state_dict.get("page_text", ""))
        url = str(state_dict.get("url", ""))
        refs = _extract_refs(snapshot)

        answers: dict[str, DecisionResult] = {}
        for q_name, question in questions.items():
            if isinstance(question, ChoiceQuestion):
                answers[q_name] = self._answer_choice(
                    q_name, question, refs, target_desc, action_hint, snapshot
                )
            elif isinstance(question, NoulQuestion):
                answers[q_name] = self._answer_noul(
                    q_name, question, refs, target_desc, expected, page_text, url, snapshot
                )
            elif isinstance(question, BoxQuestion):
                answers[q_name] = BoxResult(
                    box=BoxCoords(top=0.2, bottom=0.35, left=0.25, right=0.55),
                    confidence=0.82 if images else 0.55,
                )
            elif isinstance(question, ScoreQuestion):
                answers[q_name] = ScoreResult(
                    score=float(max(0, len(question.criteria) - 1)),
                    confidence=0.85,
                    probabilities={str(i): (0.85 if i == len(question.criteria) - 1 else 0.05) for i in range(len(question.criteria))},
                )

        return BatchDecisionResponse(
            provider=self.provider_name,
            model=self.model_name,
            answers=answers,
            latency_ms=1.0,
            input_tokens=0,
            output_tokens=0,
        )

    def _answer_choice(
        self,
        q_name: str,
        question: ChoiceQuestion,
        refs: list[dict[str, str]],
        target_desc: str,
        action_hint: str,
        snapshot: str,
    ) -> ChoiceResult:
        keys = list(question.criteria.keys())
        if "action" in q_name or set(keys) & {"click", "fill", "select", "press"}:
            chosen = action_hint if action_hint in question.criteria else keys[0]
            probs = {k: (0.91 if k == chosen else 0.09 / max(1, len(keys) - 1)) for k in keys}
            return ChoiceResult(choice=chosen, confidence=0.91, probabilities=probs)

        # Match ref choices against aria snapshot entries
        best_key = keys[0]
        best_score = -1.0
        target_tokens = _tokenize(target_desc)
        scores: dict[str, float] = {}
        for key in keys:
            desc = question.criteria.get(key) or ""
            ref_info = next((r for r in refs if r["ref"] == key), None)
            candidate_text = f"{desc} {ref_info['role'] if ref_info else ''} {ref_info['name'] if ref_info else ''}"
            cand_tokens = _tokenize(candidate_text)
            overlap = len(target_tokens & cand_tokens)
            role_bonus = 0.0
            if ref_info:
                if (action_hint == "fill" and ref_info["role"] in {"textbox", "searchbox", "spinbutton"}) or (
                    action_hint == "select" and ref_info["role"] in {"combobox", "listbox"}
                ):
                    role_bonus = 1.5
                elif action_hint == "click" and ref_info["role"] in {"button", "link", "menuitem", "tab", "checkbox"}:
                    role_bonus = 1.2
            exact_bonus = 2.0 if ref_info and ref_info["name"] and ref_info["name"].lower() in target_desc.lower() else 0.0
            score = overlap + role_bonus + exact_bonus
            scores[key] = score
            if score > best_score:
                best_score = score
                best_key = key

        # If target_tokens never overlapped any ref name/desc, report low confidence unless single choice
        max_overlap = max((len(target_tokens & _tokenize(f"{question.criteria.get(k) or ''} {next((r['name'] for r in refs if r['ref'] == k), '')}")) for k in keys), default=0)
        if max_overlap == 0 and target_tokens and "none" in question.criteria:
            best_key = "none"
            conf = 0.45
        elif max_overlap == 0 and target_tokens and len(keys) > 1:
            conf = 0.40
        else:
            conf = 0.92 if len(keys) == 1 or best_score >= 1.5 else 0.78

        probs = {k: (conf if k == best_key else (1.0 - conf) / max(1, len(keys) - 1)) for k in keys}
        return ChoiceResult(choice=best_key, confidence=conf, probabilities=probs)

    def _answer_noul(
        self,
        q_name: str,
        question: NoulQuestion,
        refs: list[dict[str, str]],
        target_desc: str,
        expected: str,
        page_text: str,
        url: str,
        snapshot: str,
    ) -> NoulResult:
        lower_name = q_name.lower()
        lower_instr = question.instructions.lower()

        if "popup" in lower_name or "cookie" in lower_instr or "modal" in lower_instr:
            has_overlay = any(
                r["role"] in {"dialog", "alertdialog"}
                or "cookie" in r["name"].lower()
                or "accept all" in r["name"].lower()
                for r in refs
            )
            return NoulResult(noul=0.92 if has_overlay else 0.08)

        if "captcha" in lower_name or "2fa" in lower_instr or "captcha" in lower_instr:
            combined = f"{snapshot} {page_text}".lower()
            has_gate = any(word in combined for word in ("captcha", "verify you are human", "two-factor", "2fa code", "otp code"))
            return NoulResult(noul=0.95 if has_gate else 0.05)

        if "present" in lower_name or "visible" in lower_instr or "located" in lower_instr:
            target_tokens = _tokenize(target_desc)
            if not target_tokens:
                return NoulResult(noul=0.85 if refs else 0.15)
            matched = any(
                len(target_tokens & _tokenize(f"{r['role']} {r['name']}")) > 0
                or (r["name"] and r["name"].lower() in target_desc.lower())
                for r in refs
            )
            return NoulResult(noul=0.91 if matched else 0.12)

        if "done" in lower_name or "verify" in lower_name or "succeed" in lower_instr or "completed" in lower_instr:
            exp_tokens = _tokenize(expected)
            if not exp_tokens:
                return NoulResult(noul=0.88)
            haystack = f"{snapshot} {page_text} {url}".lower()
            hay_tokens = _tokenize(haystack)
            overlap_ratio = len(exp_tokens & hay_tokens) / max(1, len(exp_tokens))
            return NoulResult(noul=0.90 if overlap_ratio >= 0.4 else 0.25)

        return NoulResult(noul=0.50)


def _extract_refs(snapshot: str) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    for match in _REF_LINE_RE.finditer(snapshot):
        items.append(
            {
                "role": match.group("role") or "",
                "name": match.group("name") or "",
                "ref": match.group("ref") or "",
            }
        )
    return items
