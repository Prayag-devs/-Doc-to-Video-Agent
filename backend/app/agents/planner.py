"""Instruction-to-Plan agents (OpenAI Responses structured output and offline StubPlanner)."""

from __future__ import annotations

import re
import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence

from pydantic import BaseModel, Field

from app.core.allowlist import is_irreversible_description
from app.models.plan import AmbiguityFlag, Plan, PlanActionHint, PlanStep
from app.services.doc_parser import ParsedDocument
from app.services.openai_client import OpenAIResponsesClient
from app.services.secrets import SecretVault

_LIST_PREFIX_RE = re.compile(r"^(?:\d+[.)]|[-*+])\s+(.*)$")
_QUOTED_RE = re.compile(r'["\']([^"\']+)["\']')
_URL_RE = re.compile(r"https?://[^\s)\]]+")
_VAGUE_TARGET_PATTERNS = (
    "the button",
    "that button",
    "the link",
    "the field",
    "something",
    "somewhere",
)
_VAGUE_EXACT_TARGETS = frozenset({"button", "link", "field", "input", "submit", "item"})


class _PlannerOutputSchema(BaseModel):
    """Structured output schema requested from OpenAI Responses API."""

    doc_title: str
    requires_auth: bool = False
    steps: list[PlanStep] = Field(default_factory=list)
    ambiguities: list[AmbiguityFlag] = Field(default_factory=list)
    notes: str | None = None


class Planner(ABC):
    """Abstract planner turning a ParsedDocument into a validated Plan."""

    @abstractmethod
    async def build_plan(
        self,
        doc: ParsedDocument,
        *,
        target_url: str,
        secret_keys: Sequence[str] = (),
        requires_auth: bool = False,
    ) -> Plan:
        """Convert parsed documentation into structured steps with ambiguity flags."""


def _postprocess_plan(
    *,
    plan_id: str,
    target_url: str,
    doc_title: str,
    requires_auth: bool,
    steps: list[PlanStep],
    ambiguities: list[AmbiguityFlag],
    notes: str | None,
    model_used: str,
) -> Plan:
    normalized_steps: list[PlanStep] = []
    all_ambiguities = list(ambiguities)
    existing_messages = {(a.step_id, a.message) for a in all_ambiguities}

    for idx, step in enumerate(steps, start=1):
        combined_text = f"{step.title} {step.intent} {step.target_description}"
        irreversible = is_irreversible_description(combined_text)
        confirmed = step.confirmed and not irreversible if not step.confirmed else step.confirmed
        if irreversible:
            confirmed = step.confirmed
            if not confirmed:
                msg = (
                    f"Step {idx} ({step.title}) appears irreversible; explicit user confirmation is required."
                )
                if (step.id, msg) not in existing_messages:
                    all_ambiguities.append(
                        AmbiguityFlag(
                            step_id=step.id,
                            severity="blocking",
                            message=msg,
                            suggestion="Review and mark this step confirmed before starting the run.",
                        )
                    )
                    existing_messages.add((step.id, msg))

        normalized_target = step.target_description.strip().lower()
        if normalized_target in _VAGUE_EXACT_TARGETS or any(
            phrase in normalized_target for phrase in _VAGUE_TARGET_PATTERNS
        ):
            msg = f"Target description {step.target_description!r} is ambiguous."
            if (step.id, msg) not in existing_messages:
                all_ambiguities.append(
                    AmbiguityFlag(
                        step_id=step.id,
                        severity="warning",
                        message=msg,
                        suggestion="Clarify the exact button label, field name, or section.",
                    )
                )
                existing_messages.add((step.id, msg))

        normalized_steps.append(
            step.model_copy(
                update={
                    "order": idx,
                    "chapter_title": step.chapter_title or step.title,
                    "confirmed": confirmed,
                }
            )
        )

    return Plan(
        id=plan_id,
        target_url=target_url,
        doc_title=doc_title,
        requires_auth=requires_auth,
        steps=normalized_steps,
        ambiguities=all_ambiguities,
        notes=notes,
        model_used=model_used,
    )


class OpenAIPlanner(Planner):
    """Planner backed by OpenAI Responses API structured outputs (`gpt-6.2-sol` / `gpt-6.2-astra`)."""

    def __init__(
        self,
        responses_client: OpenAIResponsesClient,
        *,
        default_model: str = "gpt-6.2-sol",
        complex_model: str = "gpt-6.2-astra",
    ) -> None:
        self._client = responses_client
        self._default_model = default_model
        self._complex_model = complex_model

    async def build_plan(
        self,
        doc: ParsedDocument,
        *,
        target_url: str,
        secret_keys: Sequence[str] = (),
        requires_auth: bool = False,
    ) -> Plan:
        model = self._complex_model if doc.is_complex else self._default_model
        placeholders = [SecretVault.placeholder(k) for k in secret_keys]
        instructions = (
            "You convert product walkthrough documents into deterministic UI automation plans. "
            "Never invent credentials: when a step needs a credential, use ONLY the supplied "
            "secret placeholders such as {{secret:password}}. "
            "If the document specifies filling a field without providing exact text (e.g., a note or name), "
            "supply realistic non-sensitive sample text in input_value. "
            "Mark irreversible actions (delete, pay, purchase, submit-final) with confirmed=false and add "
            "an ambiguity flag. Flag any vague target descriptions as ambiguities."
        )
        prompt = (
            f"Target URL: {target_url}\n"
            f"Document title: {doc.title}\n"
            f"Requires auth: {requires_auth or bool(secret_keys)}\n"
            f"Available secret placeholders (never ask for raw values): {placeholders}\n\n"
            f"Document content:\n{doc.raw_text}"
        )
        parsed = await self._client.parse_structured(
            model=model,
            instructions=instructions,
            input_items=prompt,
            response_model=_PlannerOutputSchema,
        )
        return _postprocess_plan(
            plan_id=f"plan-{uuid.uuid4().hex[:10]}",
            target_url=target_url,
            doc_title=parsed.doc_title or doc.title,
            requires_auth=parsed.requires_auth or requires_auth or bool(secret_keys),
            steps=parsed.steps,
            ambiguities=parsed.ambiguities,
            notes=parsed.notes,
            model_used=model,
        )


class StubPlanner(Planner):
    """Deterministic rule-based offline planner for tests and `make demo`."""

    async def build_plan(
        self,
        doc: ParsedDocument,
        *,
        target_url: str,
        secret_keys: Sequence[str] = (),
        requires_auth: bool = False,
    ) -> Plan:
        raw_steps: list[str] = []
        for line in doc.lines:
            if line.startswith("#"):
                continue
            m = _LIST_PREFIX_RE.match(line)
            if m:
                raw_steps.append(m.group(1).strip())
            elif len(doc.lines) <= 8 and line != doc.title:
                raw_steps.append(line)

        if not raw_steps and doc.raw_text:
            raw_steps = [s.strip() for s in re.split(r"(?<=[.!?])\s+", doc.raw_text) if s.strip()]

        steps: list[PlanStep] = []
        ambiguities: list[AmbiguityFlag] = []
        inferred_auth = requires_auth or bool(secret_keys)

        for idx, text in enumerate(raw_steps, start=1):
            step_id = f"step-{idx}"
            lowered = text.lower()
            if any(k in lowered for k in ("log in", "login", "sign in", "password", "credentials")):
                inferred_auth = True

            action_hint, target_desc, input_val, expected = _parse_step_heuristics(text, secret_keys)
            title = _summarize_step_title(text, idx)
            steps.append(
                PlanStep(
                    id=step_id,
                    order=idx,
                    title=title,
                    intent=text,
                    target_description=target_desc,
                    action_hint=action_hint,
                    input_value=input_val,
                    expected_outcome=expected,
                    critical=True,
                    confirmed=False,
                    chapter_title=title,
                )
            )

        if not steps:
            ambiguities.append(
                AmbiguityFlag(
                    severity="blocking",
                    message="Document contained no actionable steps.",
                    suggestion="Provide numbered or bulleted UI instructions.",
                )
            )

        return _postprocess_plan(
            plan_id=f"plan-{uuid.uuid4().hex[:10]}",
            target_url=target_url,
            doc_title=doc.title,
            requires_auth=inferred_auth,
            steps=steps,
            ambiguities=ambiguities,
            notes="Generated by deterministic StubPlanner.",
            model_used="stub-planner-1",
        )


def _summarize_step_title(text: str, idx: int) -> str:
    clean = re.sub(r"\s+", " ", text).strip().rstrip(".")
    if len(clean) <= 48:
        return clean
    return f"Step {idx}: {clean[:42].rstrip()}..."


def _parse_step_heuristics(
    text: str,
    secret_keys: Sequence[str],
) -> tuple[PlanActionHint, str, str | None, str]:
    lowered = text.lower()
    quoted = _QUOTED_RE.findall(text)

    if any(w in lowered for w in ("navigate to", "open url", "go to http", "visit http")) or _URL_RE.search(text):
        url_match = _URL_RE.search(text)
        url_val = url_match.group(0) if url_match else (quoted[0] if quoted else None)
        return "goto", url_val or text, url_val, f"Page navigates to {url_val or 'target URL'}"

    if any(w in lowered for w in ("select ", "choose ", "dropdown")):
        in_match = re.search(r"\b(?:in|from|on)\s+(?:the\s+)?(.+)$", text, flags=re.IGNORECASE)
        if len(quoted) >= 2:
            val = quoted[0]
            target = quoted[1]
        elif in_match:
            val = quoted[0] if quoted else "Default"
            target = in_match.group(1).strip().strip('"\'.')
        else:
            val = quoted[0] if quoted else "Default"
            target = text
        return "select", target, val, f"Option {val} is selected"

    if any(w in lowered for w in ("type ", "enter ", "fill ", "input ")):
        secret_match = _match_secret_placeholder(lowered, secret_keys)
        if secret_match is not None:
            val = secret_match
        elif len(quoted) >= 2:
            val = quoted[0] if "into" in lowered and lowered.find(quoted[0]) < lowered.find("into") else quoted[-1]
        elif quoted:
            val = quoted[0]
        else:
            val = "Sample entry"
        target = _extract_fill_target(text, quoted)
        return "fill", target, val, f"Field {target} contains entered value"

    if any(w in lowered for w in ("press ", "hit enter", "keyboard")):
        key_name = quoted[0] if quoted else ("Enter" if "enter" in lowered else "Tab")
        return "press", text, key_name, f"Key {key_name} is pressed"

    if any(w in lowered for w in ("scroll",)):
        return "scroll", text, "down", "Page scrolls to reveal target"

    if any(w in lowered for w in ("wait for", "wait until")):
        target = quoted[0] if quoted else text
        return "wait_for", target, None, f"{target} becomes visible"

    if any(w in lowered for w in ("verify ", "assert ", "confirm that", "check that")):
        target = quoted[0] if quoted else text
        return "assert", target, None, f"Assertion holds: {target}"

    target = quoted[0] if quoted else _strip_action_verb(text)
    return "click", target, None, f"{target} action completes"


def _match_secret_placeholder(lowered: str, secret_keys: Sequence[str]) -> str | None:
    for key in secret_keys:
        if key.lower() in lowered:
            return SecretVault.placeholder(key)
    if "password" in lowered and "password" in {k.lower() for k in secret_keys}:
        return SecretVault.placeholder("password")
    if "username" in lowered or "email" in lowered:
        for candidate in ("username", "email", "user"):
            for key in secret_keys:
                if key.lower() == candidate:
                    return SecretVault.placeholder(key)
    return None


def _extract_fill_target(text: str, quoted: list[str]) -> str:
    into_match = re.search(r"\b(?:into|in)\s+(?:the\s+)?(.+)$", text, flags=re.IGNORECASE)
    if into_match:
        return into_match.group(1).strip().rstrip(".")
    if len(quoted) >= 2:
        return quoted[-1]
    return _strip_action_verb(text)


def _strip_action_verb(text: str) -> str:
    return re.sub(
        r"^(?:click(?:\s+on)?|tap|press|open|submit|hit)\s+(?:the\s+)?",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip().rstrip(".")
