"""Instruction-to-Plan agents (`gpt-6-luna` basic / `gpt-6.2-astra` complex & adaptive re-planning, plus StubPlanner)."""

from __future__ import annotations

import asyncio
import json
import random
import re
import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import UTC, datetime
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from app.core.allowlist import is_irreversible_description
from app.core.logging import get_logger
from app.models.plan import (
    AmbiguityFlag,
    AmbiguityKind,
    InputMode,
    Plan,
    PlanActionHint,
    PlanStep,
    WorkflowScope,
)
from app.services.app_discovery import AppDiscoveryMap
from app.services.browser import compact_aria_snapshot
from app.services.doc_parser import ParsedDocument
from app.services.openai_client import OpenAIResponsesClient
from app.services.secrets import SecretVault
from app.services.telemetry import PageConditionSummary

logger = get_logger("planner")

_LIST_PREFIX_RE = re.compile(r"^(?:\d+[.)]|[-*+])\s+(.*)$")
_QUOTED_RE = re.compile(r'["\']([^"\']+)["\']')
_URL_RE = re.compile(r"https?://[^\s)\]]+")
_AT_ONCE_RE = re.compile(
    r"\b(?:at\s+once|all\s+at\s+once|paste(?:\s+in)?|bulk\s+(?:add|insert|fill)|instant(?:ly)?)\b",
    re.IGNORECASE,
)
_VAGUE_TARGET_PATTERNS = (
    "the button",
    "that button",
    "the link",
    "the field",
    "something",
    "somewhere",
)
_VAGUE_EXACT_TARGETS = frozenset({"button", "link", "field", "input", "submit", "item"})
_MISSING_DATA_PHRASES = (
    "does not provide",
    "does not specify",
    "not provided",
    "not specified",
    "no contact",
    "illustrative",
    "sample entry",
    "placeholder",
    "supply the",
    "provide the",
    "missing",
    "remaining",
)
_EMPTY_INPUT_VALUES = frozenset({"", "default", "sample entry", "tbd", "todo", "n/a", "placeholder"})
_SECRET_REF_RE = re.compile(r"\{\{secret:([a-zA-Z0-9_.-]+)\}\}")


def _prompt_requests_test_data(prompt_text: str | None) -> bool:
    if not prompt_text:
        return False
    return bool(
        re.search(
            r"\b(?:test\s*data|dummy\s*data|sample\s*data|add\s+(?:the\s+)?test|fill\s+.*test|emails\s+and\s+all|use\s+(?:mine|your\s+data)|auto\s*-?\s*fill)\b",
            prompt_text,
            re.IGNORECASE,
        )
    )


class _PlannerOutputSchema(BaseModel):
    """Structured output schema requested from OpenAI Responses API."""

    doc_title: str
    requires_auth: bool = False
    steps: list[PlanStep] = Field(default_factory=list)
    ambiguities: list[AmbiguityFlag] = Field(default_factory=list)
    notes: str | None = None


def _extract_doc_sections(raw_text: str) -> list[tuple[str, str]]:
    """Losslessly split markdown/structured docs into `(heading, full_section_text)` blocks."""
    sections: list[tuple[str, str]] = []
    current_heading = ""
    buf: list[str] = []
    for line in raw_text.splitlines():
        if line.startswith(("## ", "### ")):
            if buf:
                sections.append((current_heading, "\n".join(buf).strip()))
                buf = []
            current_heading = line.lstrip("#").strip()
        buf.append(line)
    if buf:
        sections.append((current_heading, "\n".join(buf).strip()))
    return [(h, body) for h, body in sections if body]


def _resolve_verbatim_chapter_excerpt(
    raw_text: str,
    chap: _ChapterSpec,
    chap_idx: int,
    total_chapters: int,
) -> str:
    sections = _extract_doc_sections(raw_text)
    if len(sections) <= 1:
        return chap.source_excerpt or raw_text[:6000]

    chap_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]+", f"{chap.chapter_title} {chap.goal}".lower())
        if len(tok) >= 3 and tok not in {"chapter", "phase", "step", "flow", "with", "and", "the"}
    }
    matched_bodies: list[str] = []
    if chap_tokens:
        for heading, body in sections:
            head_tokens = set(re.findall(r"[a-z0-9]+", heading.lower()))
            if chap_tokens & head_tokens:
                matched_bodies.append(body)

    if matched_bodies:
        verbatim = "\n\n".join(matched_bodies)
        if chap.source_excerpt and chap.source_excerpt.strip() not in verbatim:
            return f"{chap.source_excerpt.strip()}\n\nVerbatim Source Details:\n{verbatim[:12000]}"
        return verbatim[:12000]

    per_chap = max(1, (len(sections) + total_chapters - 1) // max(1, total_chapters))
    start = (chap_idx - 1) * per_chap
    sliced = "\n\n".join(body for _, body in sections[start : start + per_chap])
    return (
        f"{chap.source_excerpt.strip()}\n\nVerbatim Source Details:\n{sliced[:12000]}"
        if chap.source_excerpt and sliced
        else (chap.source_excerpt or sliced or raw_text[:6000])
    )


class _ChapterSpec(BaseModel):
    """Single module/chapter inside a whole-app hierarchical outline."""

    chapter_id: str
    chapter_title: str
    route_url: str | None = None
    goal: str
    source_excerpt: str = ""


class _ChapterOutlineSchema(BaseModel):
    """Hierarchical outline used when expanding large or whole-app workflows."""

    doc_title: str
    requires_auth: bool = False
    chapters: list[_ChapterSpec] = Field(default_factory=list)
    notes: str | None = None


class _PlanAuditSchema(BaseModel):
    """Structured scan audit returned by OpenAI when re-checking a plan for errors or warnings."""

    ambiguities: list[AmbiguityFlag] = Field(default_factory=list)
    notes: str | None = None


class Planner(ABC):
    """Abstract planner turning a ParsedDocument (and optional AppDiscoveryMap) into a Plan."""

    @abstractmethod
    async def build_plan(
        self,
        doc: ParsedDocument,
        *,
        target_url: str,
        secret_keys: Sequence[str] = (),
        requires_auth: bool = False,
        app_map: AppDiscoveryMap | None = None,
        workflow_scope: WorkflowScope = "single_flow",
        default_input_mode: InputMode = "human_type",
        agent_prompt: str | None = None,
        test_environment: bool = True,
    ) -> Plan:
        """Convert parsed documentation and optional app map into structured steps."""

    @abstractmethod
    async def refine_plan_with_prompt(
        self,
        *,
        plan: Plan,
        prompt: str,
        secret_keys: Sequence[str] = (),
        use_agent_test_data: bool = False,
        test_environment: bool = True,
    ) -> Plan:
        """Refine an existing plan based on a user prompt and/or fill test data."""

    async def replan_from_state(
        self,
        *,
        plan: Plan,
        failed_step: PlanStep,
        current_url: str,
        aria_snapshot: str,
        condition_summary: PageConditionSummary | None = None,
        error_reason: str = "",
        remaining_steps: Sequence[PlanStep] = (),
        secret_keys: Sequence[str] = (),
    ) -> list[PlanStep]:
        """Generate replacement continuation steps when live UI or performance conditions diverge."""
        del plan, current_url, aria_snapshot, condition_summary, error_reason, secret_keys
        return [failed_step, *remaining_steps]

    async def scan_plan(
        self,
        *,
        plan: Plan,
        doc_text: str = "",
        secret_keys: Sequence[str] = (),
        test_environment: bool = True,
    ) -> Plan:
        """Scan the plan and return updated steps, ambiguities, and missing-data indicators."""
        del doc_text
        return scan_plan_issues(
            plan,
            secret_keys=secret_keys,
            test_environment=test_environment,
            fresh_scan=True,
        )

    async def resolve_plan_issues(
        self,
        *,
        plan: Plan,
        doc_text: str = "",
        secret_keys: Sequence[str] = (),
        test_environment: bool = True,
        step_id: str | None = None,
        issue_message: str | None = None,
        prompt: str = "",
    ) -> Plan:
        """Attempt to resolve blocking errors or warnings in `plan` using AI/heuristics."""
        del doc_text, step_id
        extra = f"Resolve plan issues ({issue_message}): {prompt}".strip() if (issue_message or prompt) else ""
        return await self.refine_plan_with_prompt(
            plan=plan,
            prompt=extra,
            secret_keys=secret_keys,
            use_agent_test_data=True,
            test_environment=test_environment,
        )


def _classify_ambiguity_kind(amb: AmbiguityFlag) -> AmbiguityKind:
    if amb.kind != "general":
        return amb.kind
    text = f"{amb.message} {amb.suggestion or ''}".lower()
    if any(w in text for w in ("irreversible", "explicit user confirmation", "delete", "purchase", "pay ")):
        return "irreversible"
    if any(phrase in text for phrase in _MISSING_DATA_PHRASES):
        return "missing_data"
    if any(w in text for w in ("ambiguous", "unclear", "confirm the", "selector", "clarify")):
        return "ambiguous_target"
    return "general"


def _match_step_for_ambiguity(step_id_ref: str | None, steps: Sequence[PlanStep]) -> PlanStep | None:
    if not step_id_ref:
        return None
    ref = step_id_ref.strip()
    for step in steps:
        if step.id == ref:
            return step
    num_match = re.match(r"^(?:s|step)[-_]?(\d+)$", ref, re.IGNORECASE)
    if num_match:
        target_order = int(num_match.group(1))
        for step in steps:
            if step.order == target_order or step.id == f"step-{target_order}":
                return step
    norm_ref = re.sub(r"[^a-z0-9]+", " ", ref.lower()).strip()
    if norm_ref:
        for step in steps:
            haystack = re.sub(r"[^a-z0-9]+", " ", f"{step.title} {step.target_description}".lower()).strip()
            if norm_ref in haystack or haystack in norm_ref:
                return step
    return None


def _is_missing_input_step(step: PlanStep) -> bool:
    if step.action_hint not in {"fill", "select"}:
        return False
    val = (step.input_value or "").strip()
    if val.startswith("{{secret:") and val.endswith("}}"):
        return False
    return val.lower() in _EMPTY_INPUT_VALUES


def _derive_domain_host(target_url: str) -> str:
    host = (urlparse(target_url).hostname or "").strip().lower()
    if host and "." in host and not host.replace(".", "").isdigit():
        return host
    slug = re.sub(r"[^a-z0-9]+", "-", host).strip("-") or "app"
    return f"{slug}.local"


def _generate_test_value_for_step(
    step: PlanStep, target_url: str, *, constraint_hint: str = ""
) -> str:
    """Dynamically synthesize a non-hardcoded value from step semantics, URL domain, and current time."""
    if step.action_hint == "select":
        return "random"

    text = f"{step.title} {step.target_description} {step.intent}".lower()
    combined_constraint = f"{text} {constraint_hint.lower()}".strip()
    suffix = uuid.uuid4().hex[:4]
    rng = random.SystemRandom()
    now_dt = datetime.now(UTC)

    if any(k in text for k in ("url", "website", "homepage")):
        return target_url or f"https://{_derive_domain_host(target_url)}"
    if "email" in text or "e-mail" in text:
        return f"qa.{suffix}@{_derive_domain_host(target_url)}"
    if re.search(r"\b(?:time|hour)\b", text) and "date" not in text:
        return now_dt.strftime("%H:%M")
    if "month" in text and "date" not in text:
        return now_dt.strftime("%Y-%m")
    if "date" in text:
        return now_dt.date().isoformat()
    digits_match = re.search(r"(\d+)\s*digits?", combined_constraint)
    if digits_match:
        n_digits = max(1, min(20, int(digits_match.group(1))))
        return "".join(str(rng.randint(7, 9)) if i == 0 else str(rng.randint(0, 9)) for i in range(n_digits))
    if any(
        re.search(rf"\b{k}\b", text)
        for k in ("phone", "mobile", "tel", "fax", "contact number", "phone number")
    ):
        return "".join(str(rng.randint(7, 9)) if i == 0 else str(rng.randint(0, 9)) for i in range(10))
    if any(
        re.search(rf"\b{k}\b", text)
        for k in ("price", "amount", "cost", "qty", "quantity", "count", "age", "life", "percent", "rate", "tax")
    ):
        return str(rng.randint(11, 89))

    label_src = step.target_description.strip() or step.title.strip()
    words = re.findall(r"[A-Za-z0-9]+", label_src)
    skip = {"enter", "fill", "type", "input", "provide", "the", "a", "an", "into", "field"}
    meaningful = [w for w in words if w.lower() not in skip][:3]

    if any(re.search(rf"\b{k}\b", text) for k in ("code", "sku", "serial", "slug", "id")):
        prefix = "".join(w[:2].upper() for w in meaningful[:2]) or "ID"
        return f"{prefix}-{suffix.upper()}"

    base = " ".join(meaningful) if meaningful else "Entry"
    return f"{base[:24]} {suffix}".strip()


def _is_vague_step_target(step: PlanStep) -> bool:
    if step.action_hint not in {"click", "fill", "select"}:
        return False
    normalized_target = step.target_description.strip().lower()
    if not normalized_target:
        return True
    return normalized_target in _VAGUE_EXACT_TARGETS or any(
        phrase in normalized_target for phrase in _VAGUE_TARGET_PATTERNS
    )


def _has_valid_goto_url(step: PlanStep) -> bool:
    candidate = (step.target_description or "").strip() or (step.input_value or "").strip()
    return bool(_URL_RE.search(candidate))


def _is_missing_vault_secret_step(step: PlanStep, secret_key_set: set[str]) -> str | None:
    raw = (step.input_value or "").strip()
    m = _SECRET_REF_RE.search(raw)
    if m and m.group(1).lower() not in secret_key_set:
        return m.group(1)
    if step.action_hint == "fill":
        ctx = f"{step.title} {step.target_description} {step.intent}".lower()
        if "password" in ctx and not raw and "password" not in secret_key_set:
            return "password"
    return None


def scan_plan_issues(
    plan: Plan,
    *,
    secret_keys: Sequence[str] = (),
    test_environment: bool = True,
    fresh_scan: bool = False,
) -> Plan:
    """Audit plan steps and re-compute ambiguities & missing-data state cleanly."""
    secret_key_set = {k.strip().lower() for k in secret_keys if k.strip()}
    normalized_steps: list[PlanStep] = []
    audited_ambiguities: list[AmbiguityFlag] = []
    seen_flags: set[tuple[str | None, AmbiguityKind, str]] = set()
    missing_step_ids: list[str] = []

    def _add_flag(flag: AmbiguityFlag) -> None:
        key = (flag.step_id, flag.kind, flag.message)
        if key not in seen_flags:
            seen_flags.add(key)
            audited_ambiguities.append(flag)

    if not plan.steps:
        _add_flag(
            AmbiguityFlag(
                severity="blocking",
                kind="general",
                message="Document or plan contains no actionable steps.",
                suggestion="Add actionable steps or click Resolve with AI to rebuild steps from instructions.",
            )
        )

    for idx, step in enumerate(plan.steps, start=1):
        norm_step = step.model_copy(
            update={
                "order": idx,
                "chapter_title": step.chapter_title or step.title,
            }
        )
        normalized_steps.append(norm_step)

        combined = f"{norm_step.title} {norm_step.intent} {norm_step.target_description}"
        if is_irreversible_description(combined) and not norm_step.confirmed:
            _add_flag(
                AmbiguityFlag(
                    step_id=norm_step.id,
                    severity="blocking",
                    kind="irreversible",
                    message=f"Step {idx} ({norm_step.title}) appears irreversible; explicit user confirmation is required.",
                    suggestion="Review and mark this step Confirmed before starting the run.",
                )
            )

        missing_secret = _is_missing_vault_secret_step(norm_step, secret_key_set)
        if missing_secret is not None:
            _add_flag(
                AmbiguityFlag(
                    step_id=norm_step.id,
                    severity="blocking",
                    kind="missing_data",
                    message=(
                        f"Step {idx} ({norm_step.title}) requires credential '{missing_secret}' "
                        f"({{{{secret:{missing_secret}}}}}), which is missing from Credentials Vault."
                    ),
                    suggestion=f"Add '{missing_secret}' in Credentials Vault or enter it on this step.",
                )
            )
        elif _is_missing_input_step(norm_step):
            missing_step_ids.append(norm_step.id)
            _add_flag(
                AmbiguityFlag(
                    step_id=norm_step.id,
                    severity="warning" if test_environment else "blocking",
                    kind="missing_data",
                    message=f"Step {idx} ({norm_step.title}) has no input value specified.",
                    suggestion=(
                        "Enter a value below or click Resolve with AI / Use Agent Test Data to populate dynamically."
                    ),
                )
            )

        if norm_step.action_hint == "goto" and not _has_valid_goto_url(norm_step):
            _add_flag(
                AmbiguityFlag(
                    step_id=norm_step.id,
                    severity="warning",
                    kind="ambiguous_target",
                    message=(
                        f"Step {idx} ({norm_step.title}) uses action 'goto' without a full http(s):// URL."
                    ),
                    suggestion="Use 'click' for sidebar/button navigation or enter a full target URL.",
                )
            )
        elif _is_vague_step_target(norm_step):
            _add_flag(
                AmbiguityFlag(
                    step_id=norm_step.id,
                    severity="warning",
                    kind="ambiguous_target",
                    message=f"Target description {norm_step.target_description!r} on Step {idx} is ambiguous.",
                    suggestion="Clarify the exact button label, field name, or click Resolve with AI.",
                )
            )

    if not fresh_scan:
        for old_amb in plan.ambiguities:
            kind = _classify_ambiguity_kind(old_amb)
            matched = _match_step_for_ambiguity(old_amb.step_id, normalized_steps)
            # Automatically drop stale resolved items
            if kind == "irreversible" and (matched is None or matched.confirmed or not is_irreversible_description(f"{matched.title} {matched.intent} {matched.target_description}")):
                continue
            if kind == "ambiguous_target" and (matched is None or (not _is_vague_step_target(matched) and not (matched.action_hint == "goto" and not _has_valid_goto_url(matched)))):
                continue
            if kind == "missing_data" and not missing_step_ids and not (
                matched and _is_missing_vault_secret_step(matched, secret_key_set)
            ):
                continue
            if "no actionable steps" in old_amb.message.lower() and normalized_steps:
                continue
            sev = "warning" if (test_environment and kind == "missing_data" and old_amb.severity == "blocking" and not (matched and _is_missing_vault_secret_step(matched, secret_key_set))) else old_amb.severity
            _add_flag(old_amb.model_copy(update={"kind": kind, "severity": sev}))

    return plan.model_copy(
        update={
            "steps": normalized_steps,
            "ambiguities": audited_ambiguities,
            "missing_data_step_ids": missing_step_ids,
            "test_data_applied": plan.test_data_applied and len(missing_step_ids) == 0,
        }
    )


def apply_agent_test_data(plan: Plan) -> Plan:
    """Populate missing non-secret fields with synthetic test values and resolve missing-data flags."""
    missing_ids = set(plan.missing_data_step_ids)
    updated_steps: list[PlanStep] = []
    for step in plan.steps:
        val = (step.input_value or "").strip()
        is_secret = val.startswith("{{secret:") and val.endswith("}}")
        needs_value = not is_secret and (
            _is_missing_input_step(step)
            or (step.id in missing_ids and step.action_hint in {"fill", "select"})
        )
        new_val = _generate_test_value_for_step(step, plan.target_url) if needs_value else step.input_value
        irreversible = is_irreversible_description(f"{step.title} {step.intent} {step.target_description}")
        updated_steps.append(
            step.model_copy(
                update={
                    "input_value": new_val,
                    "confirmed": step.confirmed if irreversible else True,
                }
            )
        )

    remaining_ambiguities = [
        amb for amb in plan.ambiguities if _classify_ambiguity_kind(amb) != "missing_data"
    ]
    note_suffix = "Applied agent-generated test data for missing fields."
    next_notes = f"{plan.notes} | {note_suffix}" if plan.notes and note_suffix not in plan.notes else (
        plan.notes or note_suffix
    )
    return plan.model_copy(
        update={
            "steps": updated_steps,
            "ambiguities": remaining_ambiguities,
            "notes": next_notes,
            "test_data_applied": True,
            "missing_data_step_ids": [],
        }
    )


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
    workflow_scope: WorkflowScope = "single_flow",
    discovered_routes: Sequence[str] = (),
    default_input_mode: InputMode = "human_type",
    test_environment: bool = True,
    test_data_applied: bool = False,
) -> Plan:
    normalized_steps: list[PlanStep] = []
    raw_ambiguities = list(ambiguities)
    existing_messages = {(a.step_id, a.message) for a in raw_ambiguities}
    missing_step_id_set: set[str] = set()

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
                    raw_ambiguities.append(
                        AmbiguityFlag(
                            step_id=step.id,
                            severity="blocking",
                            kind="irreversible",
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
                raw_ambiguities.append(
                    AmbiguityFlag(
                        step_id=step.id,
                        severity="warning",
                        kind="ambiguous_target",
                        message=msg,
                        suggestion="Clarify the exact button label, field name, or section.",
                    )
                )
                existing_messages.add((step.id, msg))

        inferred_mode = step.input_mode
        if inferred_mode == "human_type" and (
            default_input_mode == "fill_at_once" or _AT_ONCE_RE.search(combined_text)
        ):
            inferred_mode = "fill_at_once"

        normalized_step = step.model_copy(
            update={
                "order": idx,
                "chapter_title": step.chapter_title or step.title,
                "input_mode": inferred_mode,
                "critical": True if step.action_hint in {"goto", "click", "fill", "select", "press"} else step.critical,
                "narration_text": (
                    step.narration_text.strip()
                    if step.narration_text and step.narration_text.strip()
                    else (step.intent.strip() or step.title.strip())
                ),
                "confirmed": confirmed,
            }
        )
        normalized_steps.append(normalized_step)
        if not test_data_applied and _is_missing_input_step(normalized_step):
            missing_step_id_set.add(normalized_step.id)

    all_ambiguities: list[AmbiguityFlag] = []
    for amb in raw_ambiguities:
        kind = _classify_ambiguity_kind(amb)
        severity = amb.severity
        if test_environment and kind == "missing_data" and severity == "blocking":
            severity = "warning"
        if kind == "missing_data":
            matched = _match_step_for_ambiguity(amb.step_id, normalized_steps)
            if matched is not None:
                missing_step_id_set.add(matched.id)
        all_ambiguities.append(amb.model_copy(update={"kind": kind, "severity": severity}))

    ordered_missing_ids = [s.id for s in normalized_steps if s.id in missing_step_id_set]

    return Plan(
        id=plan_id,
        target_url=target_url,
        doc_title=doc_title,
        requires_auth=requires_auth,
        workflow_scope=workflow_scope,
        discovered_routes=list(discovered_routes),
        steps=normalized_steps,
        ambiguities=all_ambiguities,
        notes=notes,
        model_used=model_used,
        test_data_applied=test_data_applied,
        missing_data_step_ids=ordered_missing_ids,
    )


class OpenAIPlanner(Planner):
    """OpenAI planner (`gpt-6.2-sol` default, configurable for complex/adaptive flows)."""

    def __init__(
        self,
        responses_client: OpenAIResponsesClient,
        *,
        default_model: str = "gpt-6.2-sol",
        basic_fallback_model: str = "gpt-6-luna",
        complex_model: str = "gpt-6.2-sol",
    ) -> None:
        self._client = responses_client
        self._default_model = default_model
        self._basic_fallback_model = basic_fallback_model
        self._complex_model = complex_model

    async def _parse_with_fallback(
        self,
        *,
        model: str,
        instructions: str,
        prompt: str,
        response_model: type[BaseModel],
    ) -> tuple[BaseModel, str]:
        try:
            parsed = await self._client.parse_structured(
                model=model,
                instructions=instructions,
                input_items=prompt,
                response_model=response_model,
            )
            return parsed, model
        except Exception as exc:
            if model == self._default_model and self._basic_fallback_model and self._basic_fallback_model != model:
                logger.warning(
                    "Basic planner model %s failed (%s); falling back to %s.",
                    model,
                    type(exc).__name__,
                    self._basic_fallback_model,
                )
                parsed = await self._client.parse_structured(
                    model=self._basic_fallback_model,
                    instructions=instructions,
                    input_items=prompt,
                    response_model=response_model,
                )
                return parsed, self._basic_fallback_model
            raise

    def _select_model(
        self,
        doc: ParsedDocument,
        *,
        workflow_scope: WorkflowScope,
        app_map: AppDiscoveryMap | None,
        agent_prompt: str | None = None,
    ) -> str:
        prompt_text = agent_prompt or ""
        is_complex = (
            doc.is_complex
            or workflow_scope == "whole_app"
            or doc.has_conditions
            or doc.section_count > 2
            or len(prompt_text) > 1200
            or (
                app_map is not None
                and (len(app_map.routes) > 1 or app_map.overall_performance_tier in {"slow", "degraded"})
            )
        )
        return self._complex_model if is_complex else self._default_model

    async def build_plan(
        self,
        doc: ParsedDocument,
        *,
        target_url: str,
        secret_keys: Sequence[str] = (),
        requires_auth: bool = False,
        app_map: AppDiscoveryMap | None = None,
        workflow_scope: WorkflowScope = "single_flow",
        default_input_mode: InputMode = "human_type",
        agent_prompt: str | None = None,
        test_environment: bool = True,
    ) -> Plan:
        model = self._select_model(
            doc,
            workflow_scope=workflow_scope,
            app_map=app_map,
            agent_prompt=agent_prompt,
        )
        placeholders = [SecretVault.placeholder(k) for k in secret_keys]
        discovered_routes = [r.url for r in app_map.routes] if app_map is not None else []

        needs_chunked = (
            model == self._complex_model
            and (
                len(doc.raw_text) + len(agent_prompt or "") > 5000
                or (app_map is not None and len(app_map.routes) > 3)
            )
        )
        if needs_chunked:
            return await self._build_hierarchical_plan(
                doc=doc,
                target_url=target_url,
                placeholders=placeholders,
                requires_auth=requires_auth or bool(secret_keys),
                app_map=app_map,
                workflow_scope=workflow_scope,
                default_input_mode=default_input_mode,
                discovered_routes=discovered_routes,
                agent_prompt=agent_prompt,
                test_environment=test_environment,
            )

        instructions = _build_planner_instructions(
            default_input_mode=default_input_mode,
            test_environment=test_environment,
        )
        app_map_block = f"\n\n{app_map.to_prompt_summary()}" if app_map is not None else ""
        top_prompt = (
            f"HIGH-PRIORITY USER PROMPT (follow these directives across the entire plan):\n{agent_prompt.strip()}\n\n"
            if agent_prompt and agent_prompt.strip() and agent_prompt.strip() != doc.raw_text.strip()
            else ""
        )
        prompt = (
            f"{top_prompt}"
            f"Target URL: {target_url}\n"
            f"Workflow scope: {workflow_scope}\n"
            f"Test environment: {test_environment}\n"
            f"Default input_mode: {default_input_mode}\n"
            f"Document title: {doc.title}\n"
            f"Requires auth: {requires_auth or bool(secret_keys)}\n"
            f"Available secret placeholders (never ask for raw values): {placeholders}"
            f"{app_map_block}\n\n"
            f"Document content:\n{doc.raw_text}"
        )
        raw_parsed, used_model = await self._parse_with_fallback(
            model=model,
            instructions=instructions,
            prompt=prompt,
            response_model=_PlannerOutputSchema,
        )
        assert isinstance(raw_parsed, _PlannerOutputSchema)
        built = _postprocess_plan(
            plan_id=f"plan-{uuid.uuid4().hex[:10]}",
            target_url=target_url,
            doc_title=raw_parsed.doc_title or doc.title,
            requires_auth=raw_parsed.requires_auth or requires_auth or bool(secret_keys),
            steps=raw_parsed.steps,
            ambiguities=raw_parsed.ambiguities,
            notes=raw_parsed.notes,
            model_used=used_model,
            workflow_scope=workflow_scope,
            discovered_routes=discovered_routes,
            default_input_mode=default_input_mode,
            test_environment=test_environment,
        )
        if _prompt_requests_test_data(agent_prompt):
            return apply_agent_test_data(built)
        return built

    async def _build_hierarchical_plan(
        self,
        *,
        doc: ParsedDocument,
        target_url: str,
        placeholders: list[str],
        requires_auth: bool,
        app_map: AppDiscoveryMap | None,
        workflow_scope: WorkflowScope,
        default_input_mode: InputMode,
        discovered_routes: Sequence[str],
        agent_prompt: str | None = None,
        test_environment: bool = True,
    ) -> Plan:
        outline_instructions = (
            "Break this large or whole-app walkthrough into ordered chapters/modules. "
            "Each chapter must represent a distinct route, module, or user flow in logical execution order."
        )
        app_map_block = f"\n\n{app_map.to_prompt_summary()}" if app_map is not None else ""
        prompt_block = f"\n\nUser Agent Prompt:\n{agent_prompt.strip()}" if agent_prompt and agent_prompt.strip() else ""
        outline_prompt = (
            f"Target URL: {target_url}\n"
            f"Workflow scope: {workflow_scope}\n"
            f"Test environment: {test_environment}\n"
            f"Document title: {doc.title}{app_map_block}{prompt_block}\n\n"
            f"Document content:\n{doc.raw_text[:48000]}"
        )
        outline_raw, used_model = await self._parse_with_fallback(
            model=self._complex_model,
            instructions=outline_instructions,
            prompt=outline_prompt,
            response_model=_ChapterOutlineSchema,
        )
        assert isinstance(outline_raw, _ChapterOutlineSchema)

        all_steps: list[PlanStep] = []
        all_ambiguities: list[AmbiguityFlag] = []
        step_instructions = _build_planner_instructions(
            default_input_mode=default_input_mode,
            test_environment=test_environment,
        )
        step_counter = 1

        chapters = outline_raw.chapters or [
            _ChapterSpec(
                chapter_id="chap-1",
                chapter_title=doc.title,
                route_url=target_url,
                goal=doc.title,
                source_excerpt=doc.raw_text,
            )
        ]

        async def _plan_chapter(chap_idx: int, chap: _ChapterSpec) -> _PlannerOutputSchema:
            prev_context = (
                f"Starting at {target_url}"
                if chap_idx == 1
                else (
                    f"Completed chapter '{chapters[chap_idx - 2].chapter_title}' on "
                    f"{chapters[chap_idx - 2].route_url or target_url}"
                )
            )
            session_rule = (
                "The user is ALREADY logged in from Chapter 1 inside the same active browser session — "
                "do NOT add login steps, username/password fills, or goto /login again unless explicitly switching accounts.\n"
                if chap_idx > 1
                else ""
            )
            excerpt_text = _resolve_verbatim_chapter_excerpt(doc.raw_text, chap, chap_idx, len(chapters))
            chap_prompt = (
                f"{prompt_block}\n"
                f"Target URL: {target_url}\n"
                f"Chapter {chap_idx}/{len(chapters)}: {chap.chapter_title} (id={chap.chapter_id})\n"
                f"Chapter route URL: {chap.route_url or target_url}\n"
                f"Previous flow context: {prev_context}\n"
                f"{session_rule}"
                f"Goal: {chap.goal}\n"
                f"Test environment: {test_environment}\n"
                f"Default input_mode: {default_input_mode}\n"
                f"Available secret placeholders: {placeholders}\n"
                f"{app_map_block}\n\n"
                f"Relevant guide excerpt:\n{excerpt_text}"
            )
            chap_raw, _ = await self._parse_with_fallback(
                model=self._complex_model,
                instructions=step_instructions,
                prompt=chap_prompt,
                response_model=_PlannerOutputSchema,
            )
            assert isinstance(chap_raw, _PlannerOutputSchema)
            return chap_raw

        chapter_outputs = await asyncio.gather(
            *(_plan_chapter(chap_idx, chap) for chap_idx, chap in enumerate(chapters, start=1))
        )
        for chap_idx, (chap, chap_raw) in enumerate(zip(chapters, chapter_outputs, strict=True), start=1):
            for s in chap_raw.steps:
                all_steps.append(
                    s.model_copy(
                        update={
                            "id": f"step-{step_counter}",
                            "order": step_counter,
                            "chapter_id": chap.chapter_id,
                            "chapter_index": chap_idx,
                            "chapter_title": s.chapter_title or chap.chapter_title,
                        }
                    )
                )
                step_counter += 1
            all_ambiguities.extend(chap_raw.ambiguities)

        built = _postprocess_plan(
            plan_id=f"plan-{uuid.uuid4().hex[:10]}",
            target_url=target_url,
            doc_title=outline_raw.doc_title or doc.title,
            requires_auth=outline_raw.requires_auth or requires_auth,
            steps=all_steps,
            ambiguities=all_ambiguities,
            notes=outline_raw.notes or f"Expanded {len(chapters)} chapters via {used_model}.",
            model_used=used_model,
            workflow_scope=workflow_scope,
            discovered_routes=discovered_routes,
            default_input_mode=default_input_mode,
            test_environment=test_environment,
        )
        if _prompt_requests_test_data(agent_prompt):
            return apply_agent_test_data(built)
        return built

    async def refine_plan_with_prompt(
        self,
        *,
        plan: Plan,
        prompt: str,
        secret_keys: Sequence[str] = (),
        use_agent_test_data: bool = False,
        test_environment: bool = True,
    ) -> Plan:
        trimmed_prompt = prompt.strip()
        auto_fill = use_agent_test_data or _prompt_requests_test_data(trimmed_prompt)
        if not trimmed_prompt and not auto_fill:
            return plan

        effective_prompt = trimmed_prompt or (
            "Populate all missing or placeholder non-secret fill fields with varied, realistic test values derived "
            f"from the target app context ({plan.target_url}) and current date ({datetime.now(UTC).date().isoformat()}) — "
            "do NOT hardcode static country/company/person templates. For any 'select' dropdown step without an explicit "
            "option in the guide, set input_value='random' so runtime inspects preloaded or live options. Keep all "
            "{{secret:...}} placeholders untouched and remove resolved missing_data ambiguities."
        )

        placeholders = [SecretVault.placeholder(k) for k in secret_keys]
        base_instructions = _build_planner_instructions(
            default_input_mode="human_type",
            test_environment=test_environment,
        )
        refine_instructions = (
            f"{base_instructions} "
            "You are updating an existing execution Plan according to the user's prompt. "
            "CRITICAL: ALWAYS return the COMPLETE FULL list of steps in `steps` preserving all unmodified steps "
            "verbatim in order (including login, navigation, dashboard, creation, and verification steps) — NEVER "
            "return only a single updated step or fragment unless explicitly instructed to delete steps."
        )
        compact_steps = [
            {
                "id": s.id,
                "order": s.order,
                "title": s.title,
                "intent": s.intent,
                "target_description": s.target_description,
                "action_hint": s.action_hint,
                "input_value": s.input_value,
                "expected_outcome": s.expected_outcome,
                "chapter_title": s.chapter_title,
                "input_mode": s.input_mode,
                "critical": s.critical,
                "confirmed": s.confirmed,
            }
            for s in plan.steps
        ]
        llm_prompt = (
            f"USER PROMPT INSTRUCTION (MUST APPLY):\n{effective_prompt}\n\n"
            f"Target URL: {plan.target_url}\n"
            f"Current Date: {datetime.now(UTC).date().isoformat()}\n"
            f"Test environment: {test_environment}\n"
            f"Available secret placeholders: {placeholders}\n"
            f"Current Ambiguities: {json.dumps([a.model_dump(mode='json') for a in plan.ambiguities])}\n\n"
            f"Current Plan Steps (JSON):\n{json.dumps(compact_steps)}"
        )
        model = self._complex_model if len(plan.steps) > 8 else self._default_model
        raw_parsed, used_model = await self._parse_with_fallback(
            model=model,
            instructions=refine_instructions,
            prompt=llm_prompt,
            response_model=_PlannerOutputSchema,
        )
        assert isinstance(raw_parsed, _PlannerOutputSchema)
        merged_steps = _merge_resolved_steps(
            plan.steps,
            raw_parsed.steps or plan.steps,
            allow_shrink=refine_prompt_allows_shrink(effective_prompt),
        )
        note_text = raw_parsed.notes or f"Updated via prompt ({used_model}): {effective_prompt[:80]}"
        refined = _postprocess_plan(
            plan_id=plan.id,
            target_url=plan.target_url,
            doc_title=raw_parsed.doc_title or plan.doc_title,
            requires_auth=raw_parsed.requires_auth or plan.requires_auth,
            steps=merged_steps,
            ambiguities=raw_parsed.ambiguities,
            notes=note_text,
            model_used=used_model,
            workflow_scope=plan.workflow_scope,
            discovered_routes=plan.discovered_routes,
            test_environment=test_environment,
            test_data_applied=plan.test_data_applied or auto_fill,
        )
        if auto_fill and refined.missing_data_step_ids:
            return apply_agent_test_data(refined)
        return refined

    async def scan_plan(
        self,
        *,
        plan: Plan,
        doc_text: str = "",
        secret_keys: Sequence[str] = (),
        test_environment: bool = True,
    ) -> Plan:
        structural = scan_plan_issues(
            plan,
            secret_keys=secret_keys,
            test_environment=test_environment,
            fresh_scan=True,
        )
        if not structural.steps:
            return structural

        placeholders = [SecretVault.placeholder(k) for k in secret_keys]
        compact_steps = [
            {
                "id": s.id,
                "order": s.order,
                "title": s.title,
                "intent": s.intent,
                "target_description": s.target_description,
                "action_hint": s.action_hint,
                "input_value": s.input_value,
                "expected_outcome": s.expected_outcome,
                "critical": s.critical,
                "confirmed": s.confirmed,
            }
            for s in structural.steps
        ]
        audit_instructions = (
            "You are auditing a Playwright walkthrough execution Plan for genuine blocking errors or actionable warnings. "
            "Check each step against the Target URL, Available Secret Placeholders, and Source Instructions: "
            "flag missing required secrets, ambiguous targets that cannot locate an element, impossible navigation steps, "
            "or unconfirmed truly destructive actions (delete/pay/purchase). "
            "Do NOT flag normal walkthrough steps, valid 'random' dropdowns, populated non-secret test fields, or already-confirmed actions. "
            "If the plan is valid and ready to run, return an empty ambiguities list ([]) cleanly."
        )
        audit_prompt = (
            f"Target URL: {structural.target_url}\n"
            f"Test environment: {test_environment}\n"
            f"Available secret placeholders: {placeholders}\n"
            f"Structural scan warnings already found: {json.dumps([a.model_dump(mode='json') for a in structural.ambiguities])}\n"
            f"Source Instructions Excerpt:\n{doc_text[:4000]}\n\n"
            f"Plan Steps (JSON):\n{json.dumps(compact_steps)}"
        )
        try:
            raw_audit, _ = await self._parse_with_fallback(
                model=self._default_model,
                instructions=audit_instructions,
                prompt=audit_prompt,
                response_model=_PlanAuditSchema,
            )
            assert isinstance(raw_audit, _PlanAuditSchema)
        except Exception as exc:
            logger.warning("OpenAI plan audit skipped (%s); using structural scan.", exc)
            return structural

        combined_flags = list(structural.ambiguities)
        seen = {(a.step_id, a.message) for a in combined_flags}
        for flag in raw_audit.ambiguities:
            kind = _classify_ambiguity_kind(flag)
            matched = _match_step_for_ambiguity(flag.step_id, structural.steps)
            norm_step_id = matched.id if matched is not None else flag.step_id
            sev = "warning" if (test_environment and kind == "missing_data" and flag.severity == "blocking") else flag.severity
            if kind == "irreversible" and matched is not None and matched.confirmed:
                continue
            if kind == "missing_data" and matched is not None and not _is_missing_input_step(matched) and not _is_missing_vault_secret_step(matched, {k.lower() for k in secret_keys}):
                continue
            if (norm_step_id, flag.message) not in seen:
                seen.add((norm_step_id, flag.message))
                combined_flags.append(
                    flag.model_copy(update={"step_id": norm_step_id, "kind": kind, "severity": sev})
                )

        return structural.model_copy(
            update={
                "ambiguities": combined_flags,
                "notes": raw_audit.notes or structural.notes,
            }
        )

    async def resolve_plan_issues(
        self,
        *,
        plan: Plan,
        doc_text: str = "",
        secret_keys: Sequence[str] = (),
        test_environment: bool = True,
        step_id: str | None = None,
        issue_message: str | None = None,
        prompt: str = "",
    ) -> Plan:
        placeholders = [SecretVault.placeholder(k) for k in secret_keys]
        base_instructions = _build_planner_instructions(
            default_input_mode="human_type",
            test_environment=test_environment,
        )
        resolve_instructions = (
            f"{base_instructions} "
            "You are repairing errors and warnings in an existing Playwright walkthrough Plan so it executes cleanly. "
            "CRITICAL FULL-PLAN PRESERVATION RULE: ALWAYS return the COMPLETE FULL Plan (`steps` MUST contain EVERY "
            "preceding and following step from Current Plan Steps in order — including login, dashboard, navigation, "
            "form fills, and verification steps). Even when repairing a single `FOCUS ISSUE`, NEVER return only that "
            "single step or drop unrelated steps! "
            "Fix every resolvable blocking error or warning: replace vague target_descriptions using the Source Instructions "
            "and surrounding steps; fix 'goto' steps that should be 'click' links; remove or replace passive 'assert'-only blockers "
            "with real interactive steps; fill missing non-secret fill fields with varied domain-appropriate values (no fixed static templates); "
            "set unspecified 'select' dropdowns to 'random' so runtime inspects preloaded or live options. "
            "If an ambiguity was flagged on an ordinary create/save/update CRUD step (like Save Customer or Save Tool), "
            "clarify/confirm it as non-destructive (`confirmed=true`) and remove the blocking flag; "
            "only if a step genuinely destroys records or transfers money (delete, pay, purchase, destroy, purge) and confirmed=false, "
            "keep confirmed=false and keep the blocking flag. "
            "Never invent raw credential values; use ONLY available {{secret:...}} placeholders or leave missing vault secret flags for the user. "
            "Remove fixed ambiguities from the returned ambiguities list."
        )
        focus_note = ""
        if step_id or issue_message or prompt:
            focus_note = (
                f"FOCUS ISSUE TO RESOLVE: step_id={step_id or 'all'}, "
                f"message={issue_message or 'all'}, extra_guidance={prompt or 'none'}\n\n"
            )
        compact_steps = [
            {
                "id": s.id,
                "order": s.order,
                "title": s.title,
                "intent": s.intent,
                "target_description": s.target_description,
                "action_hint": s.action_hint,
                "input_value": s.input_value,
                "expected_outcome": s.expected_outcome,
                "chapter_title": s.chapter_title,
                "input_mode": s.input_mode,
                "critical": s.critical,
                "confirmed": s.confirmed,
            }
            for s in plan.steps
        ]
        resolve_prompt = (
            f"{focus_note}"
            f"Target URL: {plan.target_url}\n"
            f"Current Date: {datetime.now(UTC).date().isoformat()}\n"
            f"Test environment: {test_environment}\n"
            f"Available secret placeholders: {placeholders}\n"
            f"Current Blocking/Warning Ambiguities: {json.dumps([a.model_dump(mode='json') for a in plan.ambiguities])}\n"
            f"Source Instructions Excerpt:\n{doc_text[:4000]}\n\n"
            f"Current Plan Steps (JSON):\n{json.dumps(compact_steps)}"
        )
        raw_parsed, used_model = await self._parse_with_fallback(
            model=self._complex_model,
            instructions=resolve_instructions,
            prompt=resolve_prompt,
            response_model=_PlannerOutputSchema,
        )
        assert isinstance(raw_parsed, _PlannerOutputSchema)
        merged_resolve_steps = _merge_resolved_steps(
            plan.steps,
            raw_parsed.steps or plan.steps,
            target_step_id=step_id,
            allow_shrink=False,
        )
        repaired = _postprocess_plan(
            plan_id=plan.id,
            target_url=plan.target_url,
            doc_title=raw_parsed.doc_title or plan.doc_title,
            requires_auth=raw_parsed.requires_auth or plan.requires_auth,
            steps=merged_resolve_steps,
            ambiguities=raw_parsed.ambiguities,
            notes=raw_parsed.notes or f"Resolved plan issues with AI ({used_model}).",
            model_used=used_model,
            workflow_scope=plan.workflow_scope,
            discovered_routes=plan.discovered_routes,
            test_environment=test_environment,
            test_data_applied=plan.test_data_applied or True,
        )
        if repaired.missing_data_step_ids:
            repaired = apply_agent_test_data(repaired)
        return repaired

    async def replan_from_state(
        self,
        *,
        plan: Plan,
        failed_step: PlanStep,
        current_url: str,
        aria_snapshot: str,
        condition_summary: PageConditionSummary | None = None,
        error_reason: str = "",
        remaining_steps: Sequence[PlanStep] = (),
        secret_keys: Sequence[str] = (),
    ) -> list[PlanStep]:
        """Use complex planner (`gpt-6.2-astra`) to recover the failed step locally while keeping upcoming steps."""
        perf_ctx = condition_summary.model_dump_json() if condition_summary else "{}"
        placeholders = [SecretVault.placeholder(k) for k in secret_keys]
        upcoming_preview = [
            {
                "id": s.id,
                "title": s.title,
                "action_hint": s.action_hint,
                "target_description": s.target_description,
            }
            for s in remaining_steps[:4]
        ]
        compact_snap = compact_aria_snapshot(aria_snapshot, 16_000)
        instructions = (
            "A single browser walkthrough step failed on the live screen. "
            "Produce concise local interactive recovery PlanStep items (1 to 10 steps; click, fill, select, press, "
            "scroll, wait_for, goto) needed to complete or recover from the FAILED step starting directly from "
            "Current URL and the Current ARIA Snapshot. "
            "Inspect the Current ARIA Snapshot for any fields/dropdowns that ALREADY hold valid preloaded values "
            "(do NOT overwrite matching or disabled preloaded values). "
            "CRITICAL RULE ON SAVE/SUBMIT VALIDATION ERRORS: if Failure / Condition Reason mentions required fields, "
            "validation errors, or missing/invalid inputs (e.g. 'is required', 'must be exactly 10 digits', 'page alert:'), "
            "you are FORBIDDEN from returning ONLY the Save/Submit click step again! First emit `fill` or `select` steps "
            "for EVERY missing or invalid field shown in the validation error or inside the dialog, AND THEN finish with the "
            "final Save/Submit click step so the dialog closes cleanly. When a validation error states an exact format or "
            "digit length (e.g. 'must be exactly 10 digits'), emit a pure valid value matching that exact rule (no '+', "
            "spaces, or dashes for digit-only fields), even if the input already holds a non-empty invalid value. "
            "CRITICAL RULE ON PICKERS/DROPDOWNS: if failing on selecting a checkbox/option inside an open picker, "
            "do NOT replace selecting that option with ONLY pressing Escape — select/check the option first, then close the picker. "
            "NEVER emit action_hint='assert' or passive blocking/verification steps (e.g. 'Verify Draft', 'Block Save'). "
            "Do NOT navigate back to a login URL unless Current URL itself is the login screen, and do NOT "
            "rewrite or duplicate upcoming queued steps (they are preserved automatically after your recovery steps). "
            f"For secrets, use ONLY the supplied placeholders {placeholders}; never invent new secret names."
        )
        prompt = (
            f"Current URL: {current_url}\n"
            f"Available secret placeholders: {placeholders}\n"
            f"Failed Step: {failed_step.model_dump_json()}\n"
            f"Failure / Condition Reason: {error_reason}\n"
            f"Performance & Condition Telemetry: {perf_ctx}\n"
            f"Upcoming Queued Steps (preserved automatically — DO NOT repeat): {upcoming_preview}\n\n"
            f"Current ARIA Snapshot:\n{compact_snap}"
        )
        raw_parsed, _ = await self._parse_with_fallback(
            model=self._complex_model,
            instructions=instructions,
            prompt=prompt,
            response_model=_PlannerOutputSchema,
        )
        assert isinstance(raw_parsed, _PlannerOutputSchema)
        recovery = list(raw_parsed.steps or [failed_step])
        all_only_assert = bool(raw_parsed.steps) and all(s.action_hint == "assert" for s in raw_parsed.steps)
        if all_only_assert and remaining_steps:
            return list(remaining_steps)
        non_assert = [s for s in recovery if s.action_hint != "assert"]
        if non_assert:
            recovery = [
                s.model_copy(update={"critical": False}) if s.action_hint in {"wait_for", "scroll"} else s
                for s in non_assert
            ]
        elif failed_step.action_hint == "assert" and remaining_steps:
            return list(remaining_steps)
        if "/login" not in current_url.lower():
            non_login = [
                s
                for s in recovery
                if not (s.action_hint == "goto" and "/login" in f"{s.target_description} {s.title}".lower())
            ]
            if non_login:
                recovery = non_login
        if remaining_steps:
            recovery = recovery[:12]
            upcoming_titles = {s.title.strip().lower() for s in remaining_steps[:4]}
            deduped = [s for s in recovery if s.title.strip().lower() not in upcoming_titles]
            if deduped:
                recovery = deduped
        return [*recovery, *remaining_steps]


def _merge_resolved_steps(
    original_steps: Sequence[PlanStep],
    candidate_steps: Sequence[PlanStep],
    *,
    target_step_id: str | None = None,
    allow_shrink: bool = False,
) -> list[PlanStep]:
    """Protect multi-step plans from accidental truncation when an LLM returns only the modified step(s)."""
    if not candidate_steps:
        return list(original_steps)
    if not original_steps:
        return list(candidate_steps)

    orig_list = list(original_steps)
    cand_list = list(candidate_steps)

    if target_step_id:
        matched = _match_step_for_ambiguity(target_step_id, orig_list)
        if matched is not None:
            target_idx = next((i for i, s in enumerate(orig_list) if s.id == matched.id), None)
            if target_idx is not None:
                orig_other_ids = {s.id for i, s in enumerate(orig_list) if i != target_idx}
                cand_ids = {s.id for s in cand_list}
                preserved_others = len(orig_other_ids & cand_ids)
                # If LLM returned fewer steps or dropped sibling steps while focusing on one step, splice at target_idx
                if len(cand_list) < len(orig_list) or (len(orig_other_ids) >= 2 and preserved_others < max(1, len(orig_other_ids) // 2)):
                    used_ids = {s.id for i, s in enumerate(orig_list) if i != target_idx}
                    spliced: list[PlanStep] = []
                    for offset, step in enumerate(cand_list, start=1):
                        base_id = step.id if step.id and step.id not in used_ids else f"{matched.id}-r{offset}"
                        while base_id in used_ids:
                            base_id = f"{base_id}-{offset}"
                        used_ids.add(base_id)
                        spliced.append(
                            step.model_copy(
                                update={
                                    "id": base_id,
                                    "chapter_id": step.chapter_id or matched.chapter_id,
                                    "chapter_index": step.chapter_index or matched.chapter_index,
                                    "chapter_title": step.chapter_title or matched.chapter_title,
                                }
                            )
                        )
                    return [*orig_list[:target_idx], *spliced, *orig_list[target_idx + 1 :]]
                return cand_list

    if not allow_shrink and len(orig_list) >= 4 and len(cand_list) < max(2, len(orig_list) // 2):
        # Merge returned subset back into original steps by matching ID or title
        merged = list(orig_list)
        used_indices: set[int] = set()
        extras: list[PlanStep] = []
        for cand in cand_list:
            matched_orig = _match_step_for_ambiguity(cand.id, merged) or _match_step_for_ambiguity(cand.title, merged)
            if matched_orig is not None:
                m_idx = next((i for i, s in enumerate(merged) if s.id == matched_orig.id and i not in used_indices), None)
                if m_idx is not None:
                    merged[m_idx] = cand.model_copy(
                        update={
                            "id": matched_orig.id,
                            "chapter_id": cand.chapter_id or matched_orig.chapter_id,
                            "chapter_index": cand.chapter_index or matched_orig.chapter_index,
                            "chapter_title": cand.chapter_title or matched_orig.chapter_title,
                        }
                    )
                    used_indices.add(m_idx)
                    continue
            extras.append(cand)
        return [*merged, *extras]

    return cand_list


def refine_prompt_allows_shrink(prompt_text: str) -> bool:
    low = prompt_text.lower()
    return any(tok in low for tok in ("remove", "delete", "replace all", "start over", "only keep", "drop step"))


def _build_planner_instructions(
    *,
    default_input_mode: InputMode,
    test_environment: bool = True,
) -> str:
    env_rule = (
        "This runs in a TEST environment: if non-secret field values are missing or illustrative, generate "
        "varied, realistic test values derived dynamically from the field and target app context in `input_value` "
        "(do NOT hardcode static countries, companies, or people; for any unspecified `select` dropdown, set "
        "input_value='random' so runtime clicks and inspects live dropdown options) and flag any uncertain field "
        "with kind='missing_data' and severity='warning' (never 'blocking' unless irreversible). "
        if test_environment
        else "If required details are missing, flag them with kind='missing_data'. "
    )
    return (
        "You convert product walkthrough documents (and optional discovered app routes) into a narrated video "
        "walkthrough script with executable Playwright browser steps — NOT a QA test plan or test-assertion suite. "
        "Ignore document metadata headers, rules, and formatting labels (such as System Name, Purpose, "
        "Target Flow, Execution Rules, Action:, Audio Script:) instead of turning headings into click steps. "
        "Output ONLY concrete atomic browser walkthrough actions in chronological order (goto, fill, click, "
        "select, press, wait_for). Convert EVERY explicit form input, dropdown search/option selection, picker close, "
        "and Save/Submit button click listed in the guide into its own atomic PlanStep — NEVER skip form fields or omit "
        "the Save/Submit click. Keep plans concise — avoid redundant wait_for steps before or after routine "
        "clicks/inputs because execution already waits for page stability and loading indicators; reserve wait_for only "
        "for async table results or route transitions, and NEVER add standalone QA assert steps or passive review steps. "
        "For table-row or post-save wait_for steps, specify only 1 to 2 primary identifying strings (such as record name "
        "or code like 'Tool102') in expected_outcome rather than enumerating 6+ column values at once. "
        "Keep critical=true on all real walkthrough actions (goto, click, fill, select, press) and use "
        "critical=false only for optional waits or scrolls. "
        "Strictly reserve action_hint='goto' for full http(s):// URLs; clicking sidebar links, menu items, "
        "or navigation buttons MUST use action_hint='click'. "
        "For every step: set `title` and `chapter_title` to a crisp viewer-facing label, write a plain-language "
        "`intent` explaining what happens in that step, set exact `target_description` for Playwright DOM lookup, "
        "and write a natural spoken voiceover line into `narration_text` for Gemini audio generation. "
        f"Set `input_mode` to 'fill_at_once' whenever the guide instructs adding/pasting data all at once or bulk-filling; "
        f"otherwise default `input_mode` to '{default_input_mode}'. "
        "If the guide specifies conditional flows (e.g. if empty vs existing data, or slow loading), populate "
        "`condition_expression` and `branches`. "
        "If routes in the discovered app map are marked 'slow' or 'degraded', add explicit `wait_for` stabilization steps after navigation. "
        "Never include raw passwords or secrets in narration_text or plans; when filling a credential, use ONLY "
        "the supplied secret placeholders such as {{secret:password}} in `input_value` and phrase `narration_text` neutrally. "
        f"{env_rule}"
        "Do NOT mark ordinary Save / Create / Update / Submit CRUD buttons as irreversible. "
        "Only mark truly destructive or financial actions (delete, remove account, destroy, purge, pay, purchase, "
        "checkout, transfer, wire) with confirmed=false and an ambiguity flag with kind='irreversible' and severity='blocking'."
    )


def _extract_prompt_items(prompt: str) -> list[tuple[str, str | None, int | None]]:
    items: list[tuple[str, str | None, int | None]] = []
    for raw_line in prompt.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _LIST_PREFIX_RE.match(line)
        if m:
            items.append((m.group(1).strip(), None, None))
        else:
            for sentence in re.split(r"(?<=[.!?])\s+", line):
                if sentence.strip():
                    items.append((sentence.strip(), None, None))
    return items


class StubPlanner(Planner):
    """Deterministic rule-based offline planner supporting whole-app chapters and input modes."""

    async def build_plan(
        self,
        doc: ParsedDocument,
        *,
        target_url: str,
        secret_keys: Sequence[str] = (),
        requires_auth: bool = False,
        app_map: AppDiscoveryMap | None = None,
        workflow_scope: WorkflowScope = "single_flow",
        default_input_mode: InputMode = "human_type",
        agent_prompt: str | None = None,
        test_environment: bool = True,
    ) -> Plan:
        raw_items: list[tuple[str, str | None, int | None]] = []
        current_chapter: str | None = None
        chapter_idx = 0

        for line in doc.lines:
            if line.startswith("#"):
                heading = line.lstrip("#").strip()
                if heading and heading != doc.title:
                    chapter_idx += 1
                    current_chapter = heading
                continue
            m = _LIST_PREFIX_RE.match(line)
            if m:
                raw_items.append((m.group(1).strip(), current_chapter, chapter_idx or None))
            elif len(doc.lines) <= 8 and line != doc.title:
                raw_items.append((line, current_chapter, chapter_idx or None))

        if not raw_items and doc.raw_text and workflow_scope != "whole_app":
            for s in re.split(r"(?<=[.!?])\s+", doc.raw_text):
                if s.strip():
                    raw_items.append((s.strip(), None, None))

        if agent_prompt and agent_prompt.strip() and agent_prompt.strip() != doc.raw_text.strip():
            raw_items.extend(_extract_prompt_items(agent_prompt))

        steps: list[PlanStep] = []
        ambiguities: list[AmbiguityFlag] = []
        inferred_auth = requires_auth or bool(secret_keys)

        # In whole-app mode without explicit step list, synthesize chaptered walkthrough from AppDiscoveryMap
        if workflow_scope == "whole_app" and app_map is not None and not raw_items:
            step_idx = 1
            for r_idx, route in enumerate(app_map.routes, start=1):
                chap_id = f"chap-{r_idx}"
                chap_title = route.title or route.nav_label or route.path
                steps.append(
                    PlanStep(
                        id=f"step-{step_idx}",
                        order=step_idx,
                        title=f"Open {chap_title}",
                        intent=f"Navigate to {route.path}",
                        target_description=route.url,
                        action_hint="goto",
                        input_value=route.url,
                        expected_outcome=f"{chap_title} loaded",
                        critical=True,
                        confirmed=True,
                        chapter_title=chap_title,
                        chapter_id=chap_id,
                        chapter_index=r_idx,
                        input_mode=default_input_mode,
                    )
                )
                step_idx += 1
                if route.performance_tier in {"slow", "degraded"}:
                    steps.append(
                        PlanStep(
                            id=f"step-{step_idx}",
                            order=step_idx,
                            title=f"Wait for {chap_title}",
                            intent=f"Wait for slow route {route.path} ({route.load_ms}ms) to finish rendering",
                            target_description="main content",
                            action_hint="wait_for",
                            expected_outcome=f"{chap_title} ready",
                            critical=False,
                            confirmed=True,
                            chapter_title=chap_title,
                            chapter_id=chap_id,
                            chapter_index=r_idx,
                            input_mode=default_input_mode,
                        )
                    )
                    step_idx += 1

        for idx, (text, item_chap_title, item_chap_idx) in enumerate(raw_items, start=len(steps) + 1):
            step_id = f"step-{idx}"
            lowered = text.lower()
            if any(k in lowered for k in ("log in", "login", "sign in", "password", "credentials")):
                inferred_auth = True

            action_hint, target_desc, input_val, expected = _parse_step_heuristics(text, secret_keys)
            title = _summarize_step_title(text, idx)
            input_mode: InputMode = "fill_at_once" if _AT_ONCE_RE.search(text) else default_input_mode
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
                    chapter_title=item_chap_title or title,
                    chapter_id=f"chap-{item_chap_idx}" if item_chap_idx is not None else None,
                    chapter_index=item_chap_idx,
                    input_mode=input_mode,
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

        discovered_routes = [r.url for r in app_map.routes] if app_map is not None else []
        return _postprocess_plan(
            plan_id=f"plan-{uuid.uuid4().hex[:10]}",
            target_url=target_url,
            doc_title=doc.title,
            requires_auth=inferred_auth,
            steps=steps,
            ambiguities=ambiguities,
            notes="Generated by deterministic StubPlanner.",
            model_used="stub-planner-1",
            workflow_scope=workflow_scope,
            discovered_routes=discovered_routes,
            default_input_mode=default_input_mode,
            test_environment=test_environment,
        )

    async def refine_plan_with_prompt(
        self,
        *,
        plan: Plan,
        prompt: str,
        secret_keys: Sequence[str] = (),
        use_agent_test_data: bool = False,
        test_environment: bool = True,
    ) -> Plan:
        lowered = prompt.lower().strip()
        auto_fill_requested = use_agent_test_data or any(
            phrase in lowered
            for phrase in ("use test data", "use your data", "use mine", "auto fill", "autofill")
        )
        working = apply_agent_test_data(plan) if auto_fill_requested else plan
        updated_steps = list(working.steps)

        if lowered:
            if "at once" in lowered or "fill_at_once" in lowered:
                updated_steps = [
                    s.model_copy(update={"input_mode": "fill_at_once"})
                    if s.action_hint in {"fill", "select"}
                    else s
                    for s in updated_steps
                ]
            elif "human type" in lowered or "human_type" in lowered:
                updated_steps = [
                    s.model_copy(update={"input_mode": "human_type"})
                    if s.action_hint in {"fill", "select"}
                    else s
                    for s in updated_steps
                ]

            clauses: list[str] = []
            for raw_item, _, _ in _extract_prompt_items(prompt):
                for part in re.split(r"\s+(?:and|then)\s+|;", raw_item, flags=re.IGNORECASE):
                    cleaned = part.strip()
                    if cleaned:
                        clauses.append(cleaned)

            if "replace" in lowered and clauses:
                updated_steps = []

            for clause in clauses:
                clause_lower = clause.lower()
                if any(
                    p in clause_lower
                    for p in (
                        "use test data",
                        "use your data",
                        "use mine",
                        "auto fill",
                        "autofill",
                        "at once",
                        "fill_at_once",
                        "human type",
                        "human_type",
                    )
                ) and not clause_lower.startswith(("add ", "click ", "fill ", "enter ", "select ")):
                    continue

                assign_match = re.search(
                    r"(?:set|change|update|fill|use)\s+[\"']?([^\"']+?)[\"']?\s+(?:to|with|into|for|=)\s+[\"']?([^\"'\n]+)[\"']?",
                    clause,
                    re.IGNORECASE,
                )
                matched_field = False
                if assign_match:
                    left = assign_match.group(1).strip().lower()
                    right = assign_match.group(2).strip().rstrip(".")
                    for i, step in enumerate(updated_steps):
                        hay = f"{step.id} {step.title} {step.target_description} {step.intent}".lower()
                        if left in hay and step.action_hint in {"fill", "select"}:
                            updated_steps[i] = step.model_copy(update={"input_value": right, "confirmed": True})
                            matched_field = True

                if not matched_field:
                    action_text = re.sub(r"^(?:add|also)\s+", "", clause, flags=re.IGNORECASE).strip()
                    if not action_text:
                        continue
                    step_idx = len(updated_steps) + 1
                    hint, target_desc, input_val, expected = _parse_step_heuristics(action_text, secret_keys)
                    title = _summarize_step_title(action_text, step_idx)
                    updated_steps.append(
                        PlanStep(
                            id=f"step-{step_idx}",
                            order=step_idx,
                            title=title,
                            intent=action_text,
                            target_description=target_desc,
                            action_hint=hint,
                            input_value=input_val,
                            expected_outcome=expected,
                            critical=True,
                            confirmed=True,
                            chapter_title=title,
                            input_mode="fill_at_once" if _AT_ONCE_RE.search(action_text) else "human_type",
                        )
                    )

        trimmed = prompt.strip()
        note_msg = f"Updated via prompt: {trimmed[:80]}" if trimmed else (working.notes or "Updated plan.")
        return _postprocess_plan(
            plan_id=working.id,
            target_url=working.target_url,
            doc_title=working.doc_title,
            requires_auth=working.requires_auth,
            steps=updated_steps,
            ambiguities=working.ambiguities,
            notes=note_msg,
            model_used=working.model_used,
            workflow_scope=working.workflow_scope,
            discovered_routes=working.discovered_routes,
            test_environment=test_environment,
            test_data_applied=working.test_data_applied,
        )

    async def resolve_plan_issues(
        self,
        *,
        plan: Plan,
        doc_text: str = "",
        secret_keys: Sequence[str] = (),
        test_environment: bool = True,
        step_id: str | None = None,
        issue_message: str | None = None,
        prompt: str = "",
    ) -> Plan:
        del doc_text, issue_message
        resolved_steps: list[PlanStep] = []
        target_step = _match_step_for_ambiguity(step_id, plan.steps) if step_id else None
        secret_key_set = {k.strip().lower() for k in secret_keys if k.strip()}

        for step in plan.steps:
            in_scope = target_step is None or step.id == target_step.id
            if not in_scope:
                resolved_steps.append(step)
                continue

            next_step = step
            # Drop passive assert blockers if there are multiple steps
            if next_step.action_hint == "assert" and len(plan.steps) > 1:
                continue
            # Convert malformed goto without URL into click
            if next_step.action_hint == "goto" and not _has_valid_goto_url(next_step):
                cleaned_target = (next_step.target_description or _strip_action_verb(next_step.title)).strip() or next_step.title
                next_step = next_step.model_copy(
                    update={
                        "action_hint": "click",
                        "target_description": cleaned_target,
                        "input_value": None,
                        "confirmed": True,
                    }
                )
            # Clarify vague target descriptions from title/intent
            if _is_vague_step_target(next_step):
                candidate = _strip_action_verb(next_step.title) or _strip_action_verb(next_step.intent)
                if candidate and candidate.lower() not in _VAGUE_EXACT_TARGETS:
                    next_step = next_step.model_copy(update={"target_description": candidate})
            # Fill missing non-secret inputs dynamically
            if (
                next_step.action_hint in {"fill", "select"}
                and _is_missing_input_step(next_step)
                and _is_missing_vault_secret_step(next_step, secret_key_set) is None
            ):
                next_val = _generate_test_value_for_step(next_step, plan.target_url)
                next_step = next_step.model_copy(update={"input_value": next_val, "confirmed": True})

            resolved_steps.append(next_step)

        if not resolved_steps and plan.steps:
            resolved_steps = list(plan.steps)

        remaining_ambs: list[AmbiguityFlag] = []
        for amb in plan.ambiguities:
            kind = _classify_ambiguity_kind(amb)
            matched = _match_step_for_ambiguity(amb.step_id, resolved_steps)
            is_unconfirmed_irrev = kind == "irreversible" and matched is not None and not matched.confirmed
            is_missing_secret = (
                kind == "missing_data"
                and matched is not None
                and _is_missing_vault_secret_step(matched, secret_key_set) is not None
            )
            if is_unconfirmed_irrev or is_missing_secret:
                remaining_ambs.append(amb)

        if prompt.strip():
            base_plan = plan.model_copy(update={"steps": resolved_steps, "ambiguities": remaining_ambs})
            return await self.refine_plan_with_prompt(
                plan=base_plan,
                prompt=prompt,
                secret_keys=secret_keys,
                use_agent_test_data=True,
                test_environment=test_environment,
            )

        rebuilt = plan.model_copy(
            update={
                "steps": [s.model_copy(update={"order": i}) for i, s in enumerate(resolved_steps, start=1)],
                "ambiguities": remaining_ambs,
                "test_data_applied": True,
                "notes": "Resolved plan errors & warnings with AI.",
            }
        )
        return scan_plan_issues(
            rebuilt,
            secret_keys=secret_keys,
            test_environment=test_environment,
            fresh_scan=True,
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
            val: str | None = quoted[0]
            target = quoted[1]
        elif in_match:
            val = quoted[0] if quoted else None
            target = in_match.group(1).strip().strip('"\'.')
        else:
            val = quoted[0] if quoted else None
            target = text
        return "select", target, val, (f"Option {val} is selected" if val else f"Option selected in {target}")

    if any(w in lowered for w in ("type ", "enter ", "fill ", "input ", "paste ", "add ")):
        secret_match = _match_secret_placeholder(lowered, secret_keys)
        if secret_match is not None:
            val = secret_match
        elif len(quoted) >= 2:
            val = quoted[0] if "into" in lowered and lowered.find(quoted[0]) < lowered.find("into") else quoted[-1]
        elif quoted:
            val = quoted[0]
        else:
            val = None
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
        cleaned = into_match.group(1).strip().rstrip(".")
        cleaned = re.sub(r"\s+(?:at\s+once|all\s+at\s+once|instantly)$", "", cleaned, flags=re.IGNORECASE)
        return cleaned.strip()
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
