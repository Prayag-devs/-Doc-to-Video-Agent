"""Instruction-to-Plan agents (`gpt-6-luna` basic / `gpt-6.2-astra` complex & adaptive re-planning, plus StubPlanner)."""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence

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


def _generate_test_value_for_step(step: PlanStep, target_url: str) -> str:
    text = f"{step.title} {step.target_description} {step.intent}".lower()
    if step.action_hint == "select":
        if "category" in text or "brand" in text:
            return "Standard"
        if "country" in text:
            return "Germany"
        if "status" in text:
            return "Active"
        return "Default"
    if "email" in text:
        return "test.user@example.com"
    if "phone" in text or "mobile" in text or "tel" in text:
        return "+1-555-0142"
    if "contact" in text or "person" in text:
        return "Alex Morgan"
    if "supplier" in text:
        return "Test Supplier Ltd"
    if "customer" in text or "company" in text or "brand" in text:
        return "Test Auto Corp"
    if "tool" in text or "code" in text or "sku" in text or "serial" in text:
        return "TEST-001"
    if any(k in text for k in ("price", "amount", "cost", "qty", "quantity", "count")):
        return "10"
    if "date" in text:
        return "2026-12-07"
    if "url" in text or "website" in text:
        return target_url
    cleaned = re.sub(r"[^a-zA-Z0-9 _-]+", "", step.title).strip() or "Field"
    return f"Test {cleaned[:28]}".strip()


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
            f"Document content:\n{doc.raw_text[:12000]}"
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
                f"Relevant guide excerpt:\n{chap.source_excerpt or doc.raw_text[:4000]}"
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
        working = apply_agent_test_data(plan) if auto_fill else plan
        if not trimmed_prompt:
            return working

        placeholders = [SecretVault.placeholder(k) for k in secret_keys]
        base_instructions = _build_planner_instructions(
            default_input_mode="human_type",
            test_environment=test_environment,
        )
        refine_instructions = (
            f"{base_instructions} "
            "You are updating an existing execution Plan according to the user's prompt. "
            "Follow the User Prompt Instruction carefully: add/modify/remove steps, update input_values or input_mode, "
            "and preserve all other existing steps cleanly in order."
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
            for s in working.steps
        ]
        llm_prompt = (
            f"USER PROMPT INSTRUCTION (MUST APPLY):\n{trimmed_prompt}\n\n"
            f"Target URL: {working.target_url}\n"
            f"Test environment: {test_environment}\n"
            f"Available secret placeholders: {placeholders}\n"
            f"Current Ambiguities: {json.dumps([a.model_dump(mode='json') for a in working.ambiguities])}\n\n"
            f"Current Plan Steps (JSON):\n{json.dumps(compact_steps)}"
        )
        model = self._complex_model if len(working.steps) > 8 else self._default_model
        raw_parsed, used_model = await self._parse_with_fallback(
            model=model,
            instructions=refine_instructions,
            prompt=llm_prompt,
            response_model=_PlannerOutputSchema,
        )
        assert isinstance(raw_parsed, _PlannerOutputSchema)
        note_text = raw_parsed.notes or f"Updated via prompt ({used_model}): {trimmed_prompt[:80]}"
        refined = _postprocess_plan(
            plan_id=working.id,
            target_url=working.target_url,
            doc_title=raw_parsed.doc_title or working.doc_title,
            requires_auth=raw_parsed.requires_auth or working.requires_auth,
            steps=raw_parsed.steps or working.steps,
            ambiguities=raw_parsed.ambiguities,
            notes=note_text,
            model_used=used_model,
            workflow_scope=working.workflow_scope,
            discovered_routes=working.discovered_routes,
            test_environment=test_environment,
            test_data_applied=working.test_data_applied or auto_fill,
        )
        return apply_agent_test_data(refined) if auto_fill else refined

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
            "Produce ONLY 1 to 4 concise local interactive recovery PlanStep items (click, fill, select, press, "
            "scroll, wait_for, goto) needed to complete or recover from the FAILED step starting directly from "
            "Current URL and the Current ARIA Snapshot. "
            "Inspect the Current ARIA Snapshot for any fields/dropdowns that ALREADY hold valid preloaded values "
            "(do NOT overwrite matching or disabled preloaded values), and if the failed step was Save/Submit with a "
            "validation error, fix the invalid field(s) AND include the final Save/Submit click so the dialog closes cleanly. "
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
            recovery = recovery[:4]
            upcoming_titles = {s.title.strip().lower() for s in remaining_steps[:4]}
            deduped = [s for s in recovery if s.title.strip().lower() not in upcoming_titles]
            if deduped:
                recovery = deduped
        return [*recovery, *remaining_steps]


def _build_planner_instructions(
    *,
    default_input_mode: InputMode,
    test_environment: bool = True,
) -> str:
    env_rule = (
        "This runs in a TEST environment: if non-secret field values are missing or illustrative, generate "
        "realistic test values in `input_value` and flag any uncertain field with kind='missing_data' and "
        "severity='warning' (never 'blocking' unless irreversible). "
        if test_environment
        else "If required details are missing, flag them with kind='missing_data'. "
    )
    return (
        "You convert product walkthrough documents (and optional discovered app routes) into a narrated video "
        "walkthrough script with executable Playwright browser steps — NOT a QA test plan or test-assertion suite. "
        "Ignore document metadata headers, rules, and formatting labels (such as System Name, Purpose, "
        "Target Flow, Execution Rules, Action:, Audio Script:) instead of turning headings into click steps. "
        "Output ONLY concrete atomic browser walkthrough actions in chronological order (goto, fill, click, "
        "select, press, wait_for). Keep plans concise — avoid redundant wait_for steps before or after routine "
        "clicks/inputs because execution already waits for page stability and loading indicators; reserve wait_for only "
        "for async table results or route transitions, and NEVER add standalone QA assert steps or passive review steps. "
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
        "Mark irreversible actions (delete, pay, purchase, submit-final) with confirmed=false and add "
        "an ambiguity flag with kind='irreversible' and severity='blocking'."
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

    if any(w in lowered for w in ("type ", "enter ", "fill ", "input ", "paste ", "add ")):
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
