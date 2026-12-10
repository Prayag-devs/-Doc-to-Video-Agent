"""Background asyncio run execution behind a RunExecutor interface."""

from __future__ import annotations

import asyncio
import contextlib
import sys
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from gemini_audio_pipeline import TTSEngine
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from app.agents.fallback import OpenAIVisionFallback, VisionFallback
from app.agents.planner import OpenAIPlanner, Planner, StubPlanner, scan_plan_issues
from app.agents.supervisor import (
    EventSink,
    HandoffWaiter,
    StatusSink,
    Supervisor,
    SupervisorOutcome,
)
from app.core.allowlist import validate_url_allowed
from app.core.budgets import Budgets
from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.db.models import ArtifactRecord, RunRecord, StepLogRecord
from app.models.plan import (
    Plan,
    PlanPromptRequest,
    PlanResolveRequest,
    PlanScanRequest,
    PlanScanResponse,
    PlanUpdateRequest,
)
from app.models.run import (
    ArtifactInfo,
    HandoffInfo,
    HandoffResumeRequest,
    RunDetail,
    RunModelInfo,
    RunOptions,
    RunStatus,
    SSEEventMessage,
    StepLogEntry,
    StepStatus,
)
from app.models.storyboard import Storyboard
from app.services.app_discovery import AppDiscoveryMap, AppDiscoveryService
from app.services.browser import BrowserService
from app.services.decision_client import DecisionClient, StubDecisionClient
from app.services.doc_parser import parse_document
from app.services.jev_client import JevClient
from app.services.narration import create_tts_engine
from app.services.openai_client import OpenAIDecisionsClient, OpenAIResponsesClient
from app.services.secrets import SecretVault
from app.services.storage import ArtifactStorage

logger = get_logger("runner")


class RunNotFoundError(KeyError):
    """Raised when a run_id does not exist."""


class RunStateError(ValueError):
    """Raised when a requested transition is invalid for the current run status."""


@dataclass
class _RunRuntime:
    """In-memory per-run secrets, cancellation/pause/handoff signals, and SSE fanout queues."""

    vault: SecretVault
    plan: Plan | None = None
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    unpaused_event: asyncio.Event = field(default_factory=asyncio.Event)
    handoff_event: asyncio.Event = field(default_factory=asyncio.Event)
    resume_payload: HandoffResumeRequest | None = None
    pre_pause_status: RunStatus | None = None
    pause_active_cb: Callable[[], None] | None = None
    resume_active_cb: Callable[[], None] | None = None
    cancel_active_cb: Callable[[], None] | None = None
    history: list[SSEEventMessage] = field(default_factory=list)
    subscribers: set[asyncio.Queue[SSEEventMessage | None]] = field(default_factory=set)
    task: asyncio.Task[None] | None = None
    terminal: bool = False

    def __post_init__(self) -> None:
        self.unpaused_event.set()


class RunExecutor(ABC):
    """Abstract interface for creating, planning, starting, cancelling, resuming, and observing runs."""

    @abstractmethod
    async def create_run(
        self,
        *,
        target_url: str,
        doc_bytes: bytes,
        doc_filename: str,
        credentials: dict[str, str],
        options: RunOptions,
    ) -> RunDetail:
        """Persist run, parse doc, build initial Plan, and return RunDetail."""

    @abstractmethod
    async def list_runs(self) -> list[RunDetail]:
        """Return recent runs ordered newest-first."""

    @abstractmethod
    async def get_run(self, run_id: str) -> RunDetail:
        """Return full RunDetail including plan, steps, artifacts, and handoff state."""

    @abstractmethod
    async def get_plan(self, run_id: str) -> Plan:
        """Return current Plan for `run_id`."""

    @abstractmethod
    async def update_plan(self, run_id: str, update: PlanUpdateRequest) -> Plan:
        """Update/confirm plan steps before execution."""

    @abstractmethod
    async def prompt_plan(self, run_id: str, req: PlanPromptRequest) -> Plan:
        """Refine an existing plan from a user prompt and/or apply agent test data."""

    @abstractmethod
    async def resolve_plan(self, run_id: str, req: PlanResolveRequest) -> Plan:
        """Use AI to resolve blocking errors or warnings inside an existing plan."""

    @abstractmethod
    async def scan_plan(self, run_id: str, req: PlanScanRequest | None = None) -> PlanScanResponse:
        """Scan an existing plan for blocking errors, missing fields, and warnings."""

    @abstractmethod
    async def start_run(self, run_id: str) -> RunDetail:
        """Launch asynchronous Explore -> Compile -> Replay execution."""

    @abstractmethod
    async def pause_run(self, run_id: str) -> RunDetail:
        """Pause an active run cleanly at the next control checkpoint."""

    @abstractmethod
    async def cancel_run(self, run_id: str) -> RunDetail:
        """Cancel a running or paused run."""

    @abstractmethod
    async def retry_run(self, run_id: str) -> RunDetail:
        """Retry a failed or cancelled run without spawning duplicate processes."""

    @abstractmethod
    async def resume_run(self, run_id: str, req: HandoffResumeRequest) -> RunDetail:
        """Resume a run paused in WAITING_HANDOFF."""

    @abstractmethod
    def subscribe(self, run_id: str) -> AsyncIterator[SSEEventMessage]:
        """Yield historical and live redacted SSE events for `run_id`."""

    @abstractmethod
    async def shutdown(self) -> None:
        """Cancel and await any active background tasks."""


class AsyncioRunExecutor(RunExecutor):
    """Asyncio background runner backed by SQLAlchemy and ArtifactStorage."""

    def __init__(
        self,
        *,
        settings: Settings,
        session_factory: async_sessionmaker[AsyncSession],
        storage: ArtifactStorage,
        decision_client_factory: Callable[[RunOptions], DecisionClient] | None = None,
        planner_factory: Callable[[RunOptions], Planner] | None = None,
        tts_engine_factory: Callable[[RunOptions], TTSEngine] | None = None,
        dynamic_env: bool = False,
    ) -> None:
        self._settings = settings
        self._session_factory = session_factory
        self._storage = storage
        self._decision_client_factory = decision_client_factory
        self._planner_factory = planner_factory
        self._tts_engine_factory = tts_engine_factory
        self._dynamic_env = dynamic_env
        self._runtimes: dict[str, _RunRuntime] = {}

    def _refresh_settings(self) -> None:
        if self._dynamic_env:
            self._settings = get_settings()

    def _get_or_create_runtime(self, run_id: str) -> _RunRuntime:
        rt = self._runtimes.get(run_id)
        if rt is None:
            rt = _RunRuntime(vault=SecretVault())
            self._runtimes[run_id] = rt
        return rt

    async def create_run(
        self,
        *,
        target_url: str,
        doc_bytes: bytes,
        doc_filename: str,
        credentials: dict[str, str],
        options: RunOptions,
    ) -> RunDetail:
        self._refresh_settings()
        validate_url_allowed(target_url, self._settings.allowed_domains)
        parsed_doc = parse_document(
            doc_bytes,
            doc_filename,
            complex_page_threshold=self._settings.complex_page_threshold,
            complex_word_threshold=self._settings.complex_word_threshold,
            complex_line_threshold=self._settings.complex_line_threshold,
        )

        run_id = f"run-{uuid.uuid4().hex[:12]}"
        vault = SecretVault(credentials)
        rt = _RunRuntime(vault=vault)
        self._runtimes[run_id] = rt

        app_map: AppDiscoveryMap | None = None
        if options.record_whole_app:
            app_map = await self._discover_app_safe(
                target_url=target_url,
                vault=vault,
                options=options,
            )
            if app_map is not None:
                await self._publish_event(
                    run_id,
                    SSEEventMessage(
                        event="app.discovered",
                        run_id=run_id,
                        data=app_map.model_dump(mode="json"),
                    ),
                )

        planner = self._build_planner(options)
        plan = await planner.build_plan(
            parsed_doc,
            target_url=target_url,
            secret_keys=vault.keys(),
            requires_auth=bool(credentials),
            app_map=app_map,
            workflow_scope="whole_app" if options.record_whole_app else "single_flow",
            default_input_mode=options.default_input_mode,
            agent_prompt=options.agent_prompt,
            test_environment=options.test_environment,
        )
        rt.plan = plan

        # Redact any accidental credential substrings from stored doc_text
        safe_doc_text = vault.redact(parsed_doc.raw_text)
        now = datetime.now(UTC)

        async with self._session_factory() as session:
            record = RunRecord(
                id=run_id,
                status=RunStatus.PLANNED.value,
                target_url=target_url,
                doc_filename=doc_filename,
                doc_text=safe_doc_text,
                options_json=options.model_dump(mode="json"),
                plan_json=plan.model_dump(mode="json"),
                created_at=now,
                updated_at=now,
            )
            session.add(record)
            await session.commit()

        await self._publish_event(
            run_id,
            SSEEventMessage(
                event="plan.ready",
                run_id=run_id,
                data={"plan": plan.model_dump(mode="json")},
            ),
        )
        await self._publish_event(
            run_id,
            SSEEventMessage(
                event="run.status",
                run_id=run_id,
                data={"status": RunStatus.PLANNED.value},
            ),
        )

        if options.auto_start:
            return await self.start_run(run_id)
        return await self.get_run(run_id)

    async def list_runs(self) -> list[RunDetail]:
        async with self._session_factory() as session:
            stmt = (
                select(RunRecord)
                .options(selectinload(RunRecord.step_logs), selectinload(RunRecord.artifacts))
                .order_by(RunRecord.created_at.desc())
                .limit(50)
            )
            rows = (await session.execute(stmt)).scalars().all()
            return [self._record_to_detail(r) for r in rows]

    async def get_run(self, run_id: str) -> RunDetail:
        async with self._session_factory() as session:
            stmt = (
                select(RunRecord)
                .where(RunRecord.id == run_id)
                .options(selectinload(RunRecord.step_logs), selectinload(RunRecord.artifacts))
            )
            record = (await session.execute(stmt)).scalar_one_or_none()
            if record is None:
                raise RunNotFoundError(f"Run {run_id!r} not found.")
            return self._record_to_detail(record)

    async def get_plan(self, run_id: str) -> Plan:
        detail = await self.get_run(run_id)
        if detail.plan is None:
            raise RunStateError(f"Run {run_id!r} does not have a plan yet.")
        return detail.plan

    async def update_plan(self, run_id: str, update: PlanUpdateRequest) -> Plan:
        async with self._session_factory() as session:
            record = await session.get(RunRecord, run_id)
            if record is None:
                raise RunNotFoundError(f"Run {run_id!r} not found.")
            if record.status not in {RunStatus.PENDING.value, RunStatus.PLANNED.value}:
                raise RunStateError(f"Cannot edit plan while run is in status {record.status!r}.")
            if record.plan_json is None:
                raise RunStateError("Run has no existing plan.")
            current = Plan.model_validate(record.plan_json)
            current_opts = RunOptions.model_validate(record.options_json or {})
            rt = self._get_or_create_runtime(run_id)
            draft = current.model_copy(
                update={
                    "steps": [
                        s.model_copy(update={"order": idx})
                        for idx, s in enumerate(update.steps, start=1)
                    ],
                    "requires_auth": (
                        update.requires_auth if update.requires_auth is not None else current.requires_auth
                    ),
                    "notes": update.notes if update.notes is not None else current.notes,
                }
            )
            updated = scan_plan_issues(
                draft,
                secret_keys=rt.vault.keys(),
                test_environment=current_opts.test_environment,
                fresh_scan=False,
            )
            record.plan_json = updated.model_dump(mode="json")
            if (
                update.narrate is not None
                or update.tts_model is not None
                or update.tts_voice is not None
                or update.tts_style is not None
            ):
                opt_updates: dict[str, object] = {}
                if update.narrate is not None:
                    opt_updates["narrate"] = update.narrate
                if update.tts_model is not None:
                    opt_updates["tts_model"] = update.tts_model or None
                if update.tts_voice is not None:
                    opt_updates["tts_voice"] = update.tts_voice or None
                if update.tts_style is not None:
                    opt_updates["tts_style"] = update.tts_style or None
                record.options_json = current_opts.model_copy(update=opt_updates).model_dump(mode="json")
            record.updated_at = datetime.now(UTC)
            await session.commit()
            rt.plan = updated
            return updated

    async def prompt_plan(self, run_id: str, req: PlanPromptRequest) -> Plan:
        self._refresh_settings()
        async with self._session_factory() as session:
            record = await session.get(RunRecord, run_id)
            if record is None:
                raise RunNotFoundError(f"Run {run_id!r} not found.")
            if record.status not in {RunStatus.PENDING.value, RunStatus.PLANNED.value}:
                raise RunStateError(f"Cannot refine plan while run is in status {record.status!r}.")
            if record.plan_json is None:
                raise RunStateError("Run has no existing plan.")
            current = Plan.model_validate(record.plan_json)
            options = RunOptions.model_validate(record.options_json or {})
            rt = self._get_or_create_runtime(run_id)
            planner = self._build_planner(options)
            updated = await planner.refine_plan_with_prompt(
                plan=current,
                prompt=req.prompt,
                secret_keys=rt.vault.keys(),
                use_agent_test_data=req.use_agent_test_data,
                test_environment=options.test_environment,
            )
            record.plan_json = updated.model_dump(mode="json")
            if req.prompt.strip():
                next_opts = options.model_copy(update={"agent_prompt": req.prompt.strip()})
                record.options_json = next_opts.model_dump(mode="json")
            record.updated_at = datetime.now(UTC)
            await session.commit()
            rt.plan = updated
            return updated

    async def resolve_plan(self, run_id: str, req: PlanResolveRequest) -> Plan:
        self._refresh_settings()
        async with self._session_factory() as session:
            record = await session.get(RunRecord, run_id)
            if record is None:
                raise RunNotFoundError(f"Run {run_id!r} not found.")
            if record.status not in {RunStatus.PENDING.value, RunStatus.PLANNED.value}:
                raise RunStateError(f"Cannot resolve plan while run is in status {record.status!r}.")
            if record.plan_json is None:
                raise RunStateError("Run has no existing plan.")
            current = Plan.model_validate(record.plan_json)
            options = RunOptions.model_validate(record.options_json or {})
            rt = self._get_or_create_runtime(run_id)
            planner = self._build_planner(options)
            resolved = await planner.resolve_plan_issues(
                plan=current,
                doc_text=record.doc_text,
                secret_keys=rt.vault.keys(),
                test_environment=options.test_environment,
                step_id=req.step_id,
                issue_message=req.issue_message,
                prompt=req.prompt,
            )
            record.plan_json = resolved.model_dump(mode="json")
            record.updated_at = datetime.now(UTC)
            await session.commit()
            rt.plan = resolved
            return resolved

    async def scan_plan(self, run_id: str, req: PlanScanRequest | None = None) -> PlanScanResponse:
        self._refresh_settings()
        async with self._session_factory() as session:
            record = await session.get(RunRecord, run_id)
            if record is None:
                raise RunNotFoundError(f"Run {run_id!r} not found.")
            if record.status not in {RunStatus.PENDING.value, RunStatus.PLANNED.value}:
                raise RunStateError(f"Cannot scan plan while run is in status {record.status!r}.")
            if record.plan_json is None:
                raise RunStateError("Run has no existing plan.")
            current = Plan.model_validate(record.plan_json)
            if req is not None and (req.steps is not None or req.notes is not None):
                current = current.model_copy(
                    update={
                        "steps": (
                            [s.model_copy(update={"order": idx}) for idx, s in enumerate(req.steps, start=1)]
                            if req.steps is not None
                            else current.steps
                        ),
                        "notes": req.notes if req.notes is not None else current.notes,
                    }
                )
            options = RunOptions.model_validate(record.options_json or {})
            rt = self._get_or_create_runtime(run_id)
            planner = self._build_planner(options)
            scanned = await planner.scan_plan(
                plan=current,
                doc_text=record.doc_text,
                secret_keys=rt.vault.keys(),
                test_environment=options.test_environment,
            )
            record.plan_json = scanned.model_dump(mode="json")
            record.updated_at = datetime.now(UTC)
            await session.commit()
            rt.plan = scanned

            blocking_count = sum(1 for a in scanned.ambiguities if a.severity == "blocking")
            warning_count = sum(1 for a in scanned.ambiguities if a.severity == "warning")
            missing_data_count = len(scanned.missing_data_step_ids)
            has_issues = bool(blocking_count or warning_count or missing_data_count)
            if not has_issues:
                message = "There are no warnings — plan scan passed cleanly."
            else:
                parts: list[str] = []
                if blocking_count:
                    parts.append(f"{blocking_count} blocking error(s)")
                if warning_count:
                    parts.append(f"{warning_count} warning(s)")
                elif missing_data_count:
                    parts.append(f"{missing_data_count} field(s) missing input")
                message = f"Scan found {', '.join(parts)}."
            return PlanScanResponse(
                plan=scanned,
                blocking_count=blocking_count,
                warning_count=warning_count,
                missing_data_count=missing_data_count,
                has_issues=has_issues,
                message=message,
            )

    async def start_run(self, run_id: str) -> RunDetail:
        self._refresh_settings()
        detail = await self.get_run(run_id)
        if detail.plan is None:
            raise RunStateError(f"Run {run_id!r} has no plan.")
        if detail.status not in {RunStatus.PLANNED, RunStatus.PENDING}:
            raise RunStateError(f"Run {run_id!r} cannot start from status {detail.status.value!r}.")

        rt = self._get_or_create_runtime(run_id)
        if rt.task is not None and not rt.task.done():
            raise RunStateError(f"Run {run_id!r} is already running.")

        # Load the approved walkthrough script/plan directly into memory for Playwright execution
        in_memory_plan = rt.plan or detail.plan
        rt.plan = in_memory_plan

        async with self._session_factory() as session:
            record = await session.get(RunRecord, run_id)
            if record is not None and record.status in {RunStatus.PLANNED.value, RunStatus.PENDING.value}:
                record.status = RunStatus.EXPLORING.value
                record.updated_at = datetime.now(UTC)
                await session.commit()

        rt.task = asyncio.create_task(
            self._execute_background(run_id, in_memory_plan, detail.options),
            name=f"doc2video-{run_id}",
        )
        return await self.get_run(run_id)

    async def retry_run(self, run_id: str) -> RunDetail:
        """Retry a failed or cancelled run safely without creating duplicate tasks."""
        self._refresh_settings()
        detail = await self.get_run(run_id)
        if detail.plan is None:
            raise RunStateError(f"Run {run_id!r} has no plan to retry.")
        if detail.status not in {RunStatus.FAILED, RunStatus.CANCELLED}:
            raise RunStateError(
                f"Run {run_id!r} can only be retried from failed or cancelled status (current={detail.status.value!r})."
            )

        rt = self._get_or_create_runtime(run_id)
        if rt.task is not None and not rt.task.done():
            raise RunStateError(f"Run {run_id!r} already has an active background task.")

        rt.cancel_event.clear()
        rt.unpaused_event.set()
        rt.handoff_event.clear()
        rt.resume_payload = None
        rt.pre_pause_status = None
        rt.pause_active_cb = None
        rt.resume_active_cb = None
        rt.cancel_active_cb = None
        rt.history.clear()
        rt.terminal = False
        rt.plan = detail.plan

        run_dir = self._storage.run_dir(run_id)
        for stale_name in ("storyboard.json", "checkpoint_trace.json"):
            with contextlib.suppress(OSError):
                (run_dir / stale_name).unlink(missing_ok=True)
        for stale_take in run_dir.glob("take_*"):
            if stale_take.is_file():
                with contextlib.suppress(OSError):
                    stale_take.unlink(missing_ok=True)

        async with self._session_factory() as session:
            record = await session.get(RunRecord, run_id)
            if record is None:
                raise RunNotFoundError(f"Run {run_id!r} not found.")
            await session.execute(delete(StepLogRecord).where(StepLogRecord.run_id == run_id))
            await session.execute(delete(ArtifactRecord).where(ArtifactRecord.run_id == run_id))
            record.status = RunStatus.PLANNED.value
            record.error = None
            record.handoff_json = None
            record.storyboard_json = None
            record.updated_at = datetime.now(UTC)
            await session.commit()

        await self._publish_event(
            run_id,
            SSEEventMessage(
                event="run.status",
                run_id=run_id,
                data={"status": RunStatus.PLANNED.value, "retried": True},
            ),
        )
        return await self.start_run(run_id)

    async def pause_run(self, run_id: str) -> RunDetail:
        detail = await self.get_run(run_id)
        if detail.status == RunStatus.PAUSED:
            return detail
        if detail.status not in {
            RunStatus.PENDING,
            RunStatus.PLANNING,
            RunStatus.EXPLORING,
            RunStatus.COMPILING,
            RunStatus.RECORDING,
            RunStatus.REPAIRING,
        }:
            raise RunStateError(
                f"Run {run_id!r} cannot be paused from status {detail.status.value!r}."
            )
        rt = self._get_or_create_runtime(run_id)
        rt.pre_pause_status = detail.status
        rt.unpaused_event.clear()
        if rt.pause_active_cb is not None:
            with contextlib.suppress(Exception):
                rt.pause_active_cb()

        async with self._session_factory() as session:
            record = await session.get(RunRecord, run_id)
            if record is not None and record.status not in {
                RunStatus.COMPLETED.value,
                RunStatus.FAILED.value,
                RunStatus.CANCELLED.value,
            }:
                record.status = RunStatus.PAUSED.value
                record.updated_at = datetime.now(UTC)
                await session.commit()

        await self._publish_event(
            run_id,
            SSEEventMessage(
                event="run.status",
                run_id=run_id,
                data={"status": RunStatus.PAUSED.value},
            ),
        )
        return await self.get_run(run_id)

    async def cancel_run(self, run_id: str) -> RunDetail:
        await self.get_run(run_id)
        rt = self._get_or_create_runtime(run_id)
        rt.cancel_event.set()
        rt.unpaused_event.set()
        rt.handoff_event.set()
        if rt.cancel_active_cb is not None:
            with contextlib.suppress(Exception):
                rt.cancel_active_cb()

        if rt.task is not None and not rt.task.done():
            with contextlib.suppress(TimeoutError, Exception):
                await asyncio.wait_for(asyncio.shield(rt.task), timeout=1.5)

        status_changed = False
        async with self._session_factory() as session:
            record = await session.get(RunRecord, run_id)
            if record is not None and record.status not in {
                RunStatus.COMPLETED.value,
                RunStatus.FAILED.value,
                RunStatus.CANCELLED.value,
            }:
                record.status = RunStatus.CANCELLED.value
                record.error = "Run cancelled by user."
                record.handoff_json = None
                record.updated_at = datetime.now(UTC)
                await session.commit()
                status_changed = True

        if status_changed:
            await self._publish_event(
                run_id,
                SSEEventMessage(
                    event="run.status",
                    run_id=run_id,
                    data={"status": RunStatus.CANCELLED.value},
                ),
            )
            await self._publish_event(
                run_id,
                SSEEventMessage(
                    event="run.failed",
                    run_id=run_id,
                    data={"reason": "Run cancelled by user.", "cancelled": True},
                ),
            )
            self._mark_terminal(rt)
        return await self.get_run(run_id)

    async def resume_run(self, run_id: str, req: HandoffResumeRequest) -> RunDetail:
        detail = await self.get_run(run_id)
        rt = self._get_or_create_runtime(run_id)
        if detail.status == RunStatus.PAUSED:
            resumed_status = rt.pre_pause_status or RunStatus.EXPLORING
            rt.pre_pause_status = None
            if req.updated_credentials:
                rt.vault.register_many(req.updated_credentials)
            async with self._session_factory() as session:
                record = await session.get(RunRecord, run_id)
                if record is not None and record.status == RunStatus.PAUSED.value:
                    record.status = resumed_status.value
                    record.updated_at = datetime.now(UTC)
                    await session.commit()
            await self._publish_event(
                run_id,
                SSEEventMessage(
                    event="run.status",
                    run_id=run_id,
                    data={"status": resumed_status.value},
                ),
            )
            rt.unpaused_event.set()
            if rt.resume_active_cb is not None:
                with contextlib.suppress(Exception):
                    rt.resume_active_cb()
            return await self.get_run(run_id)

        if detail.status != RunStatus.WAITING_HANDOFF:
            raise RunStateError(
                f"Run {run_id!r} cannot resume from status {detail.status.value!r}."
            )
        rt.resume_payload = req
        if req.updated_credentials:
            rt.vault.register_many(req.updated_credentials)
        rt.unpaused_event.set()
        rt.handoff_event.set()
        return await self.get_run(run_id)

    async def subscribe(self, run_id: str) -> AsyncIterator[SSEEventMessage]:
        await self.get_run(run_id)  # Ensure 404 if missing
        rt = self._get_or_create_runtime(run_id)
        queue: asyncio.Queue[SSEEventMessage | None] = asyncio.Queue()
        for historical in list(rt.history):
            await queue.put(historical)
        if rt.terminal:
            await queue.put(None)
        else:
            rt.subscribers.add(queue)
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item
                if item.event in {"run.completed", "run.failed"}:
                    break
        finally:
            rt.subscribers.discard(queue)

    async def shutdown(self) -> None:
        tasks = [rt.task for rt in self._runtimes.values() if rt.task is not None and not rt.task.done()]
        for rt in self._runtimes.values():
            rt.cancel_event.set()
            rt.handoff_event.set()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _execute_background(self, run_id: str, plan: Plan, options: RunOptions) -> None:
        rt = self._get_or_create_runtime(run_id)
        artifact_dir = self._storage.run_dir(run_id)
        main_loop = asyncio.get_running_loop()

        async def _on_status_main(status: RunStatus, handoff: HandoffInfo | None) -> None:
            if rt.cancel_event.is_set() and status != RunStatus.CANCELLED:
                return
            if not rt.unpaused_event.is_set() and status not in {
                RunStatus.PAUSED,
                RunStatus.WAITING_HANDOFF,
                RunStatus.CANCELLED,
                RunStatus.FAILED,
                RunStatus.COMPLETED,
            }:
                rt.pre_pause_status = status
                return
            async with self._session_factory() as session:
                record = await session.get(RunRecord, run_id)
                if record is not None:
                    record.status = status.value
                    record.handoff_json = (
                        self._normalize_handoff_urls(run_id, handoff, artifact_dir).model_dump(mode="json")
                        if handoff is not None
                        else None
                    )
                    record.updated_at = datetime.now(UTC)
                    await session.commit()

        async def _on_event_main(msg: SSEEventMessage) -> None:
            clean_msg = self._rewrite_event_paths(run_id, msg, artifact_dir, rt.vault)
            await self._persist_step_event(run_id, clean_msg, artifact_dir)
            await self._publish_event(run_id, clean_msg)

        async def _wait_for_handoff_main(_info: HandoffInfo) -> HandoffResumeRequest | None:
            rt.handoff_event.clear()
            rt.resume_payload = None
            await rt.handoff_event.wait()
            if rt.cancel_event.is_set():
                return None
            return rt.resume_payload or HandoffResumeRequest()

        selector_cls = getattr(asyncio, "SelectorEventLoop", None)
        needs_proactor_thread = (
            sys.platform == "win32"
            and selector_cls is not None
            and isinstance(main_loop, selector_cls)
        )

        async def _run_supervisor(
            *,
            on_status: StatusSink,
            on_event: EventSink,
            wait_for_handoff: HandoffWaiter,
            cancel_event: asyncio.Event,
            pause_event: asyncio.Event | None = None,
        ) -> SupervisorOutcome:
            decision_client = self._build_decision_client(options)
            planner = self._build_planner(options)
            narration_engine = self._build_tts_engine(options) if options.narrate else None
            fallback_client, vision_fallback = self._build_vision_fallback(options)
            plan_min_steps = max(len(plan.steps) * 2 + 20, self._settings.max_steps_per_run)
            max_steps = options.max_steps_per_run or (
                max(plan_min_steps, 250)
                if options.record_whole_app
                else plan_min_steps
            )
            max_seconds = options.max_run_seconds or (
                max(self._settings.max_run_seconds, 1800)
                if options.record_whole_app
                else max(self._settings.max_run_seconds, 1200)
            )
            max_cost = (
                options.max_cost_usd
                if options.max_cost_usd is not None
                else (
                    max(self._settings.max_cost_usd, 10.0)
                    if options.record_whole_app
                    else self._settings.max_cost_usd
                )
            )
            try:
                async with BrowserService(
                    viewport_width=self._settings.viewport_width,
                    viewport_height=self._settings.viewport_height,
                    headless=options.headless and self._settings.headless,
                ) as browser_svc:
                    supervisor = Supervisor(
                        browser=browser_svc,
                        decision_client=decision_client,
                        vault=rt.vault,
                        thresholds=self._settings.thresholds,
                        allowed_domains=self._settings.allowed_domains,
                        budgets=Budgets(
                            max_attempts_per_step=self._settings.max_attempts_per_step,
                            max_steps_per_run=max_steps,
                            max_run_seconds=max_seconds,
                            max_cost_usd=max_cost,
                            max_retakes=self._settings.max_retakes,
                            max_replans=max(self._settings.max_replans, 10),
                        ),
                        fallback=vision_fallback,
                        fps=options.fps or self._settings.screencast_fps,
                        convert_mp4=options.convert_mp4 or options.narrate,
                        narrate=options.narrate,
                        narration_engine=narration_engine,
                        narration_overrides=options.narration_script,
                        tts_voice=options.tts_voice or self._settings.gemini_tts_voice,
                        tts_style=options.tts_style or self._settings.gemini_tts_style,
                        capture_screenshots=False,
                        normal_speed=True,
                        use_vision_fallback=False,
                        on_event=on_event,
                        on_status=on_status,
                        wait_for_handoff=wait_for_handoff,
                        cancel_event=cancel_event,
                        pause_event=pause_event,
                        planner=planner,
                        adaptive_replan=options.adaptive_replan,
                        slow_threshold_ms=self._settings.slow_network_ms_threshold,
                        segment_by_chapter=options.segment_by_chapter,
                    )
                    return await supervisor.execute(
                        run_id=run_id,
                        plan=plan,
                        artifact_dir=artifact_dir,
                    )
            finally:
                with contextlib.suppress(Exception):
                    await decision_client.aclose()
                if fallback_client is not None:
                    with contextlib.suppress(Exception):
                        await fallback_client.aclose()

        def _run_in_proactor_thread() -> SupervisorOutcome:
            loop_factory = cast(
                Callable[[], asyncio.AbstractEventLoop],
                getattr(asyncio, "ProactorEventLoop", asyncio.new_event_loop),
            )
            worker_loop = loop_factory()
            asyncio.set_event_loop(worker_loop)

            async def _worker_entry() -> SupervisorOutcome:
                worker_cancel = asyncio.Event()
                worker_unpaused = asyncio.Event()
                if rt.cancel_event.is_set():
                    worker_cancel.set()
                if rt.unpaused_event.is_set():
                    worker_unpaused.set()

                async def _bridged_status(status: RunStatus, handoff: HandoffInfo | None) -> None:
                    await asyncio.wrap_future(
                        asyncio.run_coroutine_threadsafe(_on_status_main(status, handoff), main_loop)
                    )

                async def _bridged_event(msg: SSEEventMessage) -> None:
                    await asyncio.wrap_future(
                        asyncio.run_coroutine_threadsafe(_on_event_main(msg), main_loop)
                    )

                async def _bridged_handoff(info: HandoffInfo) -> HandoffResumeRequest | None:
                    return await asyncio.wrap_future(
                        asyncio.run_coroutine_threadsafe(_wait_for_handoff_main(info), main_loop)
                    )

                worker_task = asyncio.create_task(
                    _run_supervisor(
                        on_status=_bridged_status,
                        on_event=_bridged_event,
                        wait_for_handoff=_bridged_handoff,
                        cancel_event=worker_cancel,
                        pause_event=worker_unpaused,
                    )
                )

                def _cancel_worker() -> None:
                    with contextlib.suppress(RuntimeError):
                        worker_loop.call_soon_threadsafe(worker_cancel.set)
                        worker_loop.call_soon_threadsafe(worker_unpaused.set)
                        worker_loop.call_soon_threadsafe(worker_task.cancel)

                def _pause_worker() -> None:
                    with contextlib.suppress(RuntimeError):
                        worker_loop.call_soon_threadsafe(worker_unpaused.clear)

                def _resume_worker() -> None:
                    with contextlib.suppress(RuntimeError):
                        worker_loop.call_soon_threadsafe(worker_unpaused.set)

                async def _watch_cancel_on_main() -> None:
                    await rt.cancel_event.wait()
                    _cancel_worker()

                cancel_watcher = asyncio.run_coroutine_threadsafe(_watch_cancel_on_main(), main_loop)

                rt.cancel_active_cb = _cancel_worker
                rt.pause_active_cb = _pause_worker
                rt.resume_active_cb = _resume_worker
                try:
                    return await worker_task
                finally:
                    rt.cancel_active_cb = None
                    rt.pause_active_cb = None
                    rt.resume_active_cb = None
                    cancel_watcher.cancel()

            try:
                return worker_loop.run_until_complete(_worker_entry())
            finally:
                worker_loop.close()

        try:
            if needs_proactor_thread:
                # uvicorn --reload on Windows uses SelectorEventLoop, which lacks subprocess support for Playwright
                outcome = await asyncio.to_thread(_run_in_proactor_thread)
            else:
                supervisor_task = asyncio.create_task(
                    _run_supervisor(
                        on_status=_on_status_main,
                        on_event=_on_event_main,
                        wait_for_handoff=_wait_for_handoff_main,
                        cancel_event=rt.cancel_event,
                        pause_event=rt.unpaused_event,
                    )
                )
                rt.cancel_active_cb = lambda: (supervisor_task.cancel(), None)[1]
                rt.pause_active_cb = rt.unpaused_event.clear
                rt.resume_active_cb = rt.unpaused_event.set
                try:
                    outcome = await supervisor_task
                finally:
                    rt.cancel_active_cb = None
                    rt.pause_active_cb = None
                    rt.resume_active_cb = None

            async with self._session_factory() as session:
                record = await session.get(RunRecord, run_id)
                if record is not None:
                    final_status = (
                        RunStatus.CANCELLED if rt.cancel_event.is_set() else outcome.status
                    )
                    record.status = final_status.value
                    record.plan_json = outcome.plan.model_dump(mode="json")
                    record.storyboard_json = (
                        outcome.storyboard.model_dump(mode="json") if outcome.storyboard else None
                    )
                    record.error = (
                        outcome.error or "Run cancelled by user."
                        if final_status == RunStatus.CANCELLED
                        else outcome.error
                    )
                    record.handoff_json = None
                    record.updated_at = datetime.now(UTC)

                    # Index artifacts on disk
                    for art in self._storage.list_artifacts(run_id):
                        session.add(
                            ArtifactRecord(
                                run_id=run_id,
                                name=art.name,
                                kind=art.kind,
                                rel_path=art.path,
                                size_bytes=art.size_bytes,
                            )
                        )
                    await session.commit()
        except asyncio.CancelledError:
            if not rt.cancel_event.is_set():
                raise
            async with self._session_factory() as session:
                record = await session.get(RunRecord, run_id)
                if record is not None and record.status not in {
                    RunStatus.COMPLETED.value,
                    RunStatus.FAILED.value,
                    RunStatus.CANCELLED.value,
                }:
                    record.status = RunStatus.CANCELLED.value
                    record.error = "Run cancelled by user."
                    record.handoff_json = None
                    record.updated_at = datetime.now(UTC)
                    await session.commit()
            await self._publish_event(
                run_id,
                SSEEventMessage(
                    event="run.status",
                    run_id=run_id,
                    data={"status": RunStatus.CANCELLED.value},
                ),
            )
            await self._publish_event(
                run_id,
                SSEEventMessage(
                    event="run.failed",
                    run_id=run_id,
                    data={"reason": "Run cancelled by user.", "cancelled": True},
                ),
            )
        except Exception as exc:
            if rt.cancel_event.is_set():
                async with self._session_factory() as session:
                    record = await session.get(RunRecord, run_id)
                    if record is not None and record.status not in {
                        RunStatus.COMPLETED.value,
                        RunStatus.FAILED.value,
                        RunStatus.CANCELLED.value,
                    }:
                        record.status = RunStatus.CANCELLED.value
                        record.error = "Run cancelled by user."
                        record.handoff_json = None
                        record.updated_at = datetime.now(UTC)
                        await session.commit()
                return
            raw_msg = str(exc).strip() or f"{type(exc).__name__}: background execution failed"
            redacted = rt.vault.redact(raw_msg)
            logger.exception("Background run %s failed unexpectedly: %s", run_id, redacted)
            async with self._session_factory() as session:
                record = await session.get(RunRecord, run_id)
                if record is not None:
                    record.status = RunStatus.FAILED.value
                    record.error = redacted
                    record.updated_at = datetime.now(UTC)
                    await session.commit()
            await self._publish_event(
                run_id,
                SSEEventMessage(event="run.failed", run_id=run_id, data={"error": redacted}),
            )
        finally:
            self._mark_terminal(rt)

    async def _persist_step_event(
        self,
        run_id: str,
        msg: SSEEventMessage,
        artifact_dir: Path,
    ) -> None:
        if msg.event not in {"step.started", "step.decision", "step.action", "step.verified", "step.failed"}:
            return
        if not msg.step_id:
            return
        status_map = {
            "step.started": StepStatus.STARTED,
            "step.decision": StepStatus.DECIDED,
            "step.action": StepStatus.ACTED,
            "step.verified": StepStatus.VERIFIED,
            "step.failed": StepStatus.FAILED,
        }
        status = status_map[msg.event]
        phase = str(msg.data.get("phase", "explore"))
        order = int(msg.data.get("order", 1))
        title = str(msg.data.get("title", msg.step_id))
        action = str(msg.data["action"]) if msg.data.get("action") is not None else None
        confidence = (
            float(msg.data["confidence"])
            if msg.data.get("confidence") is not None
            else (float(msg.data["score"]) if msg.data.get("score") is not None else None)
        )
        used_fallback = bool(msg.data.get("used_fallback", False))
        raw_shot = msg.data.get("screenshot")
        shot_rel = _to_rel_path(str(raw_shot), artifact_dir) if raw_shot else None
        err = str(msg.data["error"]) if msg.data.get("error") is not None else None

        async with self._session_factory() as session:
            session.add(
                StepLogRecord(
                    run_id=run_id,
                    step_id=msg.step_id,
                    order=order,
                    title=title,
                    phase=phase,
                    status=status.value,
                    action=action,
                    confidence=confidence,
                    used_fallback=used_fallback,
                    screenshot_path=shot_rel,
                    error=err,
                    timestamp=msg.timestamp,
                )
            )
            await session.commit()

    async def _publish_event(self, run_id: str, msg: SSEEventMessage) -> None:
        rt = self._get_or_create_runtime(run_id)
        rt.history.append(msg)
        for q in list(rt.subscribers):
            await q.put(msg)

    def _mark_terminal(self, rt: _RunRuntime) -> None:
        rt.terminal = True
        for q in list(rt.subscribers):
            q.put_nowait(None)

    def _build_planner(self, options: RunOptions) -> Planner:
        if self._planner_factory is not None:
            return self._planner_factory(options)
        openai_key = self._settings.resolved_openai_key()
        if options.use_stub or self._settings.use_stub_clients or not openai_key:
            return StubPlanner()
        resp_client = OpenAIResponsesClient(api_key=openai_key)
        return OpenAIPlanner(
            resp_client,
            default_model=self._settings.planner_model,
            basic_fallback_model=self._settings.basic_planner_fallback_model,
            complex_model=self._settings.complex_planner_model,
        )

    async def _discover_app_safe(
        self,
        *,
        target_url: str,
        vault: SecretVault,
        options: RunOptions,
    ) -> AppDiscoveryMap | None:
        """Discover same-domain routes & baseline performance for whole-app mode without failing run creation."""

        async def _discover_coro() -> AppDiscoveryMap:
            async with BrowserService(
                viewport_width=self._settings.viewport_width,
                viewport_height=self._settings.viewport_height,
                headless=options.headless and self._settings.headless,
            ) as browser_svc:
                storage_state: dict[str, object] | None = None
                if vault.has("username") or vault.has("password"):
                    with contextlib.suppress(Exception):
                        raw = await browser_svc.login_off_camera(login_url=target_url, vault=vault)
                        storage_state = dict(raw)
                discovery = AppDiscoveryService(
                    browser=browser_svc,
                    allowed_domains=self._settings.allowed_domains,
                    slow_threshold_ms=self._settings.slow_network_ms_threshold,
                )
                return await discovery.discover(
                    target_url=target_url,
                    storage_state=storage_state,
                    max_routes=options.max_discovery_routes,
                )

        try:
            main_loop = asyncio.get_running_loop()
            selector_cls = getattr(asyncio, "SelectorEventLoop", None)
            if (
                sys.platform == "win32"
                and selector_cls is not None
                and isinstance(main_loop, selector_cls)
            ):
                loop_factory = cast(
                    Callable[[], asyncio.AbstractEventLoop],
                    getattr(asyncio, "ProactorEventLoop", asyncio.new_event_loop),
                )

                def _thread_run() -> AppDiscoveryMap:
                    worker_loop = loop_factory()
                    asyncio.set_event_loop(worker_loop)
                    try:
                        return worker_loop.run_until_complete(_discover_coro())
                    finally:
                        worker_loop.close()

                return await asyncio.to_thread(_thread_run)
            return await _discover_coro()
        except Exception as exc:
            logger.warning("Whole-app discovery skipped (%s); continuing with doc-based plan.", exc)
            return None

    def _build_decision_client(self, options: RunOptions) -> DecisionClient:
        if self._decision_client_factory is not None:
            return self._decision_client_factory(options)
        if options.use_stub or self._settings.use_stub_clients or options.decision_provider == "stub":
            return StubDecisionClient()
        if options.decision_provider == "openai":
            openai_key = self._settings.resolved_openai_key()
            if openai_key:
                return OpenAIDecisionsClient(
                    api_key=openai_key,
                    model=self._settings.decisions_model,
                )
        ts_key = self._settings.resolved_typesafe_key()
        if ts_key:
            return JevClient(
                api_key=ts_key,
                base_url=self._settings.typesafe_base_url,
                model=self._settings.jev_model,
            )
        return StubDecisionClient()

    def _build_tts_engine(self, options: RunOptions) -> TTSEngine:
        if self._tts_engine_factory is not None:
            return self._tts_engine_factory(options)
        return create_tts_engine(self._settings, options)

    def _build_vision_fallback(
        self, options: RunOptions
    ) -> tuple[OpenAIResponsesClient | None, VisionFallback | None]:
        if options.use_stub or self._settings.use_stub_clients:
            return None, None
        openai_key = self._settings.resolved_openai_key()
        if not openai_key:
            return None, None
        client = OpenAIResponsesClient(api_key=openai_key)
        return client, OpenAIVisionFallback(client, model=self._settings.fallback_model)

    def _normalize_handoff_urls(
        self, run_id: str, handoff: HandoffInfo, artifact_dir: Path
    ) -> HandoffInfo:
        if not handoff.screenshot_url:
            return handoff
        rel = _to_rel_path(handoff.screenshot_url, artifact_dir)
        url = rel if rel.startswith("/runs/") else f"/runs/{run_id}/artifacts/{rel}"
        return handoff.model_copy(update={"screenshot_url": url})

    def _rewrite_event_paths(
        self,
        run_id: str,
        msg: SSEEventMessage,
        artifact_dir: Path,
        vault: SecretVault,
    ) -> SSEEventMessage:
        data = vault.redact_obj(dict(msg.data))
        if isinstance(data.get("screenshot"), str):
            rel = _to_rel_path(data["screenshot"], artifact_dir)
            if not rel.startswith("/runs/"):
                data["screenshot_url"] = f"/runs/{run_id}/artifacts/{rel}"
                data["screenshot"] = data["screenshot_url"]
        if isinstance(data.get("handoff"), dict) and isinstance(data["handoff"].get("screenshot_url"), str):
            h_rel = _to_rel_path(data["handoff"]["screenshot_url"], artifact_dir)
            if not h_rel.startswith("/runs/"):
                data["handoff"] = {
                    **data["handoff"],
                    "screenshot_url": f"/runs/{run_id}/artifacts/{h_rel}",
                }
        return msg.model_copy(update={"data": data})

    def _record_to_detail(self, record: RunRecord) -> RunDetail:
        plan = Plan.model_validate(record.plan_json) if record.plan_json else None
        storyboard = Storyboard.model_validate(record.storyboard_json) if record.storyboard_json else None
        handoff = HandoffInfo.model_validate(record.handoff_json) if record.handoff_json else None
        options = RunOptions.model_validate(record.options_json or {})

        steps = [
            StepLogEntry(
                step_id=s.step_id,
                order=s.order,
                title=s.title,
                phase=s.phase,
                status=StepStatus(s.status),
                action=s.action,
                confidence=s.confidence,
                used_fallback=s.used_fallback,
                screenshot_url=(
                    s.screenshot_path
                    if s.screenshot_path and s.screenshot_path.startswith("/runs/")
                    else (f"/runs/{record.id}/artifacts/{s.screenshot_path}" if s.screenshot_path else None)
                ),
                error=s.error,
                timestamp=s.timestamp,
            )
            for s in record.step_logs
        ]

        artifacts = [
            ArtifactInfo(
                name=a.name,
                kind=a.kind,
                path=a.rel_path,
                url=f"/runs/{record.id}/artifacts/{a.rel_path}",
                size_bytes=a.size_bytes,
            )
            for a in record.artifacts
        ]
        if not artifacts:
            artifacts = self._storage.list_artifacts(record.id)

        provider = options.decision_provider or (
            "stub"
            if (options.use_stub or self._settings.use_stub_clients)
            else ("jev" if self._settings.resolved_typesafe_key() else "stub")
        )
        decision_model = (
            "stub-rule-1"
            if provider == "stub"
            else (self._settings.decisions_model if provider == "openai" else self._settings.jev_model)
        )
        model_info = RunModelInfo(
            planner_model=plan.model_used if plan is not None else self._settings.planner_model,
            complex_planner_model=self._settings.complex_planner_model,
            decision_provider=provider,
            decision_model=decision_model,
            fallback_model=self._settings.fallback_model,
            tts_model=(options.tts_model or self._settings.gemini_tts_model) if options.narrate else None,
            tts_voice=(options.tts_voice or self._settings.gemini_tts_voice) if options.narrate else None,
        )

        return RunDetail(
            id=record.id,
            status=RunStatus(record.status),
            target_url=record.target_url,
            doc_filename=record.doc_filename,
            options=options,
            plan=plan,
            storyboard=storyboard,
            steps=steps,
            artifacts=artifacts,
            handoff=handoff,
            model_info=model_info,
            error=record.error,
            created_at=record.created_at,
            updated_at=record.updated_at,
        )


def _to_rel_path(raw_path: str, artifact_dir: Path) -> str:
    if raw_path.startswith("/runs/"):
        return raw_path
    p = Path(raw_path)
    try:
        return p.resolve().relative_to(artifact_dir.resolve()).as_posix()
    except ValueError:
        return p.as_posix().lstrip("/")
