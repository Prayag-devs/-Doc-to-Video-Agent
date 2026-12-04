"""Background asyncio run execution behind a RunExecutor interface."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from gemini_audio_pipeline import TTSEngine
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from app.agents.planner import OpenAIPlanner, Planner, StubPlanner
from app.agents.supervisor import Supervisor
from app.core.allowlist import validate_url_allowed
from app.core.budgets import Budgets
from app.core.config import Settings
from app.core.logging import get_logger
from app.db.models import ArtifactRecord, RunRecord, StepLogRecord
from app.models.plan import Plan, PlanUpdateRequest
from app.models.run import (
    ArtifactInfo,
    HandoffInfo,
    HandoffResumeRequest,
    RunDetail,
    RunOptions,
    RunStatus,
    SSEEventMessage,
    StepLogEntry,
    StepStatus,
)
from app.models.storyboard import Storyboard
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
    """In-memory per-run secrets, cancellation/handoff signals, and SSE fanout queues."""

    vault: SecretVault
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    handoff_event: asyncio.Event = field(default_factory=asyncio.Event)
    resume_payload: HandoffResumeRequest | None = None
    history: list[SSEEventMessage] = field(default_factory=list)
    subscribers: set[asyncio.Queue[SSEEventMessage | None]] = field(default_factory=set)
    task: asyncio.Task[None] | None = None
    terminal: bool = False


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
    async def start_run(self, run_id: str) -> RunDetail:
        """Launch asynchronous Explore -> Compile -> Replay execution."""

    @abstractmethod
    async def cancel_run(self, run_id: str) -> RunDetail:
        """Cancel a running or paused run."""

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
    ) -> None:
        self._settings = settings
        self._session_factory = session_factory
        self._storage = storage
        self._decision_client_factory = decision_client_factory
        self._planner_factory = planner_factory
        self._tts_engine_factory = tts_engine_factory
        self._runtimes: dict[str, _RunRuntime] = {}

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
        validate_url_allowed(target_url, self._settings.allowed_domains)
        parsed_doc = parse_document(doc_bytes, doc_filename)

        run_id = f"run-{uuid.uuid4().hex[:12]}"
        vault = SecretVault(credentials)
        rt = _RunRuntime(vault=vault)
        self._runtimes[run_id] = rt

        planner = self._build_planner(options)
        plan = await planner.build_plan(
            parsed_doc,
            target_url=target_url,
            secret_keys=vault.keys(),
            requires_auth=bool(credentials),
        )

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
            updated = current.model_copy(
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
            record.plan_json = updated.model_dump(mode="json")
            if (
                update.narrate is not None
                or update.tts_model is not None
                or update.tts_voice is not None
                or update.tts_style is not None
            ):
                current_opts = RunOptions.model_validate(record.options_json or {})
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
            return updated

    async def start_run(self, run_id: str) -> RunDetail:
        detail = await self.get_run(run_id)
        if detail.plan is None:
            raise RunStateError(f"Run {run_id!r} has no plan.")
        if detail.status not in {RunStatus.PLANNED, RunStatus.PENDING}:
            raise RunStateError(f"Run {run_id!r} cannot start from status {detail.status.value!r}.")

        rt = self._get_or_create_runtime(run_id)
        if rt.task is not None and not rt.task.done():
            raise RunStateError(f"Run {run_id!r} is already running.")

        rt.task = asyncio.create_task(
            self._execute_background(run_id, detail.plan, detail.options),
            name=f"doc2video-{run_id}",
        )
        return await self.get_run(run_id)

    async def cancel_run(self, run_id: str) -> RunDetail:
        detail = await self.get_run(run_id)
        rt = self._get_or_create_runtime(run_id)
        rt.cancel_event.set()
        rt.handoff_event.set()

        if rt.task is None or rt.task.done():
            async with self._session_factory() as session:
                record = await session.get(RunRecord, run_id)
                if record is not None and record.status not in {
                    RunStatus.COMPLETED.value,
                    RunStatus.FAILED.value,
                    RunStatus.CANCELLED.value,
                }:
                    record.status = RunStatus.CANCELLED.value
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
            self._mark_terminal(rt)
        return await self.get_run(run_id) if detail else detail

    async def resume_run(self, run_id: str, req: HandoffResumeRequest) -> RunDetail:
        detail = await self.get_run(run_id)
        if detail.status != RunStatus.WAITING_HANDOFF:
            raise RunStateError(f"Run {run_id!r} is not waiting for handoff (status={detail.status.value}).")
        rt = self._get_or_create_runtime(run_id)
        rt.resume_payload = req
        if req.updated_credentials:
            rt.vault.register_many(req.updated_credentials)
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
        decision_client = self._build_decision_client(options)
        artifact_dir = self._storage.run_dir(run_id)

        async def _on_status(status: RunStatus, handoff: HandoffInfo | None) -> None:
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

        async def _on_event(msg: SSEEventMessage) -> None:
            clean_msg = self._rewrite_event_paths(run_id, msg, artifact_dir, rt.vault)
            await self._persist_step_event(run_id, clean_msg, artifact_dir)
            await self._publish_event(run_id, clean_msg)

        async def _wait_for_handoff(_info: HandoffInfo) -> HandoffResumeRequest | None:
            rt.handoff_event.clear()
            rt.resume_payload = None
            await rt.handoff_event.wait()
            if rt.cancel_event.is_set():
                return None
            return rt.resume_payload or HandoffResumeRequest()

        try:
            narration_engine = self._build_tts_engine(options) if options.narrate else None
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
                        max_steps_per_run=self._settings.max_steps_per_run,
                        max_run_seconds=self._settings.max_run_seconds,
                        max_cost_usd=self._settings.max_cost_usd,
                        max_retakes=self._settings.max_retakes,
                    ),
                    fps=options.fps or self._settings.screencast_fps,
                    convert_mp4=options.convert_mp4 or options.narrate,
                    narrate=options.narrate,
                    narration_engine=narration_engine,
                    narration_overrides=options.narration_script,
                    tts_voice=options.tts_voice or self._settings.gemini_tts_voice,
                    tts_style=options.tts_style or self._settings.gemini_tts_style,
                    on_event=_on_event,
                    on_status=_on_status,
                    wait_for_handoff=_wait_for_handoff,
                    cancel_event=rt.cancel_event,
                )
                outcome = await supervisor.execute(
                    run_id=run_id,
                    plan=plan,
                    artifact_dir=artifact_dir,
                )

                async with self._session_factory() as session:
                    record = await session.get(RunRecord, run_id)
                    if record is not None:
                        record.status = outcome.status.value
                        record.plan_json = outcome.plan.model_dump(mode="json")
                        record.storyboard_json = (
                            outcome.storyboard.model_dump(mode="json") if outcome.storyboard else None
                        )
                        record.error = outcome.error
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
        except Exception as exc:
            redacted = rt.vault.redact(str(exc))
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
            with contextlib.suppress(Exception):
                await decision_client.aclose()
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
            complex_model=self._settings.complex_planner_model,
        )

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
