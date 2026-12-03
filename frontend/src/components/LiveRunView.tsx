import { useState } from "react";
import { artifactUrl, cancelRun, resumeRun } from "../api/client";
import { useRunEvents } from "../hooks/useRunEvents";
import type { RunDetail, SSEEventMessage } from "../types";

interface LiveRunViewProps {
  run: RunDetail;
  onRefresh: () => void;
  onViewResults: () => void;
}

function confidenceBadgeClass(conf: number): string {
  if (conf >= 0.75) return "bg-emerald-500/20 text-emerald-300 border-emerald-500/40";
  if (conf >= 0.5) return "bg-amber-500/20 text-amber-300 border-amber-500/40";
  return "bg-rose-500/20 text-rose-300 border-rose-500/40";
}

export function LiveRunView({ run, onRefresh, onViewResults }: LiveRunViewProps) {
  const isTerminal = run.status === "completed" || run.status === "failed" || run.status === "cancelled";
  const { events, connected, latestScreenshot } = useRunEvents(run.id, !isTerminal);
  const [busyAction, setBusyAction] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);

  const handoffEvent = [...events].reverse().find((e) => e.event === "handoff.required");
  const activeHandoff = run.handoff ?? (
    handoffEvent
      ? {
          reason: String(handoffEvent.data.reason ?? "Human handoff required"),
          step_id: handoffEvent.step_id,
          screenshot_url: typeof handoffEvent.data.screenshot === "string" ? handoffEvent.data.screenshot : null,
          instructions: "Resolve the prompt or confirm the action, then click Resume.",
        }
      : null
  );

  const showHandoffBanner = run.status === "waiting_handoff" || Boolean(handoffEvent && !isTerminal);

  const handleCancel = async () => {
    setActionError(null);
    setBusyAction(true);
    try {
      await cancelRun(run.id);
      onRefresh();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Cancel failed");
    } finally {
      setBusyAction(false);
    }
  };

  const handleResume = async () => {
    setActionError(null);
    setBusyAction(true);
    try {
      const confirmIds = activeHandoff?.step_id ? [activeHandoff.step_id] : [];
      await resumeRun(run.id, confirmIds);
      onRefresh();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Resume failed");
    } finally {
      setBusyAction(false);
    }
  };

  const displayScreenshot =
    latestScreenshot ??
    [...run.steps].reverse().find((s) => s.screenshot_url)?.screenshot_url ??
    activeHandoff?.screenshot_url ??
    null;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
        <div>
          <div className="flex items-center gap-2">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Live Execution
            </span>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium ${
                connected ? "bg-emerald-500/20 text-emerald-300" : "bg-slate-800 text-slate-300"
              }`}
            >
              <span className={`h-1.5 w-1.5 rounded-full ${connected ? "bg-emerald-400 animate-pulse" : "bg-slate-400"}`} />
              {connected ? "SSE Connected" : "Stream Idle"}
            </span>
          </div>
          <h2 className="mt-1 text-xl font-semibold text-white">
            Run {run.id} — <span className="text-blue-400">{run.status}</span>
          </h2>
        </div>

        <div className="flex items-center gap-2">
          {!isTerminal && (
            <button
              type="button"
              onClick={handleCancel}
              disabled={busyAction}
              className="rounded-lg border border-rose-500/40 bg-rose-950/60 px-4 py-2 text-sm font-medium text-rose-200 hover:bg-rose-900/60 disabled:opacity-60"
            >
              Cancel Run
            </button>
          )}
          {run.status === "completed" && (
            <button
              type="button"
              onClick={onViewResults}
              className="rounded-lg bg-emerald-600 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-500"
            >
              View Video & Report
            </button>
          )}
        </div>
      </div>

      {actionError && (
        <div role="alert" className="rounded-lg border border-rose-500/40 bg-rose-950/60 px-4 py-2 text-sm text-rose-200">
          {actionError}
        </div>
      )}

      {showHandoffBanner && activeHandoff && (
        <div
          role="region"
          aria-label="Handoff required"
          className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-amber-500/50 bg-amber-950/50 p-5"
        >
          <div>
            <h3 className="text-base font-semibold text-amber-200">Human Handoff Required</h3>
            <p className="mt-1 text-sm text-amber-100">{activeHandoff.reason}</p>
            <p className="mt-0.5 text-xs text-amber-300/80">{activeHandoff.instructions}</p>
          </div>
          <button
            type="button"
            onClick={handleResume}
            disabled={busyAction}
            className="rounded-xl bg-amber-500 px-4 py-2 text-sm font-semibold text-slate-950 hover:bg-amber-400 disabled:opacity-60"
          >
            Resume Run
          </button>
        </div>
      )}

      <div className="grid gap-5 lg:grid-cols-[1.4fr_1fr]">
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
          <h3 className="mb-3 text-sm font-semibold uppercase tracking-wider text-slate-400">
            Step Timeline & Events
          </h3>
          <div className="space-y-2.5 max-h-[460px] overflow-y-auto pr-1">
            {events.length === 0 && run.steps.length === 0 && (
              <p className="text-sm text-slate-400">Waiting for explorer events...</p>
            )}
            {events.map((evt: SSEEventMessage, idx: number) => {
              const conf =
                typeof evt.data.confidence === "number"
                  ? evt.data.confidence
                  : typeof evt.data.score === "number"
                  ? evt.data.score
                  : null;
              return (
                <div
                  key={`${evt.event}-${idx}`}
                  className="flex items-start justify-between gap-3 rounded-xl border border-slate-800 bg-slate-950/70 px-3.5 py-2.5"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-xs text-blue-300">
                        {evt.event}
                      </span>
                      {evt.step_id && (
                        <span className="text-xs font-medium text-slate-300">{evt.step_id}</span>
                      )}
                      {Boolean(evt.data.phase) && (
                        <span className="text-xs text-slate-500">({String(evt.data.phase)})</span>
                      )}
                    </div>
                    <p className="mt-1 truncate text-xs text-slate-400">
                      {String(
                        evt.data.title ??
                          evt.data.action ??
                          evt.data.status ??
                          evt.data.reason ??
                          evt.data.error ??
                          ""
                      )}
                    </p>
                  </div>

                  {conf !== null && (
                    <span
                      className={`shrink-0 rounded-full border px-2.5 py-0.5 text-xs font-semibold ${confidenceBadgeClass(
                        conf
                      )}`}
                    >
                      {(conf * 100).toFixed(0)}%
                    </span>
                  )}
                </div>
              );
            })}
            {events.length === 0 &&
              run.steps.map((s, idx) => (
                <div
                  key={`${s.step_id}-${idx}`}
                  className="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-950/70 px-3.5 py-2.5"
                >
                  <div>
                    <span className="font-mono text-xs text-blue-300">{s.status}</span>
                    <p className="text-xs text-slate-300">{s.title}</p>
                  </div>
                  {s.confidence !== null && (
                    <span
                      className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${confidenceBadgeClass(
                        s.confidence
                      )}`}
                    >
                      {(s.confidence * 100).toFixed(0)}%
                    </span>
                  )}
                </div>
              ))}
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
          <h3 className="mb-3 text-sm font-semibold uppercase tracking-wider text-slate-400">
            Latest Masked Screenshot
          </h3>
          {displayScreenshot ? (
            <img
              src={artifactUrl(displayScreenshot)}
              alt="Latest execution frame"
              className="w-full rounded-xl border border-slate-800 bg-slate-950 object-contain"
            />
          ) : (
            <div className="flex h-64 items-center justify-center rounded-xl border border-dashed border-slate-800 bg-slate-950 text-xs text-slate-500">
              No screenshot captured yet
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
