import { useRef, useState } from "react";
import { artifactUrl, cancelRun, pauseRun, resumeRun } from "../api/client";
import { useRunEvents } from "../hooks/useRunEvents";
import type { HandoffInfo, RunDetail, RunStatus, SSEEventMessage } from "../types";

interface LiveRunViewProps {
  run: RunDetail;
  onRefresh: () => void;
  onViewResults: () => void;
  onGoToPlanStep?: (stepId: string) => void;
}

interface ErrorEntry {
  id: string;
  stepId: string | null;
  stepLabel: string;
  phase: string;
  summary: string;
  missingDetails: string[];
  detail: string | null;
  hint: string | null;
  timestamp: string | null;
}

function confidenceBadgeClass(conf: number): string {
  if (conf >= 0.75) {
    return "border-emerald-300 bg-emerald-50 text-emerald-700 dark:border-emerald-500/40 dark:bg-emerald-950/40 dark:text-emerald-300";
  }
  if (conf >= 0.5) {
    return "border-amber-300 bg-amber-50 text-amber-700 dark:border-amber-500/40 dark:bg-amber-950/40 dark:text-amber-300";
  }
  return "border-rose-300 bg-rose-50 text-rose-700 dark:border-rose-500/40 dark:bg-rose-950/40 dark:text-rose-300";
}

function formatReadableError(raw: string): {
  summary: string;
  missingDetails: string[];
  detail: string | null;
  hint: string | null;
} {
  const trimmed = raw.trim();
  const lines = trimmed
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  const firstLine = lines[0] ?? trimmed;
  const waitingLine = lines.find((l) => l.startsWith("- waiting for ") || l.startsWith("waiting for "));
  let summary = waitingLine ? `${firstLine} (${waitingLine.replace(/^- /, "")})` : firstLine;
  const verifyNamedMatch = firstLine.match(
    /^Verification failed for "([^"]+)"(?:\s+[—-]\s+expected:\s+(.+?))?\s+at\s+https?:\/\/[^\s(]+/i,
  );
  if (verifyNamedMatch?.[1]) {
    const title = verifyNamedMatch[1].trim();
    const expected = verifyNamedMatch[2]?.trim();
    summary = expected ? `Expected "${expected}" for "${title}"` : `Check "${title}" did not complete`;
  } else if (/^Verification failed at https?:\/\/[^\s(]+/i.test(firstLine)) {
    summary = "Expected page transition or result was not detected after this step.";
  }
  const extraLines = lines.slice(1).filter((l) => l !== waitingLine);
  const detail = extraLines.length > 0 ? extraLines.join("\n") : null;

  const missingDetails: string[] = [];
  const alertMatch = trimmed.match(/page alert:\s*([^)]+)/i);
  if (alertMatch?.[1]) {
    for (const part of alertMatch[1].split("|")) {
      const clean = part.trim();
      if (clean && !missingDetails.includes(clean)) missingDetails.push(clean);
    }
  }
  const secretKeyMatch =
    trimmed.match(/Secret key ['"]([^'"]+)['"]/i) ??
    trimmed.match(/Missing credential[^:]*:\s*([a-zA-Z0-9_.-]+)/i);
  const matchedSecretKey = secretKeyMatch?.[1] ?? null;
  if (matchedSecretKey) {
    missingDetails.push(`Missing credential: "${matchedSecretKey}"`);
  }

  const lower = trimmed.toLowerCase();
  let hint: string | null = null;
  if (lower.includes("timeout") || lower.includes("timed out")) {
    hint = "Target element did not appear in time or page was still updating.";
  } else if (lower.includes("missing secret key") || lower.includes("missing credential") || lower.includes("not registered")) {
    const keyName = matchedSecretKey ?? "required secret";
    hint = `Missing value for "${keyName}". Enter it below and click Apply Input & Retry Step, or click Resolve with AI for non-login test fields.`;
  } else if (lower.includes("verification failed")) {
    hint =
      missingDetails.length > 0
        ? "The app rejected this action or has missing/invalid form fields shown above. Fill the missing value(s) or click Resolve with AI."
        : "The action ran, but the expected UI update did not appear. Click Resolve with AI to inspect the screen and recover, or Resume Run to continue.";
  } else if (lower.includes("low decision confidence")) {
    hint =
      missingDetails.length > 0
        ? "Control not matched and app reported validation issue(s) above. Update target/input or click Resolve with AI."
        : "The target control was unclear or missing on the current screen. Enter guidance below or click Resolve with AI.";
  } else if (lower.includes("step count budget exceeded")) {
    hint = "Workflow needed more steps than Max Steps per Run. Increase MAX_STEPS_PER_RUN or Max Steps in New Run settings.";
  } else if (lower.includes("retake budget exceeded") || lower.includes("attempt budget exceeded")) {
    hint = "Step retried too many times across recovery. Review the error above or edit the failing step in Plan Review.";
  } else if (lower.includes("allowed_domains")) {
    hint = "Navigation target was rejected as non-URL or outside ALLOWED_DOMAINS (check goto vs click).";
  } else if (lower.includes("duration budget exceeded")) {
    hint = "Increase Max Run Secs under New Run settings for large workflows.";
  } else if (lower.includes("not an <input>")) {
    hint = "Matched container element instead of an editable input field; refine the step target in Plan Review.";
  }
  return { summary, missingDetails, detail, hint };
}

function computeVideoProgress(run: RunDetail, events: SSEEventMessage[]) {
  const statusEvents = events.filter((e) => e.event === "run.status");
  const latestStatusRaw = statusEvents.at(-1)?.data.status;
  const runIsTerminal =
    run.status === "completed" || run.status === "failed" || run.status === "cancelled";
  const effectiveStatus: RunStatus = runIsTerminal
    ? run.status
    : typeof latestStatusRaw === "string"
    ? (latestStatusRaw as RunStatus)
    : run.status;

  const planTotal = run.plan?.steps.length ?? 0;
  let exploreTotal = planTotal;
  let replayTotal = run.storyboard?.steps?.length ?? 0;

  const exploreVerifiedIds = new Set<string>();
  const exploreFailedIds = new Set<string>();
  const replayVerifiedIds = new Set<string>();
  const replayFailedIds = new Set<string>();

  let exploreCompletedMax = 0;
  let replayCompletedMax = 0;
  let latestCompleted: { stepId: string; title: string; phase: string } | null = null;

  for (const s of run.steps) {
    if (s.phase === "explore") {
      if (s.status === "verified" || s.status === "repaired") {
        exploreVerifiedIds.add(s.step_id);
        latestCompleted = { stepId: s.step_id, title: s.title, phase: s.phase };
      } else if (s.status === "failed") {
        exploreFailedIds.add(s.step_id);
      }
    } else if (s.phase === "replay") {
      if (s.status === "verified" || s.status === "repaired") {
        replayVerifiedIds.add(s.step_id);
        latestCompleted = { stepId: s.step_id, title: s.title, phase: s.phase };
      } else if (s.status === "failed") {
        replayFailedIds.add(s.step_id);
      }
    }
  }

  for (const evt of events) {
    const phase = typeof evt.data.phase === "string" ? evt.data.phase : "explore";
    const totalVal = typeof evt.data.total_steps === "number" ? evt.data.total_steps : null;
    const completedVal = typeof evt.data.completed_steps === "number" ? evt.data.completed_steps : null;

    if (phase === "explore") {
      if (totalVal && totalVal > exploreTotal) exploreTotal = totalVal;
      if (completedVal && completedVal > exploreCompletedMax) exploreCompletedMax = completedVal;
    } else if (phase === "replay") {
      if (totalVal && totalVal > replayTotal) replayTotal = totalVal;
      if (completedVal && completedVal > replayCompletedMax) replayCompletedMax = completedVal;
    }

    if (evt.event === "step.verified" && evt.step_id) {
      const title = String(evt.data.title ?? evt.data.action ?? evt.step_id);
      latestCompleted = { stepId: evt.step_id, title, phase };
      if (phase === "replay") {
        replayVerifiedIds.add(evt.step_id);
      } else {
        exploreVerifiedIds.add(evt.step_id);
      }
    } else if (evt.event === "step.failed" && evt.step_id) {
      if (phase === "replay") {
        replayFailedIds.add(evt.step_id);
      } else {
        exploreFailedIds.add(evt.step_id);
      }
    }
  }

  const exploreProcessed = Math.max(
    exploreCompletedMax,
    new Set([...exploreVerifiedIds, ...exploreFailedIds]).size
  );
  const replayProcessed = Math.max(
    replayCompletedMax,
    new Set([...replayVerifiedIds, ...replayFailedIds]).size
  );

  let progressPct = 0;
  let completedSteps = 0;
  let totalSteps = Math.max(1, replayTotal || exploreTotal);
  let phaseLabel: string = effectiveStatus;

  if (effectiveStatus === "completed") {
    progressPct = 100;
    totalSteps = Math.max(1, replayTotal || exploreTotal || replayProcessed || exploreProcessed);
    completedSteps = totalSteps;
    phaseLabel = "Completed";
  } else if (effectiveStatus === "pending" || effectiveStatus === "planning" || effectiveStatus === "planned") {
    progressPct = 0;
    totalSteps = Math.max(0, exploreTotal);
    completedSteps = 0;
    phaseLabel = effectiveStatus === "planned" ? "Ready to Start" : "Preparing";
  } else if (effectiveStatus === "exploring" || effectiveStatus === "waiting_handoff") {
    const denom = Math.max(1, exploreTotal);
    const ratio = Math.min(1, exploreProcessed / denom);
    progressPct = Math.min(45, Math.max(exploreProcessed > 0 ? 5 : 2, Math.round(ratio * 45)));
    completedSteps = exploreProcessed;
    totalSteps = denom;
    phaseLabel = effectiveStatus === "waiting_handoff" ? "Waiting for Handoff" : "Exploring App";
  } else if (effectiveStatus === "compiling") {
    progressPct = 48;
    completedSteps = exploreProcessed;
    totalSteps = Math.max(1, exploreTotal);
    phaseLabel = "Compiling Storyboard";
  } else if (effectiveStatus === "recording" || effectiveStatus === "repairing") {
    const denom = Math.max(1, replayTotal || exploreTotal);
    const ratio = Math.min(1, replayProcessed / denom);
    progressPct = Math.min(96, Math.max(50, Math.round(50 + ratio * 46)));
    completedSteps = replayProcessed;
    totalSteps = denom;
    phaseLabel = effectiveStatus === "repairing" ? "Repairing Step" : "Recording Video";
  } else if (effectiveStatus === "paused") {
    if (replayProcessed > 0 || replayTotal > 0) {
      const denom = Math.max(1, replayTotal || exploreTotal);
      const ratio = Math.min(1, replayProcessed / denom);
      progressPct = Math.min(96, Math.max(50, Math.round(50 + ratio * 46)));
      completedSteps = replayProcessed;
      totalSteps = denom;
    } else if (exploreTotal > 0) {
      const ratio = Math.min(1, exploreProcessed / exploreTotal);
      progressPct = Math.min(45, Math.max(exploreProcessed > 0 ? 5 : 2, Math.round(ratio * 45)));
      completedSteps = exploreProcessed;
      totalSteps = exploreTotal;
    }
    phaseLabel = "Paused";
  } else {
    // failed / cancelled: reflect the actual progress achieved without fabricating completion
    if (replayProcessed > 0 || replayTotal > 0) {
      const denom = Math.max(1, replayTotal || exploreTotal);
      const ratio = Math.min(1, replayProcessed / denom);
      progressPct = Math.min(96, Math.round(50 + ratio * 46));
      completedSteps = replayProcessed;
      totalSteps = denom;
    } else if (exploreTotal > 0) {
      const ratio = Math.min(1, exploreProcessed / exploreTotal);
      progressPct = Math.min(45, Math.round(ratio * 45));
      completedSteps = exploreProcessed;
      totalSteps = exploreTotal;
    }
    phaseLabel = effectiveStatus === "cancelled" ? "Cancelled" : "Failed";
  }

  const remainingSteps = Math.max(0, totalSteps - completedSteps);
  return {
    effectiveStatus,
    phaseLabel,
    progressPct,
    completedSteps,
    remainingSteps,
    totalSteps,
    latestCompleted,
  };
}

function collectErrors(run: RunDetail, events: SSEEventMessage[]): ErrorEntry[] {
  const entries: ErrorEntry[] = [];
  const seen = new Set<string>();

  const pushError = (
    stepId: string | null,
    stepLabel: string,
    phase: string,
    rawError: string,
    timestamp: string | null
  ) => {
    const trimmed = rawError.trim();
    if (!trimmed) return;
    const key = `${stepLabel}::${trimmed}`;
    if (seen.has(key)) return;
    seen.add(key);
    const { summary, missingDetails, detail, hint } = formatReadableError(trimmed);
    entries.push({
      id: `${entries.length}-${stepLabel}`,
      stepId,
      stepLabel,
      phase,
      summary,
      missingDetails,
      detail,
      hint,
      timestamp,
    });
  };

  for (const evt of events) {
    if (evt.event === "step.failed") {
      const raw = String(evt.data.error ?? evt.data.reason ?? "Step execution failed");
      const title = typeof evt.data.title === "string" && evt.data.title ? ` — ${evt.data.title}` : "";
      const stepLabel = evt.step_id ? `${evt.step_id}${title}` : "Step Failure";
      const phase = typeof evt.data.phase === "string" ? evt.data.phase : "execution";
      pushError(evt.step_id, stepLabel, phase, raw, evt.timestamp);
    } else if (evt.event === "run.failed") {
      if (Boolean(evt.data.cancelled)) {
        continue;
      }
      const raw = String(evt.data.error ?? evt.data.reason ?? "Run failed");
      pushError(null, "Run Execution", "run", raw, evt.timestamp);
    }
  }

  for (const s of run.steps) {
    if (s.status === "failed" || s.error) {
      const stepLabel = s.title && s.title !== s.step_id ? `${s.step_id} — ${s.title}` : s.step_id;
      pushError(s.step_id, stepLabel, s.phase, s.error ?? "Step failed", s.timestamp);
    }
  }

  if (run.error && run.status !== "cancelled") {
    pushError(null, "Run Execution", "run", run.error, run.updated_at);
  }

  return entries;
}

export function LiveRunView({ run, onRefresh, onViewResults, onGoToPlanStep }: LiveRunViewProps) {
  const isTerminal = run.status === "completed" || run.status === "failed" || run.status === "cancelled";
  const { events, connected, latestScreenshot } = useRunEvents(run.id, !isTerminal);
  const [busyAction, setBusyAction] = useState(false);
  const [resolvingWithAi, setResolvingWithAi] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [highlightedStepId, setHighlightedStepId] = useState<string | null>(null);
  const [handoffInputValue, setHandoffInputValue] = useState("");
  const [handoffNote, setHandoffNote] = useState("");
  const timelineStepRefs = useRef<Record<string, HTMLDivElement | null>>({});

  const handleGoToStep = (stepId: string) => {
    setHighlightedStepId(stepId);
    const el = timelineStepRefs.current[stepId];
    if (el) {
      el.scrollIntoView?.({ behavior: "smooth", block: "center" });
      el.focus?.();
    } else if (onGoToPlanStep) {
      onGoToPlanStep(stepId);
    }
  };

  const progress = computeVideoProgress(run, events);
  const errors = collectErrors(run, events);
  const effectiveIsTerminal =
    isTerminal ||
    progress.effectiveStatus === "completed" ||
    progress.effectiveStatus === "failed" ||
    progress.effectiveStatus === "cancelled";
  const isPaused = progress.effectiveStatus === "paused";
  const isHandoff = progress.effectiveStatus === "waiting_handoff";

  let lastHandoffIdx = -1;
  let lastHandoffStatusEvent: SSEEventMessage | undefined;
  for (let i = events.length - 1; i >= 0; i -= 1) {
    const e = events[i]!;
    if (lastHandoffIdx === -1 && e.event === "handoff.required") {
      lastHandoffIdx = i;
    }
    if (!lastHandoffStatusEvent && e.event === "run.status" && e.data.status === "waiting_handoff" && e.data.handoff) {
      lastHandoffStatusEvent = e;
      if (lastHandoffIdx === -1) lastHandoffIdx = i;
    }
  }
  const handoffEvent = lastHandoffIdx >= 0 ? events[lastHandoffIdx] : undefined;
  const resolvedAfterHandoff =
    lastHandoffIdx >= 0 &&
    events
      .slice(lastHandoffIdx + 1)
      .some(
        (e) =>
          e.event === "step.started" ||
          e.event === "step.verified" ||
          (e.event === "run.status" && e.data.status !== "waiting_handoff")
      );

  const sseStatusHandoff =
    lastHandoffStatusEvent?.data.handoff && typeof lastHandoffStatusEvent.data.handoff === "object"
      ? (lastHandoffStatusEvent.data.handoff as Partial<HandoffInfo>)
      : null;

  const fallbackPlanStep = (() => {
    const sid = run.handoff?.step_id ?? sseStatusHandoff?.step_id ?? handoffEvent?.step_id ?? null;
    return sid ? run.plan?.steps.find((s) => s.id === sid) ?? null : null;
  })();

  const activeHandoff: HandoffInfo | null =
    run.handoff ??
    (sseStatusHandoff
      ? {
          reason: String(sseStatusHandoff.reason ?? handoffEvent?.data.reason ?? "Human handoff required"),
          step_id: sseStatusHandoff.step_id ?? handoffEvent?.step_id ?? null,
          step_title: sseStatusHandoff.step_title ?? fallbackPlanStep?.title ?? null,
          action_hint: sseStatusHandoff.action_hint ?? fallbackPlanStep?.action_hint ?? null,
          expected_input: sseStatusHandoff.expected_input ?? fallbackPlanStep?.input_value ?? null,
          secret_key: sseStatusHandoff.secret_key ?? null,
          current_url: sseStatusHandoff.current_url ?? null,
          screenshot_url: sseStatusHandoff.screenshot_url ?? null,
          instructions: String(
            sseStatusHandoff.instructions ??
              "Provide missing input or guidance below and click Retry Step, or click Resume Run to skip."
          ),
        }
      : handoffEvent
      ? {
          reason: String(handoffEvent.data.reason ?? "Human handoff required"),
          step_id: handoffEvent.step_id,
          step_title:
            typeof handoffEvent.data.step_title === "string"
              ? handoffEvent.data.step_title
              : fallbackPlanStep?.title ?? null,
          action_hint:
            typeof handoffEvent.data.action_hint === "string"
              ? handoffEvent.data.action_hint
              : fallbackPlanStep?.action_hint ?? null,
          expected_input:
            typeof handoffEvent.data.expected_input === "string"
              ? handoffEvent.data.expected_input
              : fallbackPlanStep?.input_value ?? null,
          secret_key:
            typeof handoffEvent.data.secret_key === "string" ? handoffEvent.data.secret_key : null,
          current_url:
            typeof handoffEvent.data.current_url === "string" ? handoffEvent.data.current_url : null,
          screenshot_url:
            typeof handoffEvent.data.screenshot_url === "string"
              ? handoffEvent.data.screenshot_url
              : typeof handoffEvent.data.screenshot === "string"
              ? handoffEvent.data.screenshot
              : null,
          instructions:
            "Provide missing input or guidance below and click Retry Step, or click Resume Run to skip.",
        }
      : null);

  const handoffParsedError = activeHandoff ? formatReadableError(activeHandoff.reason) : null;
  const handoffNeedsInput = Boolean(
    activeHandoff &&
      (Boolean(activeHandoff.secret_key) ||
        activeHandoff.action_hint === "fill" ||
        activeHandoff.action_hint === "select" ||
        activeHandoff.action_hint === "press" ||
        Boolean(activeHandoff.expected_input) ||
        /missing credential|missing secret|secret key|required|2fa|otp|captcha|password/i.test(
          activeHandoff.reason,
        ) ||
        (handoffParsedError?.missingDetails.length ?? 0) > 0),
  );

  const showHandoffBanner =
    !effectiveIsTerminal &&
    !isPaused &&
    Boolean(activeHandoff) &&
    (isHandoff || (lastHandoffIdx >= 0 && !resolvedAfterHandoff));

  const handlePause = async () => {
    setActionError(null);
    setBusyAction(true);
    try {
      await pauseRun(run.id);
      onRefresh();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Pause failed");
    } finally {
      setBusyAction(false);
    }
  };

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

  const handleResume = async (skipStep: boolean = true, resolveWithAi: boolean = false) => {
    setActionError(null);
    setBusyAction(true);
    setResolvingWithAi(resolveWithAi);
    try {
      const confirmIds =
        skipStep && !resolveWithAi && activeHandoff?.step_id ? [activeHandoff.step_id] : [];
      const trimmedVal = handoffInputValue.trim();
      const trimmedNote = handoffNote.trim();
      const updatedCreds: Record<string, string> = {};
      if (trimmedVal && activeHandoff?.secret_key) {
        updatedCreds[activeHandoff.secret_key] = trimmedVal;
      }
      await resumeRun(run.id, confirmIds, {
        updatedCredentials: updatedCreds,
        updatedInputValue: trimmedVal || null,
        note: trimmedNote || null,
        resolveWithAi,
      });
      setHandoffInputValue("");
      setHandoffNote("");
      onRefresh();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Resume failed");
    } finally {
      setBusyAction(false);
      setResolvingWithAi(false);
    }
  };

  const latestPerfEvent = [...events].reverse().find((e) => e.event === "perf.metric");
  const adaptedCount = events.filter((e) => e.event === "plan.adapted").length;
  const latestChapterEvent = [...events].reverse().find((e) => e.event === "chapter.completed");

  const displayScreenshot =
    latestScreenshot ??
    [...run.steps].reverse().find((s) => s.screenshot_url)?.screenshot_url ??
    activeHandoff?.screenshot_url ??
    null;

  return (
    <div className="space-y-5">
      <div className="flex flex-col justify-between gap-4 border border-slate-200 bg-white p-4 sm:flex-row sm:flex-wrap sm:items-center sm:p-5 dark:border-[#122030] dark:bg-[#060d15]">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2.5">
            <span className="font-mono text-[11px] uppercase tracking-wider text-amber-700 dark:text-[#eab354]">
              Live Execution
            </span>
            <span
              className={`inline-flex items-center gap-1.5 border px-2.5 py-0.5 font-mono text-[11px] ${
                connected
                  ? "border-emerald-300 bg-emerald-50 text-emerald-700 dark:border-emerald-500/40 dark:bg-emerald-950/40 dark:text-emerald-300"
                  : "border-slate-300 bg-slate-50 text-slate-600 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-300"
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  connected ? "animate-pulse bg-emerald-500" : "bg-slate-400"
                }`}
              />
              {connected ? "SSE Connected" : "Stream Idle"}
            </span>
          </div>
          <h2 className="mt-1.5 break-words font-serif text-lg font-normal text-slate-900 sm:text-xl dark:text-slate-100">
            Run <span className="font-mono text-sm sm:text-base">{run.id}</span> &mdash;{" "}
            <span className="font-mono text-sm text-amber-700 sm:text-base dark:text-[#eab354]">
              {progress.effectiveStatus}
            </span>
          </h2>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {latestPerfEvent && (
            <span className="border border-slate-300 bg-slate-50 px-2.5 py-1 font-mono text-[11px] text-slate-700 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-300">
              Perf: {String(latestPerfEvent.data.performance_tier ?? "normal")} (
              {String(latestPerfEvent.data.dom_settled_ms ?? 0)}ms)
            </span>
          )}
          {latestChapterEvent && (
            <span className="border border-slate-300 bg-slate-50 px-2.5 py-1 font-mono text-[11px] text-slate-700 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-300">
              Chapters: {String(latestChapterEvent.data.segment ?? 0)}/
              {String(latestChapterEvent.data.total_segments ?? 0)}
            </span>
          )}
          {adaptedCount > 0 && (
            <span className="border border-amber-300 bg-amber-50 px-2.5 py-1 font-mono text-[11px] text-amber-800 dark:border-amber-500/40 dark:bg-amber-950/30 dark:text-[#eab354]">
              Adapted Plans: {adaptedCount}
            </span>
          )}
          {!effectiveIsTerminal && (
            <>
              {isPaused ? (
                <button
                  type="button"
                  onClick={() => void handleResume(false)}
                  disabled={busyAction}
                  className="inline-flex h-9 items-center bg-[#eab354] px-4 font-mono text-[11px] font-bold uppercase tracking-wider text-[#081018] transition hover:bg-[#f2be66] disabled:opacity-60"
                >
                  Resume Run
                </button>
              ) : !showHandoffBanner ? (
                <button
                  type="button"
                  onClick={() => void handlePause()}
                  disabled={busyAction}
                  className="inline-flex h-9 items-center border border-amber-400 bg-amber-50 px-4 font-mono text-[11px] font-bold uppercase tracking-wider text-amber-800 transition hover:bg-amber-100 disabled:opacity-60 dark:border-[#9e7738] dark:bg-[#111c2a] dark:text-[#eab354] dark:hover:bg-[#162538]"
                >
                  Pause Run
                </button>
              ) : null}
              <button
                type="button"
                onClick={handleCancel}
                disabled={busyAction}
                className="inline-flex h-9 items-center border border-rose-300 bg-rose-50 px-4 font-mono text-[11px] font-bold uppercase tracking-wider text-rose-700 transition hover:bg-rose-100 disabled:opacity-60 dark:border-rose-500/40 dark:bg-rose-950/50 dark:text-rose-200 dark:hover:bg-rose-900/50"
              >
                Cancel Run
              </button>
            </>
          )}
          {progress.effectiveStatus === "completed" && (
            <button
              type="button"
              onClick={onViewResults}
              className="inline-flex h-9 items-center bg-[#eab354] px-4 font-mono text-[11px] font-bold uppercase tracking-wider text-[#081018] transition hover:bg-[#f2be66]"
            >
              View Video &amp; Report
            </button>
          )}
        </div>
      </div>

      {/* Video Creation Progress & Progress Bar */}
      <section
        aria-label="Video creation progress"
        className="space-y-3 border border-slate-200 bg-white p-4 sm:p-5 dark:border-[#122030] dark:bg-[#060d15]"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="font-serif text-sm font-normal text-slate-900 dark:text-slate-100">
              Video Creation Progress
            </h3>
            <p className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
              Phase: <span className="text-slate-800 dark:text-slate-200">{progress.phaseLabel}</span>
            </p>
          </div>
          <span className="font-mono text-sm font-bold tabular-nums text-amber-700 dark:text-[#eab354]">
            {progress.progressPct}%
          </span>
        </div>

        <div
          role="progressbar"
          aria-label="Video generation progress"
          aria-valuenow={progress.progressPct}
          aria-valuemin={0}
          aria-valuemax={100}
          className="h-2.5 w-full overflow-hidden border border-slate-200 bg-slate-100 dark:border-[#18293b] dark:bg-[#050b12]"
        >
          <div
            className={`h-full transition-all duration-300 ${
              progress.effectiveStatus === "failed"
                ? "bg-rose-500"
                : progress.effectiveStatus === "completed"
                ? "bg-emerald-500"
                : "bg-[#eab354]"
            }`}
            style={{ width: `${progress.progressPct}%` }}
          />
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          <div className="border border-slate-200 bg-slate-50/70 px-3 py-2 dark:border-[#122030] dark:bg-[#050b12]">
            <span className="block font-mono text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Completed Portion
            </span>
            <p className="mt-0.5 font-mono text-xs font-medium text-slate-900 dark:text-slate-100">
              {progress.completedSteps} / {progress.totalSteps} steps ({progress.progressPct}%)
            </p>
          </div>

          <div className="border border-slate-200 bg-slate-50/70 px-3 py-2 dark:border-[#122030] dark:bg-[#050b12]">
            <span className="block font-mono text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Remaining Portion
            </span>
            <p className="mt-0.5 font-mono text-xs font-medium text-slate-900 dark:text-slate-100">
              {progress.remainingSteps} steps ({Math.max(0, 100 - progress.progressPct)}%)
            </p>
          </div>

          <div className="border border-slate-200 bg-slate-50/70 px-3 py-2 dark:border-[#122030] dark:bg-[#050b12]">
            <span className="block font-mono text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Latest Completed Step
            </span>
            <p className="mt-0.5 truncate font-mono text-xs font-medium text-emerald-700 dark:text-emerald-400">
              {progress.latestCompleted
                ? `${progress.latestCompleted.stepId}: ${progress.latestCompleted.title}`
                : "Waiting for first completed step"}
            </p>
          </div>
        </div>
      </section>

      {actionError && (
        <div
          role="alert"
          className="break-words border border-rose-300 bg-rose-50 px-4 py-2.5 font-mono text-xs text-rose-700 dark:border-rose-500/40 dark:bg-rose-950/50 dark:text-rose-200"
        >
          {actionError}
        </div>
      )}

      {isPaused && !showHandoffBanner && (
        <div
          role="status"
          aria-label="Run paused"
          className="flex flex-wrap items-center justify-between gap-3 border border-amber-400 bg-amber-50/70 px-4 py-3 dark:border-[#9e7738] dark:bg-[#111c2a]"
        >
          <p className="font-mono text-xs text-amber-900 dark:text-[#f5d08a]">
            Execution is paused. Click <span className="font-bold">Resume Run</span> above to continue or <span className="font-bold">Cancel Run</span> to stop.
          </p>
        </div>
      )}

      {showHandoffBanner && activeHandoff && (
        <div
          role="region"
          aria-label="Handoff required"
          className="space-y-4 border border-rose-400 bg-rose-50/70 p-4 sm:p-5 dark:border-rose-500/45 dark:bg-[#09111b]"
        >
          <div className="flex flex-col justify-between gap-4 sm:flex-row sm:flex-wrap sm:items-start">
            <div className="min-w-0 flex-1 space-y-2">
              <div className="flex flex-wrap items-center gap-2">
                <h3 className="font-serif text-base font-semibold text-rose-800 dark:text-[#ff7b7b]">
                  Human Handoff Required
                  {activeHandoff.step_id ? ` (${activeHandoff.step_id})` : ""}
                </h3>
                {activeHandoff.step_title && (
                  <span className="border border-rose-300 bg-white px-2 py-0.5 font-mono text-[11px] font-medium text-rose-800 dark:border-rose-500/40 dark:bg-[#050b12] dark:text-rose-200">
                    {activeHandoff.step_title}
                  </span>
                )}
                {activeHandoff.action_hint && (
                  <span className="border border-slate-300 bg-white px-2 py-0.5 font-mono text-[10px] uppercase text-slate-600 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-300">
                    {activeHandoff.action_hint}
                  </span>
                )}
                {activeHandoff.step_id && (
                  <button
                    type="button"
                    onClick={() => handleGoToStep(activeHandoff.step_id!)}
                    className="inline-flex h-6 items-center border border-rose-300 bg-white px-2 font-mono text-[10px] font-bold uppercase tracking-wider text-rose-700 transition hover:bg-rose-50 dark:border-rose-500/40 dark:bg-[#050b12] dark:text-rose-200 dark:hover:bg-rose-950/60"
                  >
                    Go to Step
                  </button>
                )}
                {activeHandoff.step_id &&
                  onGoToPlanStep &&
                  run.plan?.steps.some((s) => s.id === activeHandoff.step_id) && (
                    <button
                      type="button"
                      onClick={() => onGoToPlanStep(activeHandoff.step_id!)}
                      className="inline-flex h-6 items-center border border-amber-400/70 bg-white px-2 font-mono text-[10px] font-bold uppercase tracking-wider text-amber-800 transition hover:bg-amber-50 dark:border-[#9e7738]/60 dark:bg-[#050b12] dark:text-[#eab354]"
                    >
                      View in Plan
                    </button>
                  )}
              </div>

              <div className="space-y-1.5 border border-rose-300/80 bg-white/85 px-3 py-2.5 dark:border-rose-500/35 dark:bg-[#050b12]">
                <p className="break-words font-mono text-xs font-medium text-rose-800 dark:text-rose-200">
                  {handoffParsedError?.summary ?? activeHandoff.reason}
                </p>
                {handoffParsedError && handoffParsedError.missingDetails.length > 0 && (
                  <div className="border-l-2 border-rose-500 bg-rose-50/70 px-2.5 py-1.5 dark:bg-rose-950/35">
                    <span className="block font-mono text-[10px] font-bold uppercase tracking-wider text-rose-700 dark:text-rose-300">
                      What&apos;s Missing / App Validation
                    </span>
                    <ul className="mt-0.5 list-inside list-disc space-y-0.5 font-mono text-xs text-rose-900 dark:text-rose-200">
                      {handoffParsedError.missingDetails.map((item) => (
                        <li key={item}>{item}</li>
                      ))}
                    </ul>
                  </div>
                )}
                {handoffParsedError?.detail && handoffParsedError.detail !== handoffParsedError.summary && (
                  <pre className="mt-1 max-h-24 overflow-x-auto overflow-y-auto whitespace-pre-wrap break-words border border-rose-200/70 bg-rose-50/50 px-2.5 py-1.5 font-mono text-[11px] text-rose-900 dark:border-rose-500/30 dark:bg-[#09111b] dark:text-rose-200">
                    {handoffParsedError.detail}
                  </pre>
                )}
                {handoffParsedError?.hint && (
                  <p className="font-serif text-xs text-slate-700 dark:text-slate-300">
                    Troubleshooting: {handoffParsedError.hint}
                  </p>
                )}
                {(activeHandoff.current_url || activeHandoff.expected_input) && (
                  <div className="flex flex-wrap gap-x-4 gap-y-1 pt-1 font-mono text-[11px] text-slate-600 dark:text-slate-400">
                    {activeHandoff.current_url && (
                      <span className="break-all">URL: {activeHandoff.current_url}</span>
                    )}
                    {activeHandoff.expected_input && (
                      <span className="break-all">Current Input: {activeHandoff.expected_input}</span>
                    )}
                  </div>
                )}
              </div>

              <p className="font-mono text-[11px] text-slate-600 dark:text-slate-400">
                {activeHandoff.instructions}
              </p>
            </div>
          </div>

          <div className={`grid grid-cols-1 gap-3 ${handoffNeedsInput ? "sm:grid-cols-2" : ""}`}>
            {handoffNeedsInput && (
              <div>
                <label
                  htmlFor="handoff-input-value"
                  className="mb-1 block font-mono text-[11px] font-medium uppercase tracking-wider text-slate-700 dark:text-slate-300"
                >
                  {activeHandoff.secret_key
                    ? `Credential / Input for ${activeHandoff.secret_key}`
                    : "Input / Value for This Step"}
                </label>
                <input
                  id="handoff-input-value"
                  type={
                    activeHandoff.secret_key &&
                    /pass|secret|token|otp|pin|key/i.test(activeHandoff.secret_key)
                      ? "password"
                      : "text"
                  }
                  value={handoffInputValue}
                  onChange={(e) => setHandoffInputValue(e.target.value)}
                  disabled={busyAction}
                  placeholder={
                    activeHandoff.secret_key
                      ? `Enter value for ${activeHandoff.secret_key}...`
                      : "Enter value, dropdown option, OTP, or text to apply..."
                  }
                  className="h-9 w-full border border-slate-300 bg-white px-3 font-mono text-xs text-slate-900 placeholder:text-slate-400 focus:border-amber-600 focus:outline-none dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-100 dark:focus:border-[#eab354]"
                />
              </div>
            )}

            <div>
              <label
                htmlFor="handoff-note"
                className="mb-1 block font-mono text-[11px] font-medium uppercase tracking-wider text-slate-700 dark:text-slate-300"
              >
                Instruction / Prompt for Agent (Optional)
              </label>
              <input
                id="handoff-note"
                type="text"
                value={handoffNote}
                onChange={(e) => setHandoffNote(e.target.value)}
                disabled={busyAction}
                placeholder={
                  handoffNeedsInput
                    ? "Tell agent how to recover (e.g. click Save at bottom right)..."
                    : "Optional guidance for Retry Step, or click Resolve with AI / Resume Run below..."
                }
                className="h-9 w-full border border-slate-300 bg-white px-3 font-mono text-xs text-slate-900 placeholder:text-slate-400 focus:border-amber-600 focus:outline-none dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-100 dark:focus:border-[#eab354]"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => void handleResume(false, false)}
              disabled={busyAction}
              className="inline-flex h-10 items-center border border-slate-300 bg-white px-4 font-mono text-xs font-medium uppercase tracking-wider text-slate-800 transition hover:border-amber-600 disabled:opacity-60 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-200 dark:hover:border-[#eab354]"
            >
              {handoffInputValue.trim() || handoffNote.trim() ? "Apply Input & Retry Step" : "Retry Step"}
            </button>
            <button
              type="button"
              onClick={() => void handleResume(false, true)}
              disabled={busyAction}
              className="inline-flex h-10 items-center border border-amber-500 bg-amber-50 px-4 font-mono text-xs font-bold uppercase tracking-wider text-amber-900 transition hover:bg-amber-100 disabled:opacity-60 dark:border-[#eab354]/60 dark:bg-[#111c2a] dark:text-[#eab354] dark:hover:bg-[#162538]"
            >
              {resolvingWithAi ? "Resolving with AI..." : "Resolve with AI"}
            </button>
            <button
              type="button"
              onClick={() => void handleResume(true, false)}
              disabled={busyAction}
              className="inline-flex h-10 items-center bg-[#eab354] px-4 font-mono text-xs font-bold uppercase tracking-wider text-[#081018] transition hover:bg-[#f2be66] disabled:opacity-60"
            >
              Resume Run
            </button>
          </div>

          {activeHandoff.screenshot_url && (
            <img
              src={artifactUrl(activeHandoff.screenshot_url)}
              alt="Handoff blocker frame"
              className="max-h-56 w-full border border-rose-200 bg-white object-contain dark:border-[#18293b] dark:bg-[#050b12]"
            />
          )}
        </div>
      )}

      {/* Dedicated Errors Section */}
      <section
        aria-label="Errors"
        className="space-y-3 border border-slate-200 bg-white p-4 sm:p-5 dark:border-[#122030] dark:bg-[#060d15]"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="font-serif text-sm font-normal text-slate-900 dark:text-slate-100">
            Errors
          </h3>
          <span
            className={`border px-2 py-0.5 font-mono text-[11px] ${
              errors.length > 0
                ? "border-rose-300 bg-rose-50 text-rose-700 dark:border-rose-500/40 dark:bg-rose-950/40 dark:text-rose-300"
                : "border-emerald-300 bg-emerald-50 text-emerald-700 dark:border-emerald-500/40 dark:bg-emerald-950/40 dark:text-emerald-300"
            }`}
          >
            {errors.length} {errors.length === 1 ? "error" : "errors"}
          </span>
        </div>

        {errors.length === 0 ? (
          <p className="border border-dashed border-slate-300 px-3.5 py-3 font-mono text-xs text-slate-500 dark:border-[#18293b] dark:text-slate-400">
            No errors encountered during generation.
          </p>
        ) : (
          <div className="max-h-72 space-y-2.5 overflow-y-auto pr-1">
            {errors.map((err) => (
              <div
                key={err.id}
                className="space-y-1 border border-rose-300/80 bg-rose-50/70 px-3.5 py-2.5 dark:border-rose-500/40 dark:bg-rose-950/30"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="border border-rose-300 bg-white px-2 py-0.5 font-mono text-[11px] font-semibold text-rose-700 dark:border-rose-500/40 dark:bg-[#09111b] dark:text-rose-300">
                      {err.stepLabel}
                    </span>
                    <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                      ({err.phase})
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    {err.stepId && (
                      <button
                        type="button"
                        onClick={() => handleGoToStep(err.stepId!)}
                        className="inline-flex h-6 items-center border border-rose-300 bg-white px-2 font-mono text-[10px] font-bold uppercase tracking-wider text-rose-700 transition hover:bg-rose-50 dark:border-rose-500/40 dark:bg-[#09111b] dark:text-rose-200 dark:hover:bg-rose-950/60"
                      >
                        Go to Step
                      </button>
                    )}
                    {err.stepId &&
                      onGoToPlanStep &&
                      run.plan?.steps.some((s) => s.id === err.stepId) && (
                        <button
                          type="button"
                          onClick={() => onGoToPlanStep(err.stepId!)}
                          className="inline-flex h-6 items-center border border-amber-400/70 bg-white px-2 font-mono text-[10px] font-bold uppercase tracking-wider text-amber-800 transition hover:bg-amber-50 dark:border-[#9e7738]/60 dark:bg-[#09111b] dark:text-[#eab354]"
                        >
                          View in Plan
                        </button>
                      )}
                    {err.timestamp && (
                      <span className="font-mono text-[10px] text-slate-500 dark:text-slate-400">
                        {new Date(err.timestamp).toLocaleTimeString()}
                      </span>
                    )}
                  </div>
                </div>
                <p className="break-words font-mono text-xs font-medium text-rose-800 dark:text-rose-200">
                  {err.summary}
                </p>
                {err.missingDetails.length > 0 && (
                  <div className="border-l-2 border-rose-500 bg-white/80 px-2.5 py-1 dark:bg-[#050b12]">
                    <span className="block font-mono text-[10px] font-bold uppercase tracking-wider text-rose-700 dark:text-rose-300">
                      What&apos;s Missing / App Validation
                    </span>
                    <ul className="mt-0.5 list-inside list-disc font-mono text-xs text-rose-900 dark:text-rose-200">
                      {err.missingDetails.map((item) => (
                        <li key={item}>{item}</li>
                      ))}
                    </ul>
                  </div>
                )}
                {err.detail && err.detail !== err.summary && (
                  <pre className="mt-1 max-h-24 overflow-x-auto overflow-y-auto whitespace-pre-wrap break-words border border-rose-200/70 bg-white/70 px-2.5 py-1.5 font-mono text-[11px] text-rose-900 dark:border-rose-500/30 dark:bg-[#050b12] dark:text-rose-200">
                    {err.detail}
                  </pre>
                )}
                {err.hint && (
                  <p className="font-serif text-xs text-slate-700 dark:text-slate-300">
                    Troubleshooting: {err.hint}
                  </p>
                )}
              </div>
            ))}
          </div>
        )}
      </section>

      <div className="grid grid-cols-1 items-start gap-5 lg:grid-cols-[1.35fr_1fr]">
        <div className="min-w-0 border border-slate-200 bg-white p-4 sm:p-5 dark:border-[#122030] dark:bg-[#060d15]">
          <h3 className="mb-3 font-serif text-sm font-normal text-slate-900 dark:text-slate-100">
            Step Timeline &amp; Events
          </h3>
          <div className="max-h-[460px] space-y-2.5 overflow-y-auto pr-1">
            {events.length === 0 && run.steps.length === 0 && (
              <p className="border border-dashed border-slate-300 px-4 py-6 text-center font-mono text-xs text-slate-500 dark:border-[#18293b] dark:text-slate-400">
                Waiting for explorer events...
              </p>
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
                  tabIndex={-1}
                  data-step-id={evt.step_id ?? undefined}
                  data-highlighted={evt.step_id && highlightedStepId === evt.step_id ? "true" : undefined}
                  ref={(el) => {
                    if (el && evt.step_id && (evt.event === "step.failed" || !timelineStepRefs.current[evt.step_id])) {
                      timelineStepRefs.current[evt.step_id] = el;
                    }
                  }}
                  className={`flex items-start justify-between gap-3 border px-3.5 py-2.5 transition ${
                    evt.step_id && highlightedStepId === evt.step_id
                      ? "border-amber-500 bg-amber-50/50 ring-2 ring-amber-500/60 dark:border-[#eab354] dark:bg-[#0a1726] dark:ring-[#eab354]/60"
                      : "border-slate-200 bg-slate-50/70 dark:border-[#122030] dark:bg-[#050b12]"
                  }`}
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="border border-slate-300 bg-white px-2 py-0.5 font-mono text-[11px] text-amber-800 dark:border-[#1b2f44] dark:bg-[#091522] dark:text-[#eab354]">
                        {evt.event}
                      </span>
                      {evt.step_id && (
                        <span className="font-mono text-xs font-medium text-slate-800 dark:text-slate-200">
                          {evt.step_id}
                        </span>
                      )}
                      {Boolean(evt.data.phase) && (
                        <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                          ({String(evt.data.phase)})
                        </span>
                      )}
                    </div>
                    <p className="mt-1 break-words font-mono text-xs text-slate-600 dark:text-slate-400">
                      {String(
                        evt.data.title ??
                          evt.data.action ??
                          evt.data.chapter_title ??
                          evt.data.performance_tier ??
                          evt.data.status ??
                          evt.data.reason ??
                          evt.data.error ??
                          ""
                      )}
                    </p>
                  </div>

                  {conf !== null && (
                    <span
                      className={`shrink-0 border px-2 py-0.5 font-mono text-xs font-semibold tabular-nums ${confidenceBadgeClass(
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
                  tabIndex={-1}
                  data-step-id={s.step_id}
                  data-highlighted={highlightedStepId === s.step_id ? "true" : undefined}
                  ref={(el) => {
                    if (el && (s.status === "failed" || !timelineStepRefs.current[s.step_id])) {
                      timelineStepRefs.current[s.step_id] = el;
                    }
                  }}
                  className={`flex items-center justify-between gap-3 border px-3.5 py-2.5 transition ${
                    highlightedStepId === s.step_id
                      ? "border-amber-500 bg-amber-50/50 ring-2 ring-amber-500/60 dark:border-[#eab354] dark:bg-[#0a1726] dark:ring-[#eab354]/60"
                      : "border-slate-200 bg-slate-50/70 dark:border-[#122030] dark:bg-[#050b12]"
                  }`}
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono text-xs text-amber-700 dark:text-[#eab354]">{s.status}</span>
                      <span className="font-mono text-xs font-medium text-slate-800 dark:text-slate-200">
                        {s.step_id}
                      </span>
                      <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                        ({s.phase})
                      </span>
                    </div>
                    <p className="mt-0.5 break-words font-serif text-xs text-slate-800 dark:text-slate-200">
                      {s.title}
                    </p>
                    {s.error && (
                      <p className="mt-1 break-words font-mono text-[11px] text-rose-700 dark:text-rose-300">
                        {s.error}
                      </p>
                    )}
                  </div>
                  {s.confidence !== null && (
                    <span
                      className={`shrink-0 border px-2 py-0.5 font-mono text-xs font-semibold tabular-nums ${confidenceBadgeClass(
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

        <div className="min-w-0 border border-slate-200 bg-white p-4 sm:p-5 dark:border-[#122030] dark:bg-[#060d15]">
          <h3 className="mb-3 font-serif text-sm font-normal text-slate-900 dark:text-slate-100">
            Latest Masked Screenshot
          </h3>
          {displayScreenshot ? (
            <img
              src={artifactUrl(displayScreenshot)}
              alt="Latest execution frame"
              className="w-full border border-slate-200 bg-slate-50 object-contain dark:border-[#122030] dark:bg-[#050b12]"
            />
          ) : (
            <div className="flex h-64 items-center justify-center border border-dashed border-slate-300 bg-slate-50 font-mono text-xs text-slate-500 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-400">
              No screenshot captured yet
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
