import { useEffect, useRef, useState } from "react";
import {
  DEFAULT_TTS_VOICES,
  listTtsVoices,
  playVoicePreview,
  promptPlan,
  resolvePlanWithAi,
  scanPlan,
  startRun,
  updatePlan,
} from "../api/client";
import type {
  AmbiguityFlag,
  InputMode,
  Plan,
  PlanActionHint,
  PlanStep,
  RunDetail,
  RunOptions,
  TtsVoiceInfo,
} from "../types";

interface PlanEditorProps {
  runId: string;
  plan: Plan;
  options?: RunOptions;
  focusStepId?: string | null;
  onFocusHandled?: () => void;
  onPlanSaved: (updated: Plan, updatedOptions?: Partial<RunOptions>) => void;
  onStarted: (run: RunDetail) => void;
}

const MISSING_DATA_MESSAGE_RE =
  /does not provide|does not specify|not provided|not specified|no contact|illustrative|sample entry|placeholder|supply the|provide the|remaining/i;

function resolveStepForAmbiguity(
  stepIdRef: string | null | undefined,
  stepList: PlanStep[]
): PlanStep | null {
  if (!stepIdRef) return null;
  const trimmed = stepIdRef.trim();
  const exact = stepList.find((s) => s.id === trimmed);
  if (exact) return exact;

  const numMatch = /^(?:s|step)[-_]?(\d+)$/i.exec(trimmed);
  if (numMatch && numMatch[1]) {
    const order = Number.parseInt(numMatch[1], 10);
    const byOrder = stepList.find((s) => s.order === order || s.id === `step-${order}`);
    if (byOrder) return byOrder;
  }

  const normalizedRef = trimmed
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, " ")
    .trim();
  if (!normalizedRef) return null;

  const tokens = normalizedRef.split(/\s+/).filter((t) => t.length >= 3);
  let bestMatch: PlanStep | null = null;
  let bestScore = 0;

  for (const step of stepList) {
    const haystack = `${step.title} ${step.target_description} ${step.intent} ${step.chapter_title ?? ""}`
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, " ")
      .trim();
    if (haystack.includes(normalizedRef)) {
      return step;
    }
    if (tokens.length > 0) {
      const hits = tokens.filter((t) => haystack.includes(t)).length;
      if (hits > bestScore && hits >= Math.min(2, tokens.length)) {
        bestScore = hits;
        bestMatch = step;
      }
    }
  }
  return bestMatch;
}

function isMissingInputStep(step: PlanStep): boolean {
  if (step.action_hint !== "fill" && step.action_hint !== "select") return false;
  const val = (step.input_value ?? "").trim();
  if (val.startsWith("{{secret:") && val.endsWith("}}")) return false;
  return val === "" || /^(sample entry|default|tbd|todo|n\/a|placeholder)$/i.test(val);
}

function isMissingDataAmbiguity(amb: AmbiguityFlag): boolean {
  return amb.kind === "missing_data" || MISSING_DATA_MESSAGE_RE.test(amb.message);
}

const ACTION_HINTS: PlanActionHint[] = [
  "goto",
  "click",
  "fill",
  "press",
  "select",
  "scroll",
  "wait_for",
  "assert",
];

const FIELD_CLASS =
  "h-9 w-full border border-slate-300 bg-white px-2.5 font-mono text-xs text-slate-900 placeholder:text-slate-400 focus:border-amber-600 focus:outline-none dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-100 dark:placeholder:text-slate-500 dark:focus:border-[#eab354]";

export function PlanEditor({
  runId,
  plan,
  options,
  focusStepId,
  onFocusHandled,
  onPlanSaved,
  onStarted,
}: PlanEditorProps) {
  const [steps, setSteps] = useState<PlanStep[]>(plan.steps);
  const [notes, setNotes] = useState<string>(plan.notes ?? "");
  const [narrate, setNarrate] = useState<boolean>(options?.narrate ?? true);
  const [ttsModel, setTtsModel] = useState<string>(options?.tts_model ?? "gemini-3.8-flash-tts");
  const [ttsVoice, setTtsVoice] = useState<string>(options?.tts_voice ?? "Kore");
  const [ttsStyle, setTtsStyle] = useState<string>(
    options?.tts_style ?? "clear, calm, professional software walkthrough"
  );
  const [voices, setVoices] = useState<TtsVoiceInfo[]>(DEFAULT_TTS_VOICES);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [narrationTouched, setNarrationTouched] = useState(false);
  const [agentPrompt, setAgentPrompt] = useState("");
  const [prompting, setPrompting] = useState(false);
  const [resolvingPhase, setResolvingPhase] = useState<"idle" | "resolving" | "scanning">("idle");
  const [scanResultNotice, setScanResultNotice] = useState<{
    kind: "clean" | "issues";
    message: string;
  } | null>(null);
  const [highlightedStepId, setHighlightedStepId] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);
  const stepCardRefs = useRef<Record<string, HTMLDivElement | null>>({});

  useEffect(() => {
    setSteps(plan.steps);
    setNotes(plan.notes ?? "");
  }, [plan]);

  useEffect(() => {
    setScanResultNotice(null);
    setResolvingPhase("idle");
  }, [runId]);

  const goToStep = (stepId: string, focusField: boolean = false) => {
    setHighlightedStepId(stepId);
    const el = stepCardRefs.current[stepId];
    if (el) {
      el.scrollIntoView?.({ behavior: "smooth", block: "center" });
      if (focusField) {
        const input = el.querySelector<HTMLInputElement>(
          "input[aria-label$=' input'], input[aria-label$=' target']"
        );
        if (input) {
          input.focus();
          return;
        }
      }
      el.focus?.();
    }
  };

  useEffect(() => {
    if (!focusStepId) return;
    const matched = resolveStepForAmbiguity(focusStepId, steps);
    if (matched) {
      goToStep(matched.id, true);
    }
    onFocusHandled?.();
  }, [focusStepId, steps, onFocusHandled]);

  useEffect(() => {
    if (!options) return;
    setNarrate(options.narrate ?? true);
    setTtsModel(options.tts_model ?? "gemini-3.8-flash-tts");
    setTtsVoice(options.tts_voice ?? "Kore");
    setTtsStyle(options.tts_style ?? "clear, calm, professional software walkthrough");
  }, [options]);

  useEffect(() => {
    let cancelled = false;
    void listTtsVoices()
      .then((res) => {
        if (cancelled) return;
        if (res.voices?.length) setVoices(res.voices);
        if (!options?.tts_model && res.default_model) setTtsModel(res.default_model);
        if (!options?.tts_voice && res.default_voice) setTtsVoice(res.default_voice);
        if (!options?.tts_style && res.default_style) setTtsStyle(res.default_style);
      })
      .catch(() => {
        // Keep built-in fallback voices offline
      });
    return () => {
      cancelled = true;
    };
  }, [options?.tts_model, options?.tts_voice, options?.tts_style]);

  const modelChoices = Array.from(
    new Set(["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts", ...(ttsModel ? [ttsModel] : [])])
  );

  const updateStepField = <K extends keyof PlanStep>(index: number, key: K, value: PlanStep[K]) => {
    setSteps((prev) => prev.map((s, idx) => (idx === index ? { ...s, [key]: value } : s)));
  };

  const addStep = () => {
    const nextOrder = steps.length + 1;
    setSteps((prev) => [
      ...prev,
      {
        id: `step-${Date.now()}`,
        order: nextOrder,
        title: `Step ${nextOrder}`,
        intent: "",
        target_description: "",
        action_hint: "click",
        input_value: null,
        expected_outcome: "",
        critical: true,
        confirmed: false,
        chapter_title: `Step ${nextOrder}`,
      },
    ]);
  };

  const removeStep = (index: number) => {
    setSteps((prev) =>
      prev.filter((_, idx) => idx !== index).map((s, idx) => ({ ...s, order: idx + 1 }))
    );
  };

  const buildNarrationPayload = () => {
    if (options === undefined && !narrationTouched && !narrate) {
      return undefined;
    }
    return {
      narrate,
      tts_model: ttsModel,
      tts_voice: ttsVoice,
      tts_style: ttsStyle.trim() || null,
    };
  };

  const handleSave = async () => {
    setError(null);
    setSavedNotice(null);
    setSaving(true);
    try {
      const narrationPayload = buildNarrationPayload();
      const updated = await updatePlan(runId, steps, notes, narrationPayload);
      onPlanSaved(updated, narrationPayload);
      setSavedNotice("Plan changes saved.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save plan");
    } finally {
      setSaving(false);
    }
  };

  const handleStart = async () => {
    setError(null);
    setStarting(true);
    try {
      const narrationPayload = buildNarrationPayload();
      const updated = await updatePlan(runId, steps, notes, narrationPayload);
      onPlanSaved(updated, narrationPayload);
      const started = await startRun(runId);
      onStarted(started);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start run");
    } finally {
      setStarting(false);
    }
  };

  const handlePromptAction = async (promptText: string, useAgentTestData: boolean) => {
    setError(null);
    setSavedNotice(null);
    setPrompting(true);
    try {
      const updated = await promptPlan(runId, promptText, useAgentTestData);
      setSteps(updated.steps);
      setNotes(updated.notes ?? "");
      onPlanSaved(
        updated,
        promptText.trim() ? { agent_prompt: promptText.trim() } : undefined
      );
      if (useAgentTestData && !promptText.trim()) {
        setSavedNotice("Agent applied test data to missing fields.");
      } else {
        setSavedNotice("Agent updated plan from your prompt.");
        setAgentPrompt("");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update plan from prompt");
    } finally {
      setPrompting(false);
    }
  };

  const applyScanOutcome = (scanRes: Awaited<ReturnType<typeof scanPlan>>) => {
    setSteps(scanRes.plan.steps);
    setNotes(scanRes.plan.notes ?? "");
    onPlanSaved(scanRes.plan);
    const remainingMissing = scanRes.plan.missing_data_step_ids?.length ?? scanRes.missing_data_count;
    if (!scanRes.has_issues && scanRes.plan.ambiguities.length === 0 && remainingMissing === 0) {
      setScanResultNotice({
        kind: "clean",
        message: scanRes.message || "There are no warnings — plan scan passed cleanly.",
      });
    } else {
      setScanResultNotice({
        kind: "issues",
        message: scanRes.message || "Scan found remaining errors or warnings in the plan.",
      });
    }
  };

  const handleResolveAndScan = async (targetAmb?: AmbiguityFlag) => {
    setError(null);
    setSavedNotice(null);
    setScanResultNotice(null);
    setResolvingPhase("resolving");
    try {
      const resolved = await resolvePlanWithAi(runId, {
        stepId: targetAmb?.step_id ?? null,
        issueMessage: targetAmb?.message ?? null,
      });
      setSteps(resolved.steps);
      setNotes(resolved.notes ?? "");
      onPlanSaved(resolved);

      setResolvingPhase("scanning");
      const scanRes = await scanPlan(runId, resolved.steps, resolved.notes ?? null);
      applyScanOutcome(scanRes);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to resolve and scan plan");
    } finally {
      setResolvingPhase("idle");
    }
  };

  const handleScanOnly = async () => {
    setError(null);
    setSavedNotice(null);
    setScanResultNotice(null);
    setResolvingPhase("scanning");
    try {
      const scanRes = await scanPlan(runId, steps, notes);
      applyScanOutcome(scanRes);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to scan plan");
    } finally {
      setResolvingPhase("idle");
    }
  };

  const busyResolving = resolvingPhase !== "idle";
  const blockingCount = plan.ambiguities.filter((a) => a.severity === "blocking").length;
  const warningCount = plan.ambiguities.filter((a) => a.severity !== "blocking").length;

  const testEnvironment = options?.test_environment ?? true;
  const missingDataAmbiguities = plan.ambiguities.filter(isMissingDataAmbiguity);
  const localMissingSteps = steps.filter(isMissingInputStep);
  const firstMissingStep =
    localMissingSteps[0] ??
    steps.find((s) => plan.missing_data_step_ids?.includes(s.id)) ??
    (missingDataAmbiguities[0]
      ? resolveStepForAmbiguity(missingDataAmbiguities[0].step_id, steps)
      : null);
  const showMissingDataNotice =
    testEnvironment &&
    !plan.test_data_applied &&
    ((plan.missing_data_step_ids?.length ?? 0) > 0 ||
      missingDataAmbiguities.length > 0 ||
      localMissingSteps.length > 0);

  return (
    <div className="space-y-5 border border-slate-200 bg-white p-4 sm:p-6 dark:border-[#122030] dark:bg-[#060d15]">
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-200 pb-4 dark:border-[#122030]">
        <div className="min-w-0 flex-1">
          <span className="font-mono text-[11px] uppercase tracking-wider text-amber-700 dark:text-[#eab354]">
            Plan Review &amp; Edit
          </span>
          <h2 className="mt-1 break-words font-serif text-xl font-normal text-slate-900 dark:text-slate-100">
            {plan.doc_title}
          </h2>
          <p className="mt-1 break-words font-mono text-xs text-slate-500 dark:text-slate-400">
            Model: <span className="text-slate-900 dark:text-slate-200">{plan.model_used}</span>{" "}
            &middot; Scope:{" "}
            <span className="text-slate-900 dark:text-slate-200">
              {plan.workflow_scope === "whole_app" ? "Whole App" : "Single Flow"}
            </span>
            {plan.discovered_routes && plan.discovered_routes.length > 0 && (
              <>
                {" "}&middot; Routes:{" "}
                <span className="text-slate-900 dark:text-slate-200">{plan.discovered_routes.length}</span>
              </>
            )}{" "}
            &middot; Target:{" "}
            <span className="text-slate-900 dark:text-slate-200">{plan.target_url}</span>
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={addStep}
            className="inline-flex h-9 items-center border border-slate-300 bg-white px-3.5 font-mono text-[11px] font-medium uppercase tracking-wider text-slate-800 transition hover:border-amber-600 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-200 dark:hover:border-[#eab354]"
          >
            + Add Step
          </button>
          <button
            type="button"
            onClick={handleSave}
            disabled={saving || starting || busyResolving}
            className="inline-flex h-9 items-center border border-slate-300 bg-white px-4 font-mono text-[11px] font-medium uppercase tracking-wider text-slate-900 transition hover:border-amber-600 disabled:opacity-60 dark:border-[#1b2f44] dark:bg-[#050b12] dark:text-slate-100 dark:hover:border-[#eab354]"
          >
            {saving ? "Saving..." : "Save Plan"}
          </button>
          <button
            type="button"
            onClick={handleStart}
            disabled={saving || starting || busyResolving || steps.length === 0}
            className="inline-flex h-9 items-center bg-[#eab354] px-4 font-mono text-[11px] font-bold uppercase tracking-wider text-[#081018] transition hover:bg-[#f2be66] disabled:opacity-60"
          >
            {starting ? "Starting..." : "Start Run"}
          </button>
        </div>
      </div>

      {(plan.ambiguities.length > 0 || busyResolving || scanResultNotice !== null) && (
        <div
          className={`space-y-2.5 border p-4 ${
            blockingCount > 0
              ? "border-rose-300/90 bg-rose-50/40 dark:border-rose-500/40 dark:bg-rose-950/20"
              : plan.ambiguities.length > 0
              ? "border-amber-300/90 bg-amber-50/40 dark:border-amber-500/40 dark:bg-amber-950/15"
              : "border-emerald-300/90 bg-emerald-50/40 dark:border-emerald-500/40 dark:bg-emerald-950/20"
          }`}
          aria-label="Ambiguity warnings"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="font-serif text-sm font-semibold text-slate-900 dark:text-slate-100">
                {blockingCount > 0
                  ? `Blocking Issues & Warnings (${blockingCount} blocking${warningCount > 0 ? ` · ${warningCount} warning${warningCount === 1 ? "" : "s"}` : ""})`
                  : warningCount > 0
                  ? `Plan Warnings (${warningCount} warning${warningCount === 1 ? "" : "s"})`
                  : "Plan Scan"}
              </h3>
              <p className="font-mono text-[11px] text-slate-600 dark:text-slate-400">
                {busyResolving
                  ? resolvingPhase === "resolving"
                    ? "Step 1/2: Resolving plan errors with AI..."
                    : "Step 2/2: Scanning updated plan for remaining errors or warnings..."
                  : plan.ambiguities.length > 0
                  ? "Resolve blocking errors/warnings with AI and automatically re-scan the plan."
                  : "Re-scan anytime after editing steps."}
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={busyResolving || prompting || saving || starting}
                onClick={() => void handleScanOnly()}
                className="inline-flex h-8 items-center border border-slate-300 bg-white px-3 font-mono text-[11px] font-bold uppercase tracking-wider text-slate-800 transition hover:border-amber-600 disabled:opacity-60 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-200 dark:hover:border-[#eab354]"
              >
                {resolvingPhase === "scanning" ? "Scanning..." : "Scan Plan"}
              </button>
              {plan.ambiguities.length > 0 && (
                <button
                  type="button"
                  disabled={busyResolving || prompting || saving || starting}
                  onClick={() => void handleResolveAndScan()}
                  className="inline-flex h-8 items-center bg-[#eab354] px-3 font-mono text-[11px] font-bold uppercase tracking-wider text-[#081018] transition hover:bg-[#f2be66] disabled:opacity-60"
                >
                  {resolvingPhase === "resolving"
                    ? "Resolving with AI..."
                    : resolvingPhase === "scanning"
                    ? "Scanning plan..."
                    : "Resolve with AI"}
                </button>
              )}
            </div>
          </div>

          {scanResultNotice && (
            <div
              role="status"
              aria-label="Plan scan result"
              className={`border px-3.5 py-2.5 font-mono text-xs ${
                scanResultNotice.kind === "clean"
                  ? "border-emerald-300 bg-emerald-50 text-emerald-800 dark:border-emerald-500/40 dark:bg-emerald-950/40 dark:text-emerald-200"
                  : "border-rose-300 bg-rose-50 text-rose-800 dark:border-rose-500/40 dark:bg-rose-950/40 dark:text-rose-200"
              }`}
            >
              {scanResultNotice.message}
              {scanResultNotice.kind === "issues" &&
                " Review the remaining items below, edit steps, or click Resolve with AI again."}
            </div>
          )}

          {plan.ambiguities.map((amb, idx) => {
            const matchedStep = resolveStepForAmbiguity(amb.step_id, steps);
            return (
              <div
                key={`${amb.step_id ?? "global"}-${idx}`}
                role="status"
                className={`border px-4 py-3 text-sm ${
                  amb.severity === "blocking"
                    ? "border-rose-300 bg-rose-50 text-rose-800 dark:border-rose-500/40 dark:bg-rose-950/40 dark:text-rose-200"
                    : "border-amber-300 bg-amber-50 text-amber-800 dark:border-amber-500/40 dark:bg-amber-950/30 dark:text-amber-200"
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2 font-serif font-semibold">
                    <span className="border border-current/25 px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider">
                      {amb.severity}
                    </span>
                    {amb.step_id && <span className="font-mono text-xs opacity-80">[{amb.step_id}]</span>}
                    <span>{amb.message}</span>
                  </div>
                  <div className="flex shrink-0 flex-wrap items-center gap-2">
                    <button
                      type="button"
                      disabled={busyResolving || prompting || saving || starting}
                      onClick={() => void handleResolveAndScan(amb)}
                      aria-label={`Resolve ${amb.severity} issue with AI`}
                      className="inline-flex h-7 items-center bg-[#eab354] px-2.5 font-mono text-[10px] font-bold uppercase tracking-wider text-[#081018] transition hover:bg-[#f2be66] disabled:opacity-60"
                    >
                      {resolvingPhase === "resolving"
                        ? "Resolving..."
                        : resolvingPhase === "scanning"
                        ? "Scanning..."
                        : "Resolve with AI"}
                    </button>
                    {matchedStep && (
                      <button
                        type="button"
                        onClick={() =>
                          goToStep(
                            matchedStep.id,
                            amb.kind === "missing_data" || amb.kind === "ambiguous_target"
                          )
                        }
                        className="inline-flex h-7 items-center border border-current/35 bg-white/80 px-2.5 font-mono text-[10px] font-bold uppercase tracking-wider text-current transition hover:bg-white dark:bg-[#050b12]/80 dark:hover:bg-[#050b12]"
                      >
                        Go to Step #{matchedStep.order}
                      </button>
                    )}
                  </div>
                </div>
                {amb.suggestion && <p className="mt-1 font-mono text-xs opacity-90">{amb.suggestion}</p>}
              </div>
            );
          })}
        </div>
      )}

      {showMissingDataNotice && (
        <div
          role="status"
          aria-label="Test data notification"
          className="flex flex-col justify-between gap-3 border border-amber-400 bg-amber-50/80 px-4 py-3 sm:flex-row sm:items-center dark:border-[#eab354]/50 dark:bg-[#111c2a]"
        >
          <div className="space-y-1">
            <p className="font-serif text-sm font-semibold text-amber-900 dark:text-[#f5d08a]">
              Test Environment &mdash; Missing Details
            </p>
            <p className="font-mono text-xs text-amber-800 dark:text-slate-200">
              You haven&apos;t provided the details for some fields. Please provide them below, or should I use mine (generated test data)?
            </p>
          </div>
          <div className="flex shrink-0 flex-wrap items-center gap-2">
            {firstMissingStep && (
              <button
                type="button"
                onClick={() => goToStep(firstMissingStep.id, true)}
                className="inline-flex h-8 items-center border border-amber-600/60 bg-white px-3 font-mono text-[11px] font-bold uppercase tracking-wider text-amber-900 transition hover:bg-amber-50 dark:border-[#9e7738] dark:bg-[#050b12] dark:text-[#eab354] dark:hover:bg-[#091522]"
              >
                Provide Details
              </button>
            )}
            <button
              type="button"
              disabled={busyResolving || prompting || saving || starting}
              onClick={() => void handlePromptAction("", true)}
              className="inline-flex h-8 items-center bg-[#eab354] px-3 font-mono text-[11px] font-bold uppercase tracking-wider text-[#081018] transition hover:bg-[#f2be66] disabled:opacity-60"
            >
              {prompting ? "Applying..." : "Use Agent Test Data"}
            </button>
          </div>
        </div>
      )}

      <div
        aria-label="Prompt agent"
        className="space-y-2 border border-slate-200 bg-slate-50/70 p-4 dark:border-[#122030] dark:bg-[#050b12]"
      >
        <label htmlFor="plan-agent-prompt" className="block font-serif text-xs font-medium text-slate-700 dark:text-slate-300">
          Prompt Agent (act on instructions, modify steps, or supply test data)
        </label>
        {options?.agent_prompt && (
          <p className="break-words font-mono text-[11px] text-amber-800 dark:text-[#eab354]">
            Active Prompt: {options.agent_prompt}
          </p>
        )}
        <div className="flex flex-col gap-2 sm:flex-row">
          <input
            id="plan-agent-prompt"
            aria-label="Agent prompt"
            type="text"
            value={agentPrompt}
            onChange={(e) => setAgentPrompt(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && agentPrompt.trim() && !busyResolving && !prompting && !starting) {
                e.preventDefault();
                void handlePromptAction(agentPrompt, false);
              }
            }}
            placeholder="e.g. Use test data for all empty fields, or Change step 2 to fill at once..."
            className={FIELD_CLASS}
          />
          <button
            type="button"
            disabled={busyResolving || prompting || saving || starting || !agentPrompt.trim()}
            onClick={() => void handlePromptAction(agentPrompt, false)}
            className="inline-flex h-9 shrink-0 items-center bg-[#eab354] px-4 font-mono text-[11px] font-bold uppercase tracking-wider text-[#081018] transition hover:bg-[#f2be66] disabled:opacity-60"
          >
            {prompting ? "Applying..." : "Apply Prompt"}
          </button>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="border border-rose-300 bg-rose-50 px-4 py-2.5 font-mono text-xs text-rose-700 dark:border-rose-500/40 dark:bg-rose-950/50 dark:text-rose-200"
        >
          {error}
        </div>
      )}
      {savedNotice && (
        <div className="border border-emerald-300 bg-emerald-50 px-4 py-2.5 font-mono text-xs text-emerald-700 dark:border-emerald-500/40 dark:bg-emerald-950/40 dark:text-emerald-200">
          {savedNotice}
        </div>
      )}

      <div className="space-y-3 border border-slate-200 bg-slate-50/50 p-4 dark:border-[#122030] dark:bg-[#050b12]">
        <label className="flex cursor-pointer items-center justify-between gap-4">
          <div>
            <span className="block font-serif text-sm text-slate-900 dark:text-slate-100">
              Voice Narration (Manual Gemini 3.8 TTS)
            </span>
            <span className="mt-0.5 block font-mono text-[11px] text-slate-500 dark:text-slate-400">
              {narrate
                ? `Active Main Video Voice: ${ttsVoice} — narrates across all steps and exports separate MP3 + timestamps.`
                : "Select a voice or enable Voice Narration to apply one main voiceover across the entire video."}
            </span>
          </div>
          <input
            aria-label="Enable Voice Narration"
            type="checkbox"
            checked={narrate}
            onChange={(e) => {
              setNarrate(e.target.checked);
              setNarrationTouched(true);
            }}
            className="h-4 w-4 shrink-0 accent-amber-600 dark:accent-[#eab354]"
          />
        </label>

        <div className="grid gap-3 border-t border-slate-200 pt-3 md:grid-cols-3 dark:border-[#122030]">
          <div className="space-y-1">
            <label className="block font-serif text-xs text-slate-600 dark:text-slate-400">
              TTS Model
            </label>
            <select
              aria-label="Plan TTS Model"
              value={ttsModel}
              onChange={(e) => {
                setTtsModel(e.target.value);
                setNarrationTouched(true);
              }}
              className={FIELD_CLASS}
            >
              {modelChoices.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </div>
          <div className="space-y-1">
            <label className="block font-serif text-xs text-slate-600 dark:text-slate-400">
              Audio Voice
            </label>
            <div className="flex items-stretch gap-1.5">
              <select
                aria-label="Plan TTS Voice"
                value={ttsVoice}
                onChange={(e) => {
                  const nextVoice = e.target.value;
                  setPreviewError(null);
                  setTtsVoice(nextVoice);
                  setNarrate(true);
                  setNarrationTouched(true);
                  void playVoicePreview(nextVoice, ttsModel, ttsStyle, setPreviewError);
                }}
                className={`${FIELD_CLASS} flex-1`}
              >
                {voices.map((v) => (
                  <option key={v.name} value={v.name}>
                    {v.name}
                    {v.gender ? ` (${v.gender})` : ""}
                  </option>
                ))}
              </select>
              <button
                type="button"
                onClick={() => {
                  setPreviewError(null);
                  void playVoicePreview(ttsVoice, ttsModel, ttsStyle, setPreviewError);
                }}
                aria-label="Preview selected plan voice"
                title="Play voice preview"
                className="inline-flex h-9 w-9 shrink-0 items-center justify-center border border-slate-300 bg-white text-slate-700 transition hover:border-amber-600 hover:text-amber-700 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-200 dark:hover:border-[#eab354] dark:hover:text-[#eab354]"
              >
                <svg className="h-3.5 w-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                  <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
                  <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
                  <path d="M19.07 4.93a10 10 0 0 1 0 14.14" />
                </svg>
              </button>
            </div>
          </div>
          <div className="space-y-1">
            <label className="block font-serif text-xs text-slate-600 dark:text-slate-400">
              Delivery Style
            </label>
            <input
              aria-label="Plan TTS Style"
              type="text"
              value={ttsStyle}
              onChange={(e) => {
                setTtsStyle(e.target.value);
                setNarrationTouched(true);
              }}
              className={FIELD_CLASS}
            />
          </div>
        </div>

        {previewError && (
          <div
            role="alert"
            className="border border-rose-300 bg-rose-50 px-3 py-2 font-mono text-xs text-rose-700 dark:border-rose-500/40 dark:bg-rose-950/50 dark:text-rose-200"
          >
            {previewError}
          </div>
        )}
      </div>

      <div className="space-y-3">
        {steps.map((step, idx) => (
          <div
            key={step.id}
            id={`plan-step-${step.id}`}
            tabIndex={-1}
            ref={(el) => {
              stepCardRefs.current[step.id] = el;
            }}
            data-highlighted={highlightedStepId === step.id ? "true" : undefined}
            className={`space-y-3 border bg-white p-4 transition dark:bg-[#050b12] ${
              highlightedStepId === step.id
                ? "border-amber-500 ring-2 ring-amber-500/60 dark:border-[#eab354] dark:ring-[#eab354]/60"
                : "border-slate-200 dark:border-[#122030]"
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex min-w-0 flex-1 items-center gap-2.5">
                <span className="flex h-7 w-7 shrink-0 items-center justify-center border border-amber-600/40 bg-amber-50 font-mono text-xs font-semibold tabular-nums text-amber-800 dark:border-[#9e7738]/60 dark:bg-[#09131e] dark:text-[#eab354]">
                  {idx + 1}
                </span>
                <input
                  aria-label={`Step ${idx + 1} title`}
                  type="text"
                  value={step.title}
                  onChange={(e) => updateStepField(idx, "title", e.target.value)}
                  className="h-9 min-w-0 max-w-md flex-1 border border-slate-300 bg-white px-3 font-serif text-sm text-slate-900 focus:border-amber-600 focus:outline-none dark:border-[#18293b] dark:bg-[#060d15] dark:text-slate-100 dark:focus:border-[#eab354]"
                />
              </div>

              <div className="flex items-center gap-4">
                <label className="flex cursor-pointer items-center gap-1.5 font-mono text-xs text-slate-700 dark:text-slate-300">
                  <input
                    type="checkbox"
                    checked={step.critical}
                    onChange={(e) => updateStepField(idx, "critical", e.target.checked)}
                    className="h-3.5 w-3.5 accent-amber-600 dark:accent-[#eab354]"
                  />
                  Critical
                </label>
                <label className="flex cursor-pointer items-center gap-1.5 font-mono text-xs text-slate-700 dark:text-slate-300">
                  <input
                    type="checkbox"
                    checked={step.confirmed}
                    onChange={(e) => updateStepField(idx, "confirmed", e.target.checked)}
                    className="h-3.5 w-3.5 accent-amber-600 dark:accent-[#eab354]"
                  />
                  Confirmed
                </label>
                <button
                  type="button"
                  onClick={() => removeStep(idx)}
                  className="font-mono text-[11px] uppercase tracking-wider text-slate-500 transition hover:text-rose-600 dark:text-slate-400 dark:hover:text-rose-400"
                >
                  Delete
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <div className="space-y-1">
                <label className="block font-serif text-xs text-slate-600 dark:text-slate-400">
                  Action
                </label>
                <select
                  aria-label={`Step ${idx + 1} action`}
                  value={step.action_hint}
                  onChange={(e) => updateStepField(idx, "action_hint", e.target.value as PlanActionHint)}
                  className={FIELD_CLASS}
                >
                  {ACTION_HINTS.map((hint) => (
                    <option key={hint} value={hint}>
                      {hint}
                    </option>
                  ))}
                </select>
              </div>

              <div className="space-y-1">
                <label className="block font-serif text-xs text-slate-600 dark:text-slate-400">
                  Input Mode
                </label>
                <select
                  aria-label={`Step ${idx + 1} input mode`}
                  value={step.input_mode ?? "human_type"}
                  onChange={(e) => updateStepField(idx, "input_mode", e.target.value as InputMode)}
                  className={FIELD_CLASS}
                >
                  <option value="human_type">Human Type</option>
                  <option value="fill_at_once">Add At Once</option>
                </select>
              </div>

              <div className="space-y-1">
                <label className="block font-serif text-xs text-slate-600 dark:text-slate-400">
                  Target Description
                </label>
                <input
                  aria-label={`Step ${idx + 1} target`}
                  type="text"
                  value={step.target_description}
                  onChange={(e) => updateStepField(idx, "target_description", e.target.value)}
                  className={FIELD_CLASS}
                />
              </div>

              <div className="space-y-1">
                <label className="block font-serif text-xs text-slate-600 dark:text-slate-400">
                  Input Value / Secret Placeholder
                </label>
                <input
                  aria-label={`Step ${idx + 1} input`}
                  type="text"
                  value={step.input_value ?? ""}
                  onChange={(e) => updateStepField(idx, "input_value", e.target.value || null)}
                  placeholder="Optional (e.g. {{secret:password}})"
                  className={FIELD_CLASS}
                />
              </div>
            </div>

            <div className="space-y-1">
              <label className="block font-serif text-xs text-slate-600 dark:text-slate-400">
                What This Step Will Do (LLM Explanation)
              </label>
              <input
                aria-label={`Step ${idx + 1} explanation`}
                type="text"
                value={step.intent}
                onChange={(e) => updateStepField(idx, "intent", e.target.value)}
                placeholder="Plain-language explanation of what this step will perform"
                className={FIELD_CLASS}
              />
            </div>

            <div className="grid gap-3 md:grid-cols-2">
              <div className="space-y-1">
                <label className="block font-serif text-xs text-slate-600 dark:text-slate-400">
                  Expected Outcome
                </label>
                <input
                  aria-label={`Step ${idx + 1} expected outcome`}
                  type="text"
                  value={step.expected_outcome}
                  onChange={(e) => updateStepField(idx, "expected_outcome", e.target.value)}
                  className={FIELD_CLASS}
                />
              </div>

              <div className="space-y-1">
                <label className="block font-serif text-xs text-slate-600 dark:text-slate-400">
                  Narration Script (Optional)
                </label>
                <input
                  aria-label={`Step ${idx + 1} narration`}
                  type="text"
                  value={step.narration_text ?? ""}
                  onChange={(e) => updateStepField(idx, "narration_text", e.target.value || null)}
                  placeholder={step.intent || step.title}
                  className={FIELD_CLASS}
                />
              </div>
            </div>
          </div>
        ))}
      </div>

      <div className="space-y-1.5 border-t border-slate-200 pt-4 dark:border-[#122030]">
        <label htmlFor="plan-notes" className="block font-serif text-xs font-medium text-slate-600 dark:text-slate-400">
          Reviewer Notes
        </label>
        <input
          id="plan-notes"
          type="text"
          value={notes}
          onChange={(e) => setNotes(e.target.value)}
          className={FIELD_CLASS}
        />
      </div>
    </div>
  );
}
