import { useEffect, useState } from "react";
import { startRun, updatePlan } from "../api/client";
import type { Plan, PlanActionHint, PlanStep, RunDetail, RunOptions } from "../types";

interface PlanEditorProps {
  runId: string;
  plan: Plan;
  options?: RunOptions;
  onPlanSaved: (updated: Plan, updatedOptions?: Partial<RunOptions>) => void;
  onStarted: (run: RunDetail) => void;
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

export function PlanEditor({ runId, plan, options, onPlanSaved, onStarted }: PlanEditorProps) {
  const [steps, setSteps] = useState<PlanStep[]>(plan.steps);
  const [notes, setNotes] = useState<string>(plan.notes ?? "");
  const [narrate, setNarrate] = useState<boolean>(options?.narrate ?? false);
  const [ttsModel, setTtsModel] = useState<string>(options?.tts_model ?? "gemini-3.8-flash-tts");
  const [ttsVoice, setTtsVoice] = useState<string>(options?.tts_voice ?? "Kore");
  const [ttsStyle, setTtsStyle] = useState<string>(
    options?.tts_style ?? "clear, calm, professional software walkthrough"
  );
  const [narrationTouched, setNarrationTouched] = useState(false);
  const [saving, setSaving] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);

  useEffect(() => {
    setSteps(plan.steps);
    setNotes(plan.notes ?? "");
  }, [plan]);

  useEffect(() => {
    if (!options) return;
    setNarrate(options.narrate ?? false);
    setTtsModel(options.tts_model ?? "gemini-3.8-flash-tts");
    setTtsVoice(options.tts_voice ?? "Kore");
    setTtsStyle(options.tts_style ?? "clear, calm, professional software walkthrough");
  }, [options]);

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

  return (
    <div className="space-y-5 rounded-2xl border border-slate-800 bg-slate-900/70 p-6 shadow-xl">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <span className="text-xs font-semibold uppercase tracking-wider text-blue-400">
            Plan Review & Edit
          </span>
          <h2 className="text-xl font-semibold text-white">{plan.doc_title}</h2>
          <p className="text-xs text-slate-400">
            Model: <span className="text-slate-200">{plan.model_used}</span> • Target:{" "}
            <span className="text-slate-200">{plan.target_url}</span>
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={addStep}
            className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700"
          >
            + Add Step
          </button>
          <button
            type="button"
            onClick={handleSave}
            disabled={saving || starting}
            className="rounded-lg border border-slate-600 bg-slate-800 px-4 py-2 text-sm font-medium text-white hover:bg-slate-700 disabled:opacity-60"
          >
            {saving ? "Saving..." : "Save Plan"}
          </button>
          <button
            type="button"
            onClick={handleStart}
            disabled={saving || starting || steps.length === 0}
            className="rounded-lg bg-emerald-600 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-500 disabled:opacity-60"
          >
            {starting ? "Starting..." : "Start Run"}
          </button>
        </div>
      </div>

      {plan.ambiguities.length > 0 && (
        <div className="space-y-2" aria-label="Ambiguity warnings">
          {plan.ambiguities.map((amb, idx) => (
            <div
              key={`${amb.step_id ?? "global"}-${idx}`}
              role="status"
              className={`rounded-xl border px-4 py-3 text-sm ${
                amb.severity === "blocking"
                  ? "border-rose-500/40 bg-rose-950/50 text-rose-200"
                  : "border-amber-500/40 bg-amber-950/40 text-amber-200"
              }`}
            >
              <div className="flex items-center gap-2 font-semibold">
                <span className="rounded px-1.5 py-0.5 text-xs uppercase tracking-wide bg-black/30">
                  {amb.severity}
                </span>
                {amb.step_id && <span className="text-xs opacity-80">[{amb.step_id}]</span>}
                <span>{amb.message}</span>
              </div>
              {amb.suggestion && <p className="mt-1 text-xs opacity-90">{amb.suggestion}</p>}
            </div>
          ))}
        </div>
      )}

      {error && (
        <div role="alert" className="rounded-lg border border-rose-500/40 bg-rose-950/60 px-4 py-2 text-sm text-rose-200">
          {error}
        </div>
      )}
      {savedNotice && (
        <div className="rounded-lg border border-emerald-500/40 bg-emerald-950/40 px-4 py-2 text-sm text-emerald-200">
          {savedNotice}
        </div>
      )}

      <div className="rounded-xl border border-slate-800 bg-slate-950/50 p-4 space-y-3">
        <label className="flex items-center justify-between gap-3">
          <div>
            <span className="block text-sm font-medium text-slate-200">
              Voice Narration (Manual Gemini 3.8 TTS)
            </span>
            <span className="block text-xs text-slate-400">
              Bakes synced narration directly into MP4 and generates downloadable MP3 + timestamp files.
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
            className="h-4 w-4 rounded border-slate-700 bg-slate-900 text-blue-600"
          />
        </label>

        {narrate && (
          <div className="grid gap-3 pt-1 md:grid-cols-3">
            <div>
              <label className="block text-xs text-slate-400">TTS Model</label>
              <select
                aria-label="Plan TTS Model"
                value={ttsModel}
                onChange={(e) => {
                  setTtsModel(e.target.value);
                  setNarrationTouched(true);
                }}
                className="mt-1 w-full rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-sm text-white"
              >
                <option value="gemini-3.8-flash-tts">gemini-3.8-flash-tts</option>
                <option value="gemini-3.8-flash-lite-tts">gemini-3.8-flash-lite-tts</option>
              </select>
            </div>
            <div>
              <label className="block text-xs text-slate-400">Voice</label>
              <input
                aria-label="Plan TTS Voice"
                type="text"
                value={ttsVoice}
                onChange={(e) => {
                  setTtsVoice(e.target.value);
                  setNarrationTouched(true);
                }}
                className="mt-1 w-full rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-sm text-white"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-400">Delivery Style</label>
              <input
                aria-label="Plan TTS Style"
                type="text"
                value={ttsStyle}
                onChange={(e) => {
                  setTtsStyle(e.target.value);
                  setNarrationTouched(true);
                }}
                className="mt-1 w-full rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-sm text-white"
              />
            </div>
          </div>
        )}
      </div>

      <div className="space-y-3">
        {steps.map((step, idx) => (
          <div
            key={step.id}
            className="rounded-xl border border-slate-800 bg-slate-950/70 p-4 space-y-3"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className="flex h-6 w-6 items-center justify-center rounded-full bg-blue-600/20 text-xs font-bold text-blue-300">
                  {idx + 1}
                </span>
                <input
                  aria-label={`Step ${idx + 1} title`}
                  type="text"
                  value={step.title}
                  onChange={(e) => updateStepField(idx, "title", e.target.value)}
                  className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-sm font-medium text-white"
                />
              </div>

              <div className="flex items-center gap-4">
                <label className="flex items-center gap-1.5 text-xs text-slate-300">
                  <input
                    type="checkbox"
                    checked={step.critical}
                    onChange={(e) => updateStepField(idx, "critical", e.target.checked)}
                  />
                  Critical
                </label>
                <label className="flex items-center gap-1.5 text-xs text-slate-300">
                  <input
                    type="checkbox"
                    checked={step.confirmed}
                    onChange={(e) => updateStepField(idx, "confirmed", e.target.checked)}
                  />
                  Confirmed
                </label>
                <button
                  type="button"
                  onClick={() => removeStep(idx)}
                  className="text-xs text-slate-400 hover:text-rose-400"
                >
                  Delete
                </button>
              </div>
            </div>

            <div className="grid gap-3 md:grid-cols-3">
              <div>
                <label className="block text-xs text-slate-400">Action</label>
                <select
                  aria-label={`Step ${idx + 1} action`}
                  value={step.action_hint}
                  onChange={(e) => updateStepField(idx, "action_hint", e.target.value as PlanActionHint)}
                  className="mt-1 w-full rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-sm text-white"
                >
                  {ACTION_HINTS.map((hint) => (
                    <option key={hint} value={hint}>
                      {hint}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-xs text-slate-400">Target Description</label>
                <input
                  aria-label={`Step ${idx + 1} target`}
                  type="text"
                  value={step.target_description}
                  onChange={(e) => updateStepField(idx, "target_description", e.target.value)}
                  className="mt-1 w-full rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-sm text-white"
                />
              </div>

              <div>
                <label className="block text-xs text-slate-400">Input Value / Secret Placeholder</label>
                <input
                  aria-label={`Step ${idx + 1} input`}
                  type="text"
                  value={step.input_value ?? ""}
                  onChange={(e) => updateStepField(idx, "input_value", e.target.value || null)}
                  placeholder="Optional (e.g. {{secret:password}})"
                  className="mt-1 w-full rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-sm text-white"
                />
              </div>
            </div>

            <div>
              <label className="block text-xs text-slate-400">Expected Outcome</label>
              <input
                aria-label={`Step ${idx + 1} expected outcome`}
                type="text"
                value={step.expected_outcome}
                onChange={(e) => updateStepField(idx, "expected_outcome", e.target.value)}
                className="mt-1 w-full rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-sm text-white"
              />
            </div>

            <div>
              <label className="block text-xs text-slate-400">Narration Script (Optional)</label>
              <input
                aria-label={`Step ${idx + 1} narration`}
                type="text"
                value={step.narration_text ?? ""}
                onChange={(e) => updateStepField(idx, "narration_text", e.target.value || null)}
                placeholder={step.intent || step.title}
                className="mt-1 w-full rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-sm text-white placeholder:text-slate-600"
              />
            </div>
          </div>
        ))}
      </div>

      <div>
        <label htmlFor="plan-notes" className="block text-xs font-medium text-slate-400">
          Reviewer Notes
        </label>
        <input
          id="plan-notes"
          type="text"
          value={notes}
          onChange={(e) => setNotes(e.target.value)}
          className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
        />
      </div>
    </div>
  );
}
