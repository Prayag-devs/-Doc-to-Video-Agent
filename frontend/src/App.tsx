import { useEffect, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { getRun, listRuns, retryRun } from "./api/client";
import { LiveRunView } from "./components/LiveRunView";
import { NewRunForm } from "./components/NewRunForm";
import { PlanEditor } from "./components/PlanEditor";
import { ResultView } from "./components/ResultView";
import { EditVideoView } from "./components/EditVideoView";
import { CreateAudioView } from "./components/CreateAudioView";
import type { Plan, RunDetail, RunOptions } from "./types";

type TabMode = "new" | "plan" | "live" | "result" | "edit" | "audio";
type ThemeMode = "light" | "dark";

const THEME_STORAGE_KEY = "doc2video-theme";

function readInitialTheme(): ThemeMode {
  if (typeof document !== "undefined" && document.documentElement.classList.contains("dark")) {
    return "dark";
  }
  try {
    return localStorage.getItem(THEME_STORAGE_KEY) === "dark" ? "dark" : "light";
  } catch {
    return "light";
  }
}

export function App() {
  const queryClient = useQueryClient();
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [tab, setTab] = useState<TabMode>("new");
  const [theme, setTheme] = useState<ThemeMode>(readInitialTheme);
  const [retryingRunId, setRetryingRunId] = useState<string | null>(null);
  const [retryError, setRetryError] = useState<string | null>(null);
  const [inspectedModelRunId, setInspectedModelRunId] = useState<string | null>(null);
  const [focusPlanStepId, setFocusPlanStepId] = useState<string | null>(null);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === "dark") {
      root.classList.add("dark");
    } else {
      root.classList.remove("dark");
    }
    try {
      localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  const toggleTheme = () => {
    setTheme((prev) => (prev === "light" ? "dark" : "light"));
  };

  const runsQuery = useQuery({
    queryKey: ["runs"],
    queryFn: listRuns,
    refetchInterval: 4000,
  });

  const activeRunQuery = useQuery({
    queryKey: ["run", selectedRunId],
    queryFn: () => getRun(selectedRunId!),
    enabled: Boolean(selectedRunId),
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      return status === "planned" ||
        status === "pending" ||
        status === "completed" ||
        status === "failed" ||
        status === "cancelled"
        ? false
        : 1500;
    },
  });

  const activeRun = activeRunQuery.data ?? null;

  const handleCreated = (run: RunDetail) => {
    setSelectedRunId(run.id);
    queryClient.setQueryData(["run", run.id], run);
    void queryClient.invalidateQueries({ queryKey: ["runs"] });
    setTab("plan");
  };

  const handlePlanSaved = (updatedPlan: Plan, updatedOptions?: Partial<RunOptions>) => {
    if (!activeRun) return;
    queryClient.setQueryData<RunDetail>(["run", activeRun.id], {
      ...activeRun,
      plan: updatedPlan,
      options: updatedOptions ? { ...activeRun.options, ...updatedOptions } : activeRun.options,
    });
  };

  const handleStarted = (startedRun: RunDetail) => {
    queryClient.setQueryData(["run", startedRun.id], startedRun);
    setTab("live");
  };

  const handleRetry = async (targetRun: RunDetail) => {
    if (retryingRunId !== null) return;
    setRetryError(null);
    setRetryingRunId(targetRun.id);
    try {
      const updated = await retryRun(targetRun.id);
      queryClient.setQueryData(["run", updated.id], updated);
      queryClient.setQueryData<RunDetail[]>(["runs"], (prev) =>
        prev ? prev.map((item) => (item.id === updated.id ? updated : item)) : [updated]
      );
      void queryClient.invalidateQueries({ queryKey: ["runs"] });
      setSelectedRunId(updated.id);
      setTab("live");
    } catch (err) {
      setRetryError(err instanceof Error ? err.message : "Failed to retry run");
    } finally {
      setRetryingRunId(null);
    }
  };

  const inspectedRun = (runsQuery.data ?? []).find((r) => r.id === inspectedModelRunId) ?? null;

  const navLinkClass = (isActive: boolean) =>
    `font-serif text-sm transition-colors ${
      isActive
        ? "text-amber-700 underline underline-offset-4 dark:text-[#eab354]"
        : "text-slate-600 hover:text-slate-950 dark:text-slate-300 dark:hover:text-[#eab354]"
    }`;

  return (
    <div className="min-h-screen overflow-x-hidden bg-white text-slate-900 transition-colors dark:bg-[#050a11] dark:text-slate-100">
      <header className="border-b border-slate-200 bg-white dark:border-[#122030] dark:bg-[#050b12]">
        <div className="mx-auto flex min-h-14 max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-2 sm:px-6">
          <button
            type="button"
            onClick={() => setTab("new")}
            className="flex items-center gap-2.5 text-left focus:outline-none"
            aria-label="Doc2Video Home"
          >
            <svg
              className="h-6 w-6 text-amber-700 dark:text-[#c98a4b]"
              viewBox="0 0 24 24"
              fill="currentColor"
              aria-hidden="true"
            >
              <path d="M4 5.5A1.5 1.5 0 0 1 5.5 4h9A1.5 1.5 0 0 1 16 5.5v2.382l3.447-1.724A1 1 0 0 1 21 7.053v9.894a1 1 0 0 1-1.553.895L16 16.118V18.5a1.5 1.5 0 0 1-1.5 1.5h-9A1.5 1.5 0 0 1 4 18.5v-13Z" />
            </svg>
            <span className="font-serif text-sm font-medium tracking-tight text-slate-900 dark:text-slate-100">
              Doc2Video
            </span>
          </button>

          <div className="flex items-center gap-6">
            <nav aria-label="Workflow sections" className="flex flex-wrap items-center gap-5">
              <button type="button" onClick={() => setTab("new")} className={navLinkClass(tab === "new")}>
                New Run
              </button>
              <button type="button" onClick={() => setTab("edit")} className={navLinkClass(tab === "edit")}>
                Edit Video
              </button>
              <button type="button" onClick={() => setTab("audio")} className={navLinkClass(tab === "audio")}>
                Create Audio
              </button>
              {activeRun?.plan && (
                <button type="button" onClick={() => setTab("plan")} className={navLinkClass(tab === "plan")}>
                  Plan Review
                </button>
              )}
              {activeRun && (
                <button type="button" onClick={() => setTab("live")} className={navLinkClass(tab === "live")}>
                  Live Run
                </button>
              )}
              {activeRun?.status === "completed" && (
                <button type="button" onClick={() => setTab("result")} className={navLinkClass(tab === "result")}>
                  Result
                </button>
              )}
            </nav>

            <button
              type="button"
              onClick={toggleTheme}
              aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
              aria-pressed={theme === "dark"}
              title={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
              className="inline-flex h-8 w-8 items-center justify-center rounded-md text-slate-600 transition hover:bg-slate-100 hover:text-slate-950 dark:text-slate-300 dark:hover:bg-[#0d1926] dark:hover:text-[#eab354]"
            >
              {theme === "dark" ? (
                <svg className="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <circle cx="12" cy="12" r="4" />
                  <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41" />
                </svg>
              ) : (
                <svg className="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
                </svg>
              )}
            </button>
          </div>
        </div>
      </header>

      <section className="bg-grid-pattern border-b border-slate-200 bg-slate-50/40 px-4 py-6 sm:px-6 sm:py-10 dark:border-[#122030] dark:bg-[#071019]">
        <div className="mx-auto max-w-4xl">
          <div className="mb-7 text-center">
            <div className="mx-auto mb-4 flex h-16 w-16 items-center justify-center text-amber-700 dark:text-[#c98a4b]">
              <svg className="h-14 w-14" viewBox="0 0 48 48" fill="currentColor" aria-hidden="true">
                <path d="M8 13a4 4 0 0 1 4-4h18a4 4 0 0 1 4 4v5.2l7.2-3.6A2 2 0 0 1 44 16.4v15.2a2 2 0 0 1-2.8 1.8L34 29.8V35a4 4 0 0 1-4 4H12a4 4 0 0 1-4-4V13Z" />
                <path d="M17 19.5v9l8-4.5-8-4.5Z" className="text-white dark:text-[#071019]" fill="currentColor" />
              </svg>
            </div>
            <h1 className="font-serif text-2xl font-normal tracking-tight text-amber-700 sm:text-4xl dark:text-[#e9ab4f]">
              Doc2Video Walkthrough Agent
            </h1>
            <p className="mt-2 font-serif text-sm text-slate-600 dark:text-slate-300">
              Convert PDF, DOCX, Markdown or text guides into synced, zero-model 1080p walkthrough videos.
            </p>
          </div>

          <div className="mx-auto mb-6 flex max-w-2xl flex-col justify-between gap-3 border border-rose-300/80 bg-white/90 px-4 py-3.5 sm:flex-row sm:flex-wrap sm:items-center sm:gap-4 sm:px-5 dark:border-rose-500/35 dark:bg-[#060d15]">
            <div className="space-y-1">
              <p className="font-serif text-xs font-semibold text-slate-800 dark:text-slate-200">
                <span className="text-rose-600 dark:text-[#ff6b6b]">Deterministic Mode:</span>{" "}
                Secrets stay masked in memory during exploration and replay.
              </p>
              <p className="font-mono text-xs text-slate-500 dark:text-slate-400">
                Status:{" "}
                <span className="text-slate-900 dark:text-slate-100">
                  {activeRun ? `${activeRun.id} (${activeRun.status})` : "Ready"}
                </span>{" "}
                &middot; Audio:{" "}
                <span className="text-slate-900 dark:text-slate-100">
                  {activeRun?.options.narrate ? "Gemini 3.8 TTS" : "Manual Opt-In"}
                </span>
              </p>
            </div>
            {activeRun?.status === "completed" ? (
              <button
                type="button"
                onClick={() => setTab("result")}
                className="shrink-0 bg-rose-500 px-4 py-2 font-mono text-[11px] font-bold uppercase tracking-wider text-white transition hover:bg-rose-600 dark:bg-[#ff6b6b] dark:text-[#071019] dark:hover:bg-[#ff8080]"
              >
                VIEW OUTPUT
              </button>
            ) : activeRun ? (
              <button
                type="button"
                onClick={() => setTab("live")}
                className="shrink-0 bg-rose-500 px-4 py-2 font-mono text-[11px] font-bold uppercase tracking-wider text-white transition hover:bg-rose-600 dark:bg-[#ff6b6b] dark:text-[#071019] dark:hover:bg-[#ff8080]"
              >
                INSPECT RUN
              </button>
            ) : (
              <span className="shrink-0 border border-rose-300 px-3.5 py-1.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-rose-700 dark:border-rose-500/40 dark:text-[#ff7b7b]">
                VAULT ACTIVE
              </span>
            )}
          </div>

          <main className="min-w-0">
            {tab === "new" && <NewRunForm onCreated={handleCreated} />}
            {tab === "edit" && <EditVideoView />}
            {tab === "audio" && <CreateAudioView />}
            {tab === "plan" && activeRun?.plan && (
              <PlanEditor
                runId={activeRun.id}
                plan={activeRun.plan}
                options={activeRun.options}
                focusStepId={focusPlanStepId}
                onFocusHandled={() => setFocusPlanStepId(null)}
                onPlanSaved={handlePlanSaved}
                onStarted={handleStarted}
              />
            )}
            {tab === "live" && activeRun && (
              <LiveRunView
                run={activeRun}
                onRefresh={() => void activeRunQuery.refetch()}
                onViewResults={() => setTab("result")}
                onGoToPlanStep={(stepId) => {
                  setFocusPlanStepId(stepId);
                  setTab("plan");
                }}
              />
            )}
            {tab === "result" && activeRun && <ResultView run={activeRun} />}
          </main>
        </div>
      </section>

      <section className="mx-auto max-w-5xl px-4 py-8 sm:px-6 sm:py-10">
        <div className="mb-4 flex flex-wrap items-baseline justify-between gap-3 border-b border-slate-200 pb-3 dark:border-[#122030]">
          <div>
            <h2 className="font-serif text-xl font-normal text-slate-900 dark:text-slate-100">
              Recent Run Status
            </h2>
            <p className="mt-1 font-serif text-xs text-slate-500 dark:text-slate-400">
              Every doc-to-video run recorded on this instance is listed below: click any run to inspect its plan, timeline, or output.
            </p>
          </div>
          <span className="font-mono text-xs text-slate-500 dark:text-slate-400">
            {(runsQuery.data ?? []).length} total
          </span>
        </div>

        {retryError && (
          <div
            role="alert"
            className="mb-4 border border-rose-300 bg-rose-50 px-4 py-2.5 font-mono text-xs text-rose-700 dark:border-rose-500/40 dark:bg-rose-950/50 dark:text-rose-200"
          >
            {retryError}
          </div>
        )}

        {inspectedRun && (
          <div
            role="region"
            aria-label="Run model details"
            className="mb-4 space-y-3 border border-amber-300/80 bg-amber-50/40 p-4 dark:border-[#9e7738]/60 dark:bg-[#060d15]"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-amber-200/70 pb-2 dark:border-[#122030]">
              <h3 className="font-serif text-sm font-normal text-slate-900 dark:text-[#eab354]">
                Model Configuration &mdash; <span className="font-mono text-xs">{inspectedRun.id}</span>
              </h3>
              <button
                type="button"
                onClick={() => setInspectedModelRunId(null)}
                className="border border-slate-300 px-2.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-slate-700 hover:border-amber-600 dark:border-[#1b2f44] dark:text-slate-300 dark:hover:border-[#eab354]"
              >
                Close
              </button>
            </div>
            <div className="grid grid-cols-1 gap-2.5 text-xs sm:grid-cols-2 lg:grid-cols-3">
              <div className="border border-slate-200 bg-white px-3 py-2 dark:border-[#122030] dark:bg-[#050b12]">
                <span className="block font-mono text-[10px] uppercase text-slate-500 dark:text-slate-400">
                  Planner Model
                </span>
                <span className="font-mono font-medium text-slate-900 dark:text-slate-100">
                  {inspectedRun.model_info?.planner_model ?? inspectedRun.plan?.model_used ?? "N/A"}
                </span>
              </div>
              <div className="border border-slate-200 bg-white px-3 py-2 dark:border-[#122030] dark:bg-[#050b12]">
                <span className="block font-mono text-[10px] uppercase text-slate-500 dark:text-slate-400">
                  Decision Engine
                </span>
                <span className="font-mono font-medium text-slate-900 dark:text-slate-100">
                  {inspectedRun.model_info
                    ? `${inspectedRun.model_info.decision_provider} (${inspectedRun.model_info.decision_model})`
                    : inspectedRun.options.decision_provider ?? "jev"}
                </span>
              </div>
              <div className="border border-slate-200 bg-white px-3 py-2 dark:border-[#122030] dark:bg-[#050b12]">
                <span className="block font-mono text-[10px] uppercase text-slate-500 dark:text-slate-400">
                  Complex / Re-plan Model
                </span>
                <span className="font-mono font-medium text-slate-900 dark:text-slate-100">
                  {inspectedRun.model_info?.complex_planner_model ?? "N/A"}
                </span>
              </div>
              <div className="border border-slate-200 bg-white px-3 py-2 dark:border-[#122030] dark:bg-[#050b12]">
                <span className="block font-mono text-[10px] uppercase text-slate-500 dark:text-slate-400">
                  Vision Fallback Model
                </span>
                <span className="font-mono font-medium text-slate-900 dark:text-slate-100">
                  {inspectedRun.model_info?.fallback_model ?? "N/A"}
                </span>
              </div>
              <div className="border border-slate-200 bg-white px-3 py-2 dark:border-[#122030] dark:bg-[#050b12]">
                <span className="block font-mono text-[10px] uppercase text-slate-500 dark:text-slate-400">
                  Audio TTS Model
                </span>
                <span className="font-mono font-medium text-slate-900 dark:text-slate-100">
                  {inspectedRun.model_info?.tts_model
                    ? `${inspectedRun.model_info.tts_model} (${inspectedRun.model_info.tts_voice ?? "default"})`
                    : inspectedRun.options.narrate
                    ? inspectedRun.options.tts_model ?? "gemini-3.8-flash-tts"
                    : "Disabled"}
                </span>
              </div>
              <div className="border border-slate-200 bg-white px-3 py-2 dark:border-[#122030] dark:bg-[#050b12]">
                <span className="block font-mono text-[10px] uppercase text-slate-500 dark:text-slate-400">
                  Workflow Scope
                </span>
                <span className="font-mono font-medium text-slate-900 dark:text-slate-100">
                  {inspectedRun.plan?.workflow_scope ??
                    (inspectedRun.options.record_whole_app ? "whole_app" : "single_flow")}
                </span>
              </div>
            </div>
          </div>
        )}

        {(runsQuery.data ?? []).length === 0 ? (
          <div className="border border-dashed border-slate-300 bg-slate-50/50 px-5 py-8 text-center font-mono text-xs text-slate-500 dark:border-[#162738] dark:bg-[#060d15] dark:text-slate-400">
            No runs executed yet. Enter a target URL above to begin.
          </div>
        ) : (
          <div className="overflow-x-auto border border-slate-200 bg-white dark:border-[#122030] dark:bg-[#060d15]">
            <table className="w-full min-w-[640px] text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 font-mono text-[11px] uppercase tracking-wider text-slate-500 dark:border-[#122030] dark:bg-[#08121d] dark:text-slate-400">
                <tr>
                  <th className="px-3 py-2.5 font-medium sm:px-4">Run ID</th>
                  <th className="px-3 py-2.5 font-medium sm:px-4">Document</th>
                  <th className="px-3 py-2.5 font-medium sm:px-4">Target</th>
                  <th className="px-3 py-2.5 font-medium sm:px-4">Status</th>
                  <th className="px-3 py-2.5 text-right font-medium sm:px-4">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-[#122030]">
                {(runsQuery.data ?? []).map((r) => {
                  const canRetry = r.status === "failed" || r.status === "cancelled";
                  const isRetrying = retryingRunId === r.id;
                  const isInspecting = inspectedModelRunId === r.id;
                  return (
                    <tr
                      key={r.id}
                      className={`transition hover:bg-slate-50 dark:hover:bg-[#091522] ${
                        selectedRunId === r.id ? "bg-amber-50/50 dark:bg-[#0b1826]" : ""
                      }`}
                    >
                      <td className="px-3 py-3 font-mono font-medium text-slate-900 sm:px-4 dark:text-[#eab354]">
                        {r.id}
                      </td>
                      <td className="max-w-[140px] truncate px-3 py-3 text-slate-700 sm:max-w-[180px] sm:px-4 dark:text-slate-300">
                        {r.doc_filename}
                      </td>
                      <td className="max-w-[160px] truncate px-3 py-3 font-mono text-slate-500 sm:max-w-xs sm:px-4 dark:text-slate-400">
                        {r.target_url}
                      </td>
                      <td className="px-3 py-3 font-mono text-slate-800 sm:px-4 dark:text-slate-200">
                        {r.status}
                      </td>
                      <td className="px-3 py-3 text-right sm:px-4">
                        <div className="flex flex-wrap items-center justify-end gap-1.5">
                          <button
                            type="button"
                            onClick={() =>
                              setInspectedModelRunId((prev) => (prev === r.id ? null : r.id))
                            }
                            aria-expanded={isInspecting}
                            className="border border-slate-300 px-2.5 py-1 font-mono text-[11px] font-medium uppercase tracking-wider text-slate-700 transition hover:border-amber-600 hover:text-amber-700 dark:border-[#1b2f44] dark:text-slate-300 dark:hover:border-[#eab354] dark:hover:text-[#eab354]"
                          >
                            {isInspecting ? "Hide Model" : "View Model"}
                          </button>
                          {canRetry && (
                            <button
                              type="button"
                              onClick={() => void handleRetry(r)}
                              disabled={retryingRunId !== null}
                              className="border border-rose-300 bg-rose-50 px-2.5 py-1 font-mono text-[11px] font-bold uppercase tracking-wider text-rose-700 transition hover:bg-rose-100 disabled:opacity-60 dark:border-rose-500/40 dark:bg-rose-950/40 dark:text-rose-200 dark:hover:bg-rose-900/50"
                            >
                              {isRetrying ? "Retrying..." : "Retry"}
                            </button>
                          )}
                          <button
                            type="button"
                            onClick={() => {
                              setSelectedRunId(r.id);
                              if (r.status === "completed") setTab("result");
                              else if (r.status === "planned") setTab("plan");
                              else setTab("live");
                            }}
                            className="border border-slate-300 px-2.5 py-1 font-mono text-[11px] font-medium uppercase tracking-wider text-slate-800 transition hover:border-amber-600 hover:text-amber-700 dark:border-[#1b2f44] dark:text-slate-200 dark:hover:border-[#eab354] dark:hover:text-[#eab354]"
                          >
                            Open
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}

export default App;
