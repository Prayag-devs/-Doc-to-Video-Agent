import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { getRun, listRuns } from "./api/client";
import { LiveRunView } from "./components/LiveRunView";
import { NewRunForm } from "./components/NewRunForm";
import { PlanEditor } from "./components/PlanEditor";
import { ResultView } from "./components/ResultView";
import type { Plan, RunDetail, RunOptions } from "./types";

type TabMode = "new" | "plan" | "live" | "result";

export function App() {
  const queryClient = useQueryClient();
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [tab, setTab] = useState<TabMode>("new");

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
      return status === "completed" || status === "failed" || status === "cancelled" ? false : 1500;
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

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-blue-600 font-bold text-white">
              D2V
            </div>
            <div>
              <h1 className="text-base font-bold text-white">Doc2Video Agent</h1>
              <p className="text-xs text-slate-400">Explore • Compile • Replay (Zero-Model Recording)</p>
            </div>
          </div>

          <nav className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setTab("new")}
              className={`rounded-lg px-3 py-1.5 text-sm font-medium ${
                tab === "new" ? "bg-blue-600 text-white" : "text-slate-300 hover:bg-slate-800"
              }`}
            >
              New Run
            </button>
            {activeRun?.plan && (
              <button
                type="button"
                onClick={() => setTab("plan")}
                className={`rounded-lg px-3 py-1.5 text-sm font-medium ${
                  tab === "plan" ? "bg-blue-600 text-white" : "text-slate-300 hover:bg-slate-800"
                }`}
              >
                Plan Review
              </button>
            )}
            {activeRun && (
              <button
                type="button"
                onClick={() => setTab("live")}
                className={`rounded-lg px-3 py-1.5 text-sm font-medium ${
                  tab === "live" ? "bg-blue-600 text-white" : "text-slate-300 hover:bg-slate-800"
                }`}
              >
                Live Run
              </button>
            )}
            {activeRun?.status === "completed" && (
              <button
                type="button"
                onClick={() => setTab("result")}
                className={`rounded-lg px-3 py-1.5 text-sm font-medium ${
                  tab === "result" ? "bg-blue-600 text-white" : "text-slate-300 hover:bg-slate-800"
                }`}
              >
                Result
              </button>
            )}
          </nav>
        </div>
      </header>

      <div className="mx-auto grid max-w-7xl gap-6 px-6 py-6 lg:grid-cols-[260px_1fr]">
        <aside className="rounded-2xl border border-slate-800 bg-slate-900/50 p-4 h-fit">
          <h2 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
            Recent Runs
          </h2>
          <div className="space-y-2">
            {(runsQuery.data ?? []).map((r) => (
              <button
                key={r.id}
                type="button"
                onClick={() => {
                  setSelectedRunId(r.id);
                  if (r.status === "completed") setTab("result");
                  else if (r.status === "planned") setTab("plan");
                  else setTab("live");
                }}
                className={`w-full rounded-xl border px-3 py-2 text-left transition ${
                  selectedRunId === r.id
                    ? "border-blue-500/60 bg-blue-950/40"
                    : "border-slate-800 bg-slate-950/60 hover:border-slate-700"
                }`}
              >
                <div className="flex items-center justify-between text-xs">
                  <span className="font-mono text-slate-300 truncate">{r.id}</span>
                  <span className="text-blue-400">{r.status}</span>
                </div>
                <p className="mt-1 truncate text-xs text-slate-400">{r.doc_filename}</p>
              </button>
            ))}
            {(runsQuery.data ?? []).length === 0 && (
              <p className="text-xs text-slate-500">No runs yet.</p>
            )}
          </div>
        </aside>

        <main className="min-w-0">
          {tab === "new" && <NewRunForm onCreated={handleCreated} />}
          {tab === "plan" && activeRun?.plan && (
            <PlanEditor
              runId={activeRun.id}
              plan={activeRun.plan}
              options={activeRun.options}
              onPlanSaved={handlePlanSaved}
              onStarted={handleStarted}
            />
          )}
          {tab === "live" && activeRun && (
            <LiveRunView
              run={activeRun}
              onRefresh={() => void activeRunQuery.refetch()}
              onViewResults={() => setTab("result")}
            />
          )}
          {tab === "result" && activeRun && <ResultView run={activeRun} />}
        </main>
      </div>
    </div>
  );
}

export default App;
