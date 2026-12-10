import type { ComparisonAnomaly, VideoEditComparisonReport } from "../types";

interface ComparisonAnomalyPanelProps {
  comparison: VideoEditComparisonReport | null;
  busyAction: string | null;
  onJumpMs: (ms: number) => void;
  onResolveAnomaly: (anomalyId: string, decision: "approve" | "dismiss") => void;
  onRerunValidation: () => void;
}

function formatMs(ms: number): string {
  const secs = Math.floor(ms / 1000);
  const mins = Math.floor(secs / 60);
  const rem = secs % 60;
  return `${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}.${Math.floor((ms % 1000) / 100)}`;
}

function badgeClass(severity: ComparisonAnomaly["severity"]): string {
  if (severity === "critical") {
    return "border-rose-500 bg-rose-100 text-rose-800 dark:border-rose-500 dark:bg-rose-950/70 dark:text-rose-200";
  }
  if (severity === "warning") {
    return "border-amber-500 bg-amber-100 text-amber-900 dark:border-amber-500 dark:bg-amber-950/60 dark:text-amber-200";
  }
  return "border-emerald-500 bg-emerald-100 text-emerald-800 dark:border-emerald-600 dark:bg-emerald-950/60 dark:text-emerald-200";
}

function cardClass(severity: ComparisonAnomaly["severity"]): string {
  if (severity === "critical") {
    return "border-rose-400 bg-rose-50/60 dark:border-rose-600/80 dark:bg-rose-950/25";
  }
  if (severity === "warning") {
    return "border-amber-400 bg-amber-50/50 dark:border-amber-600/70 dark:bg-amber-950/20";
  }
  return "border-emerald-300 bg-emerald-50/40 dark:border-emerald-700/70 dark:bg-emerald-950/20";
}

export function ComparisonAnomalyPanel({
  comparison,
  busyAction,
  onJumpMs,
  onResolveAnomaly,
  onRerunValidation,
}: ComparisonAnomalyPanelProps) {
  if (!comparison) return null;

  return (
    <div className="space-y-4 border border-slate-200 bg-slate-50/40 p-4 dark:border-[#122030] dark:bg-[#050b12]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-2 dark:border-[#122030]">
        <div>
          <span className="font-mono text-[10px] uppercase tracking-wider text-amber-700 dark:text-[#eab354]">
            Original vs Edited Comparison &amp; Anomaly Detection Results
          </span>
          <p className="font-mono text-xs text-slate-700 dark:text-slate-200">{comparison.summary}</p>
        </div>

        <div className="flex flex-wrap items-center gap-2 font-mono text-[10px]">
          <span className="border border-rose-500 bg-rose-50 px-2 py-0.5 font-bold uppercase text-rose-700 dark:bg-rose-950/50 dark:text-rose-300">
            Red Critical: {comparison.critical_count}
          </span>
          <span className="border border-amber-500 bg-amber-50 px-2 py-0.5 font-bold uppercase text-amber-800 dark:bg-amber-950/50 dark:text-amber-300">
            Orange Review: {comparison.warning_count}
          </span>
          <span className="border border-emerald-500 bg-emerald-50 px-2 py-0.5 font-bold uppercase text-emerald-700 dark:bg-emerald-950/50 dark:text-emerald-300">
            Green Validated: {comparison.validated_count}
          </span>
          <button
            type="button"
            disabled={busyAction !== null}
            onClick={onRerunValidation}
            className="border border-slate-300 bg-white px-2.5 py-1 text-[10px] font-semibold uppercase text-slate-800 hover:border-amber-600 disabled:opacity-50 dark:border-[#18293b] dark:bg-[#060d15] dark:text-slate-200"
          >
            {busyAction === "validate" ? "Validating..." : "Re-run Validation"}
          </button>
        </div>
      </div>

      {/* Original vs Edited Comparison Metrics */}
      <div className="grid gap-3 md:grid-cols-2">
        <div className="border border-slate-200 bg-white p-3 font-mono text-[11px] dark:border-[#122030] dark:bg-[#060d15]">
          <span className="block text-[10px] font-bold uppercase text-slate-400">Original Baseline</span>
          <p className="mt-1 text-slate-800 dark:text-slate-200">
            Duration: {(comparison.original_duration_ms / 1000).toFixed(1)}s &middot; Segments:{" "}
            {comparison.original_segment_count} &middot; Words: {comparison.original_word_count}
          </p>
        </div>
        <div className="border border-amber-300 bg-white p-3 font-mono text-[11px] dark:border-[#9e7738] dark:bg-[#060d15]">
          <span className="block text-[10px] font-bold uppercase text-amber-700 dark:text-[#eab354]">
            AI-Edited Version
          </span>
          <p className="mt-1 text-slate-800 dark:text-slate-200">
            Duration: {(comparison.edited_duration_ms / 1000).toFixed(1)}s &middot; Segments:{" "}
            {comparison.edited_segment_count} ({comparison.ai_added_segments} AI added) &middot; Words:{" "}
            {comparison.edited_word_count}
            {comparison.audio_track_name ? ` · Music: ${comparison.audio_track_name}` : ""}
          </p>
        </div>
      </div>

      {/* Color-Coded Anomaly Detection Results */}
      <div className="space-y-2">
        {comparison.anomalies.map((anom) => (
          <div key={anom.id} className={`space-y-2 border p-3 font-mono text-[11px] ${cardClass(anom.severity)}`}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className={`border px-1.5 py-0.5 text-[9px] font-bold uppercase ${badgeClass(anom.severity)}`}>
                  {anom.severity === "critical"
                    ? "RED CRITICAL"
                    : anom.severity === "warning"
                    ? "ORANGE REVIEW"
                    : "GREEN VALIDATED"}
                </span>
                <span className="font-bold text-slate-900 dark:text-slate-100">{anom.title}</span>
              </div>
              <button
                type="button"
                onClick={() => onJumpMs(anom.timestamp_ms)}
                className="border border-slate-300 bg-white px-2 py-0.5 text-[10px] font-semibold uppercase text-slate-800 hover:border-amber-600 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-200"
              >
                Jump @ {formatMs(anom.timestamp_ms)}
              </button>
            </div>

            <p className="text-slate-700 dark:text-slate-300">{anom.description}</p>

            {(anom.original_content || anom.edited_content) && (
              <div className="grid gap-2 border-t border-slate-200/70 pt-1.5 md:grid-cols-2 dark:border-[#18293b]">
                {anom.original_content && (
                  <div>
                    <span className="block text-[9px] uppercase text-slate-400">Original Content</span>
                    <span className="text-slate-700 dark:text-slate-300">{anom.original_content}</span>
                  </div>
                )}
                {anom.edited_content && (
                  <div>
                    <span className="block text-[9px] uppercase text-amber-700 dark:text-[#eab354]">Edited Content</span>
                    <span className="text-slate-800 dark:text-slate-200">{anom.edited_content}</span>
                  </div>
                )}
              </div>
            )}

            {anom.suggested_correction && (
              <p className="text-[10px] text-slate-600 dark:text-slate-300">
                Suggested Correction: {anom.suggested_correction}
              </p>
            )}

            {anom.severity !== "validated" && anom.status === "open" && (
              <div className="flex flex-wrap items-center gap-2 pt-1">
                {anom.auto_fixable && (
                  <button
                    type="button"
                    disabled={busyAction !== null}
                    onClick={() => onResolveAnomaly(anom.id, "approve")}
                    className="bg-emerald-600 px-2.5 py-1 text-[10px] font-bold uppercase text-white hover:bg-emerald-700 disabled:opacity-50"
                  >
                    Approve Suggested Fix
                  </button>
                )}
                {anom.severity !== "critical" && (
                  <button
                    type="button"
                    disabled={busyAction !== null}
                    onClick={() => onResolveAnomaly(anom.id, "dismiss")}
                    className="border border-slate-300 bg-white px-2.5 py-1 text-[10px] uppercase text-slate-700 hover:border-amber-600 disabled:opacity-50 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-300"
                  >
                    Dismiss Warning
                  </button>
                )}
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}
