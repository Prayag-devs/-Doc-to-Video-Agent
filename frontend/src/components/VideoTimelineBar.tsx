import type { AudioTimelineIssue, TranscriptSegment } from "../types";

interface VideoTimelineBarProps {
  durationMs: number;
  currentTimeMs: number;
  segments: TranscriptSegment[];
  issues: AudioTimelineIssue[];
  selectedIssueId: string | null;
  onSeekMs: (ms: number) => void;
  onSelectIssue: (issue: AudioTimelineIssue) => void;
  onSuggestNarration: (issue: AudioTimelineIssue) => void;
}

function formatSec(ms: number): string {
  const secs = Math.floor(ms / 1000);
  const mins = Math.floor(secs / 60);
  const rem = secs % 60;
  return `${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}.${Math.floor((ms % 1000) / 100)}`;
}

const ISSUE_KIND_LABEL: Record<AudioTimelineIssue["kind"], string> = {
  speech_without_transcript: "Audio Without Transcript",
  transcript_without_audio: "Transcript Without Audio",
  silent_section: "Silent Section",
  long_pause: "Long Pause",
  large_gap: "Large Sentence Gap",
};

export function VideoTimelineBar({
  durationMs,
  currentTimeMs,
  segments,
  issues,
  selectedIssueId,
  onSeekMs,
  onSelectIssue,
  onSuggestNarration,
}: VideoTimelineBarProps) {
  const safeTotal = Math.max(durationMs, ...segments.map((s) => s.end_ms), ...issues.map((i) => i.end_ms), 1);
  const playheadPct = Math.min(100, Math.max(0, (currentTimeMs / safeTotal) * 100));

  return (
    <div className="space-y-3 border border-slate-200 bg-white p-3 dark:border-[#122030] dark:bg-[#060d15]">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-3 font-mono text-[11px]">
          <span className="font-semibold uppercase tracking-wider text-slate-700 dark:text-slate-200">
            Timeline Sync &amp; Gap Highlighter
          </span>
          <span className="text-slate-500 dark:text-slate-400">
            Playhead: {formatSec(currentTimeMs)} / {formatSec(safeTotal)}
          </span>
        </div>
        <div className="flex items-center gap-3 font-mono text-[10px] text-slate-500 dark:text-slate-400">
          <span className="inline-flex items-center gap-1">
            <span className="inline-block h-2.5 w-2.5 bg-amber-500/80" /> Transcript
          </span>
          <span className="inline-flex items-center gap-1 text-rose-600 dark:text-rose-400">
            <span className="inline-block h-2.5 w-2.5 bg-rose-600" /> Detected Issue / Silence ({issues.length})
          </span>
        </div>
      </div>

      {/* Interactive Timeline Scrubber */}
      <div
        role="slider"
        aria-label="Synchronized video timeline"
        aria-valuemin={0}
        aria-valuemax={safeTotal}
        aria-valuenow={Math.round(currentTimeMs)}
        tabIndex={0}
        onClick={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          if (rect.width <= 0) return;
          const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
          onSeekMs(Math.round(ratio * safeTotal));
        }}
        className="relative h-9 w-full cursor-pointer overflow-hidden border border-slate-300 bg-slate-100 dark:border-[#18293b] dark:bg-[#04080e]"
      >
        {/* Transcript Segment Blocks */}
        {segments.map((seg) => {
          const left = (seg.start_ms / safeTotal) * 100;
          const width = Math.max(1.2, ((seg.end_ms - seg.start_ms) / safeTotal) * 100);
          const isAi = Boolean(seg.is_ai_generated);
          return (
            <div
              key={seg.id}
              title={`Segment ${seg.index} (${formatSec(seg.start_ms)} - ${formatSec(seg.end_ms)})`}
              style={{ left: `${left}%`, width: `${width}%` }}
              onClick={(e) => {
                e.stopPropagation();
                onSeekMs(seg.start_ms);
              }}
              className={`absolute top-1.5 h-3 border ${
                isAi
                  ? "border-emerald-500 bg-emerald-500/70"
                  : "border-amber-600/80 bg-amber-400/75 dark:bg-[#eab354]/75"
              }`}
            />
          );
        })}

        {/* Red Highlighted Timeline Issue Markers */}
        {issues.map((iss) => {
          const left = (iss.start_ms / safeTotal) * 100;
          const width = Math.max(1.5, ((iss.end_ms - iss.start_ms) / safeTotal) * 100);
          const isSel = selectedIssueId === iss.id;
          return (
            <button
              key={iss.id}
              type="button"
              aria-label={`Jump to ${ISSUE_KIND_LABEL[iss.kind]} at ${formatSec(iss.start_ms)}`}
              title={`${ISSUE_KIND_LABEL[iss.kind]} (${(iss.duration_ms / 1000).toFixed(1)}s): ${iss.description}`}
              style={{ left: `${left}%`, width: `${width}%` }}
              onClick={(e) => {
                e.stopPropagation();
                onSelectIssue(iss);
                onSeekMs(iss.start_ms);
              }}
              className={`absolute bottom-1 h-3.5 bg-rose-600 transition hover:bg-rose-500 ${
                isSel ? "ring-2 ring-white" : ""
              }`}
            />
          );
        })}

        {/* Current Playhead */}
        <div
          style={{ left: `${playheadPct}%` }}
          className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-slate-900 dark:bg-white"
        />
      </div>

      {/* Detected Issues Breakdown */}
      {issues.length > 0 && (
        <div className="space-y-2 pt-1">
          <p className="font-mono text-[11px] font-semibold uppercase tracking-wider text-rose-700 dark:text-rose-400">
            Detected Audio, Silence &amp; Sync Issues ({issues.length})
          </p>
          <div className="grid gap-2 md:grid-cols-2">
            {issues.map((iss) => {
              const isSelected = selectedIssueId === iss.id;
              return (
                <div
                  key={iss.id}
                  className={`flex flex-col justify-between gap-2 border p-2.5 font-mono text-[11px] ${
                    isSelected
                      ? "border-rose-500 bg-rose-50/70 dark:border-rose-400 dark:bg-rose-950/30"
                      : "border-rose-200 bg-rose-50/30 dark:border-rose-900/50 dark:bg-[#090d14]"
                  }`}
                >
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-bold text-rose-700 dark:text-rose-300">
                        {ISSUE_KIND_LABEL[iss.kind]}
                      </span>
                      <span className="border border-rose-300 bg-rose-100 px-1.5 py-0.5 text-[10px] font-semibold text-rose-800 dark:border-rose-700 dark:bg-rose-950 dark:text-rose-200">
                        {formatSec(iss.start_ms)} &ndash; {formatSec(iss.end_ms)} ({(iss.duration_ms / 1000).toFixed(1)}s)
                      </span>
                    </div>
                    <p className="mt-1 text-slate-700 dark:text-slate-300">{iss.description}</p>
                    {iss.suggested_action && (
                      <p className="mt-0.5 text-[10px] text-slate-500 dark:text-slate-400">
                        Note: {iss.suggested_action}
                      </p>
                    )}
                  </div>
                  <div className="flex flex-wrap items-center gap-2 pt-1">
                    <button
                      type="button"
                      onClick={() => {
                        onSelectIssue(iss);
                        onSeekMs(iss.start_ms);
                      }}
                      className="border border-slate-300 bg-white px-2 py-1 text-[10px] font-semibold uppercase text-slate-800 hover:border-rose-500 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-200"
                    >
                      Jump to Timestamp
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        onSelectIssue(iss);
                        onSuggestNarration(iss);
                      }}
                      className="border border-amber-500 bg-amber-50 px-2 py-1 text-[10px] font-semibold uppercase text-amber-900 hover:bg-amber-100 dark:border-[#9e7738] dark:bg-[#14202e] dark:text-[#eab354]"
                    >
                      Suggest AI Narration
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
