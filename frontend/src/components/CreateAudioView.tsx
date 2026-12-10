import { FormEvent, useEffect, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  artifactUrl,
  createAudioFromTimestamps,
  getVideoEdit,
  listVideoEdits,
  retryVideoEdit,
  subscribeVideoEditEvents,
  type TimestampedAudioSegmentInput,
} from "../api/client";
import { useTtsVoiceDefaults } from "../hooks/useTtsVoiceDefaults";
import type { VideoEditActivityEntry, VideoEditDetail } from "../types";
import {
  formatTimecode,
  parseTimecodeToMs,
  parseTimestampedLines,
  type EditableTimestampRow,
} from "../utils/timestamps";
import { AudioVoiceControls } from "./AudioVoiceControls";
import { BackgroundMusicSection } from "./BackgroundMusicSection";

const INPUT_CLASS =
  "w-full border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-900 focus:border-amber-600 focus:outline-none dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-100 dark:focus:border-[#eab354]";

export function CreateAudioView() {
  const queryClient = useQueryClient();
  const [title, setTitle] = useState("timestamped_audio");
  const [scriptText, setScriptText] = useState("");
  const [rows, setRows] = useState<EditableTimestampRow[]>([
    { id: "row-1", startText: "00:00", endText: "00:05", text: "" },
  ]);
  const [preserveTiming, setPreserveTiming] = useState(true);
  const [useStub, setUseStub] = useState(false);
  const [backgroundMusicId, setBackgroundMusicId] = useState<string | null>(null);
  const [backgroundMusicVolume, setBackgroundMusicVolume] = useState<number>(0.14);
  const [commercialUse, setCommercialUse] = useState<boolean>(false);

  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [liveActivity, setLiveActivity] = useState<VideoEditActivityEntry[]>([]);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [statusNote, setStatusNote] = useState<string | null>(null);

  const {
    ttsModel,
    ttsVoice,
    ttsStyle,
    voices,
    previewError,
    setTtsModel,
    setTtsVoice,
    setTtsStyle,
    setPreviewError,
  } = useTtsVoiceDefaults();

  const listQuery = useQuery({
    queryKey: ["video-edits"],
    queryFn: listVideoEdits,
    refetchInterval: (q) => {
      const items = (q.state.data ?? []).filter((it) => it.media?.vcodec === "audio_only");
      return items.some((it) => it.status === "rendering") ? 1200 : false;
    },
  });

  const activeJobQuery = useQuery({
    queryKey: ["video-edit", selectedJobId],
    queryFn: () => getVideoEdit(selectedJobId!),
    enabled: Boolean(selectedJobId),
    refetchInterval: (q) => (q.state.data?.status === "rendering" ? 900 : false),
  });

  const activeJob: VideoEditDetail | null = activeJobQuery.data ?? null;
  const isProcessing = activeJob?.status === "rendering";

  useEffect(() => {
    if (!activeJob) return;
    setLiveActivity(activeJob.activity_log ?? []);
  }, [activeJob?.id, activeJob?.updated_at]);

  useEffect(() => {
    if (!activeJob || !isProcessing) return;
    return subscribeVideoEditEvents(
      activeJob.id,
      (entry) => {
        setLiveActivity((prev) => (prev.some((p) => p.id === entry.id) ? prev : [...prev, entry]));
      },
      () => {
        void queryClient.invalidateQueries({ queryKey: ["video-edit", activeJob.id] });
        void queryClient.invalidateQueries({ queryKey: ["video-edits"] });
      }
    );
  }, [activeJob?.id, isProcessing, queryClient]);

  const handleParseScript = () => {
    setError(null);
    setStatusNote(null);
    const { rows: parsed, error: parseErr } = parseTimestampedLines(scriptText);
    if (parseErr) {
      setError(parseErr);
      return;
    }
    setRows(parsed);
    setStatusNote(`Parsed ${parsed.length} timestamped segment(s) into the timeline table below.`);
  };

  const handleCreateAudio = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setStatusNote(null);

    const hasRowText = rows.some((r) => r.text.trim().length > 0);
    let segmentsPayload: TimestampedAudioSegmentInput[] | undefined;
    let rawScriptPayload: string | undefined;

    if (hasRowText) {
      const built: TimestampedAudioSegmentInput[] = [];
      for (let i = 0; i < rows.length; i += 1) {
        const r = rows[i];
        if (!r || !r.text.trim()) continue;
        const startMs = parseTimecodeToMs(r.startText);
        const endMs = parseTimecodeToMs(r.endText);
        if (startMs === null || endMs === null) {
          setError(`Row ${i + 1}: enter valid start/end timestamps (e.g. 00:05 or 5.5s).`);
          return;
        }
        if (endMs <= startMs) {
          setError(`Row ${i + 1}: end timestamp (${r.endText}) must be after start (${r.startText}).`);
          return;
        }
        built.push({ start_ms: startMs, end_ms: endMs, text: r.text.trim() });
      }
      if (built.length === 0) {
        setError("Enter narration text for at least one timestamped segment.");
        return;
      }
      segmentsPayload = built;
    } else if (scriptText.trim()) {
      const { rows: parsed, error: parseErr } = parseTimestampedLines(scriptText);
      if (parseErr) {
        setError(parseErr);
        return;
      }
      setRows(parsed);
      rawScriptPayload = scriptText;
    } else {
      setError("Paste a timestamped script or enter text in the segment rows.");
      return;
    }

    setBusyAction("create");
    try {
      const created = await createAudioFromTimestamps({
        title,
        segments: segmentsPayload,
        script_text: rawScriptPayload ?? null,
        options: {
          target_language: "en",
          tts_model: ttsModel,
          tts_voice: ttsVoice,
          tts_style: ttsStyle.trim() || null,
          preserve_timing: preserveTiming,
          tighten_pauses: false,
          audio_mode: "replace",
          use_stub: useStub,
          background_music_id: backgroundMusicId,
          background_music_volume: backgroundMusicVolume,
          commercial_use: commercialUse,
        },
      });
      setSelectedJobId(created.id);
      queryClient.setQueryData(["video-edit", created.id], created);
      setLiveActivity(created.activity_log ?? []);
      void queryClient.invalidateQueries({ queryKey: ["video-edits"] });
      setStatusNote("Synthesizing synchronized audio track at your exact timestamps...");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create audio from timestamps");
    } finally {
      setBusyAction(null);
    }
  };

  const handleRetryAudio = async (jobId: string) => {
    setSelectedJobId(jobId);
    setError(null);
    setStatusNote(null);
    setBusyAction(`retry-${jobId}`);
    try {
      const resumed = await retryVideoEdit(jobId);
      queryClient.setQueryData(["video-edit", resumed.id], resumed);
      setLiveActivity(resumed.activity_log ?? []);
      void queryClient.invalidateQueries({ queryKey: ["video-edits"] });
      setStatusNote("Resumed audio synthesis from cached clips.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to retry audio synthesis");
    } finally {
      setBusyAction(null);
    }
  };

  const audioHistory = (listQuery.data ?? []).filter((it) => it.media?.vcodec === "audio_only");
  const mp3Artifact = activeJob?.artifacts.find((a) => a.kind === "audio_mp3") ?? null;
  const wavArtifact = activeJob?.artifacts.find((a) => a.kind === "extracted_audio") ?? null;
  const srtArtifact = activeJob?.artifacts.find((a) => a.kind === "subtitles_srt") ?? null;
  const jsonArtifact = activeJob?.artifacts.find((a) => a.kind === "transcript_json") ?? null;
  const progressPct = activeJob?.progress_pct ?? (liveActivity.at(-1)?.progress_pct ?? 0);
  const currentOp = activeJob?.current_operation ?? liveActivity.at(-1)?.operation ?? null;

  return (
    <div className="space-y-6">
      {audioHistory.length > 0 && (
        <div className="border border-slate-200 bg-white dark:border-[#122030] dark:bg-[#060d15]">
          <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-5">
            <div className="min-w-0 flex-1">
              <span className="font-mono text-[10px] uppercase tracking-wider text-amber-700 dark:text-[#eab354]">
                Audio Creation History ({audioHistory.length})
              </span>
              <p className="mt-0.5 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                Reopen generated tracks or retry failed builds without re-spending cached TTS clips.
              </p>
            </div>
            <button
              type="button"
              aria-expanded={historyOpen}
              onClick={() => setHistoryOpen((prev) => !prev)}
              className="shrink-0 border border-slate-300 bg-white px-3 py-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-800 hover:border-amber-600 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-200"
            >
              {historyOpen ? "Hide History" : `Show History (${audioHistory.length})`}
            </button>
          </div>
          {historyOpen && (
            <div className="space-y-2 border-t border-slate-200 p-4 sm:px-5 dark:border-[#122030]">
              {audioHistory.map((item) => (
                <div
                  key={item.id}
                  className="flex flex-wrap items-center justify-between gap-2 border border-slate-200 bg-slate-50/40 p-2.5 font-mono text-[11px] dark:border-[#122030] dark:bg-[#050b12]"
                >
                  <div className="min-w-0 flex-1">
                    <span className="font-bold text-slate-900 dark:text-slate-100">{item.source_filename}</span>{" "}
                    <span className="text-[10px] text-slate-500">
                      ({item.status} &middot; {item.segments.length} segments)
                    </span>
                    {item.error && <p className="text-[10px] text-rose-600 dark:text-rose-400">{item.error}</p>}
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => {
                        setSelectedJobId(item.id);
                        setHistoryOpen(false);
                      }}
                      className="border border-slate-300 bg-white px-2.5 py-1 text-[10px] uppercase text-slate-800 dark:border-[#18293b] dark:bg-[#060d15] dark:text-slate-200"
                    >
                      Open
                    </button>
                    <button
                      type="button"
                      disabled={busyAction !== null}
                      onClick={() => void handleRetryAudio(item.id)}
                      className="bg-[#eab354] px-2.5 py-1 text-[10px] font-bold uppercase text-[#081018] disabled:opacity-50"
                    >
                      Retry
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      <form
        onSubmit={handleCreateAudio}
        className="space-y-5 border border-slate-200 bg-white p-4 sm:p-6 dark:border-[#122030] dark:bg-[#060d15]"
      >
        <div className="border-b border-slate-200 pb-3 dark:border-[#122030]">
          <span className="font-mono text-[11px] uppercase tracking-wider text-amber-700 dark:text-[#eab354]">
            Text with Timestamps &mdash; Audio Creation
          </span>
          <h2 className="mt-1 font-serif text-lg font-normal text-slate-900 dark:text-slate-100">
            Generate Synchronized Narration Audio from Timestamped Text
          </h2>
          <p className="mt-1 font-mono text-[11px] text-slate-500 dark:text-slate-400">
            Paste timestamped lines or edit segment timings directly, select your AI voice/style and optional music, and export synchronized MP3, WAV, SRT, and timestamps JSON.
          </p>
        </div>

        <div className="space-y-2">
          <label htmlFor="aud-title-input" className="block font-serif text-xs font-medium text-slate-700 dark:text-slate-300">
            Audio Output Title
          </label>
          <input
            id="aud-title-input"
            type="text"
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder="e.g. optimo360_voiceover"
            className={`${INPUT_CLASS} max-w-sm`}
          />
        </div>

        <div className="space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <label htmlFor="aud-script-input" className="block font-serif text-xs font-medium text-slate-700 dark:text-slate-300">
              Paste Script with Timestamps (Optional Quick Import)
            </label>
            <button
              type="button"
              onClick={handleParseScript}
              disabled={!scriptText.trim()}
              className="border border-amber-500/80 bg-amber-50/70 px-3 py-1 font-mono text-[10px] font-bold uppercase tracking-wider text-amber-900 hover:bg-amber-100 disabled:opacity-50 dark:border-[#9e7738] dark:bg-[#111c2a] dark:text-[#eab354]"
            >
              Parse Script into Segments
            </button>
          </div>
          <textarea
            id="aud-script-input"
            rows={4}
            value={scriptText}
            onChange={(e) => setScriptText(e.target.value)}
            placeholder={
              "[00:00 - 00:05] Welcome to Optimo360 tool management.\n[00:05 - 00:12] Start by entering your registered email and password.\n[00:12 - 00:18] Click Login to open the live Dashboard."
            }
            className={INPUT_CLASS}
          />
        </div>

        <div className="space-y-2.5 border border-slate-200 bg-slate-50/40 p-3 dark:border-[#122030] dark:bg-[#050b12]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-slate-800 dark:text-slate-200">
              Timestamped Segments ({rows.length})
            </span>
            <button
              type="button"
              onClick={() => {
                const lastRow = rows.at(-1);
                const lastEnd = lastRow ? parseTimecodeToMs(lastRow.endText) ?? 0 : 0;
                setRows((prev) => [
                  ...prev,
                  {
                    id: `row-${Date.now()}-${prev.length + 1}`,
                    startText: formatTimecode(lastEnd),
                    endText: formatTimecode(lastEnd + 5000),
                    text: "",
                  },
                ]);
              }}
              className="border border-slate-300 bg-white px-2.5 py-1 font-mono text-[10px] font-semibold uppercase text-slate-800 hover:border-amber-600 dark:border-[#18293b] dark:bg-[#060d15] dark:text-slate-200"
            >
              + Add Segment
            </button>
          </div>

          <div className="space-y-2">
            {rows.map((row, idx) => (
              <div key={row.id} className="grid gap-2 md:grid-cols-[110px_110px_1fr_auto]">
                <div>
                  <label htmlFor={`aud-start-${row.id}`} className="sr-only">
                    Segment {idx + 1} Start Time
                  </label>
                  <input
                    id={`aud-start-${row.id}`}
                    type="text"
                    value={row.startText}
                    onChange={(e) =>
                      setRows((prev) =>
                        prev.map((it, i) => (i === idx ? { ...it, startText: e.target.value } : it))
                      )
                    }
                    placeholder="00:00"
                    className={INPUT_CLASS}
                  />
                </div>
                <div>
                  <label htmlFor={`aud-end-${row.id}`} className="sr-only">
                    Segment {idx + 1} End Time
                  </label>
                  <input
                    id={`aud-end-${row.id}`}
                    type="text"
                    value={row.endText}
                    onChange={(e) =>
                      setRows((prev) =>
                        prev.map((it, i) => (i === idx ? { ...it, endText: e.target.value } : it))
                      )
                    }
                    placeholder="00:05"
                    className={INPUT_CLASS}
                  />
                </div>
                <div>
                  <label htmlFor={`aud-text-${row.id}`} className="sr-only">
                    Segment {idx + 1} Narration Text
                  </label>
                  <input
                    id={`aud-text-${row.id}`}
                    type="text"
                    value={row.text}
                    onChange={(e) =>
                      setRows((prev) =>
                        prev.map((it, i) => (i === idx ? { ...it, text: e.target.value } : it))
                      )
                    }
                    placeholder={`Narration text for segment ${idx + 1}...`}
                    className={INPUT_CLASS}
                  />
                </div>
                <button
                  type="button"
                  disabled={rows.length <= 1}
                  onClick={() => setRows((prev) => prev.filter((_, i) => i !== idx))}
                  className="border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-[10px] uppercase text-slate-600 hover:border-rose-500 hover:text-rose-600 disabled:opacity-40 dark:border-[#18293b] dark:bg-[#060d15] dark:text-slate-300"
                >
                  Remove
                </button>
              </div>
            ))}
          </div>
        </div>

        <AudioVoiceControls
          idPrefix="aud-tts"
          ttsModel={ttsModel}
          ttsVoice={ttsVoice}
          ttsStyle={ttsStyle}
          voices={voices}
          previewError={previewError}
          inputClass={INPUT_CLASS}
          showStylePresets
          onModelChange={setTtsModel}
          onVoiceChange={setTtsVoice}
          onStyleChange={setTtsStyle}
          onPreviewError={setPreviewError}
        />

        <div className="flex flex-wrap items-center gap-4 border-t border-slate-200 pt-3 dark:border-[#122030]">
          <label className="flex cursor-pointer items-center gap-2 font-mono text-[11px] text-slate-800 dark:text-slate-200">
            <input
              type="checkbox"
              checked={preserveTiming}
              onChange={(e) => setPreserveTiming(e.target.checked)}
              className="h-3.5 w-3.5 accent-amber-600 dark:accent-[#eab354]"
            />
            <span>Auto-fit speech tempo to timestamp windows</span>
          </label>
          <label className="flex cursor-pointer items-center gap-2 font-mono text-[11px] text-slate-800 dark:text-slate-200">
            <input
              type="checkbox"
              checked={useStub}
              onChange={(e) => setUseStub(e.target.checked)}
              className="h-3.5 w-3.5 accent-amber-600 dark:accent-[#eab354]"
            />
            <span>Use Offline Stubs</span>
          </label>
        </div>

        <BackgroundMusicSection
          selectedTrackId={backgroundMusicId}
          volume={backgroundMusicVolume}
          commercialUse={commercialUse}
          canAiSelect={false}
          aiSelection={null}
          busyAiSelect={false}
          onSelectTrack={(tid) => setBackgroundMusicId(tid)}
          onVolumeChange={(v) => setBackgroundMusicVolume(v)}
          onCommercialUseChange={(c) => setCommercialUse(c)}
          onAiSelectBestTrack={() => {}}
        />

        <div className="flex flex-wrap items-center justify-end gap-3">
          <button
            type="submit"
            disabled={busyAction !== null || isProcessing}
            className="inline-flex h-10 items-center bg-[#eab354] px-5 font-mono text-xs font-bold uppercase tracking-wider text-[#081018] transition hover:bg-[#f2be66] disabled:opacity-60"
          >
            {busyAction === "create" || isProcessing ? "Creating Audio..." : "Create Synchronized Audio"}
          </button>
        </div>
      </form>

      {error && (
        <div
          role="alert"
          className="border border-rose-300 bg-rose-50 px-4 py-2.5 font-mono text-xs text-rose-700 dark:border-rose-500/40 dark:bg-rose-950/50 dark:text-rose-200"
        >
          {error}
        </div>
      )}

      {statusNote && (
        <div
          role="status"
          className="border border-amber-300 bg-amber-50/70 px-4 py-2.5 font-mono text-xs text-amber-900 dark:border-[#9e7738] dark:bg-[#111c2a] dark:text-[#f5d08a]"
        >
          {statusNote}
        </div>
      )}

      {activeJob && (
        <div className="space-y-4 border border-slate-200 bg-white p-4 sm:p-6 dark:border-[#122030] dark:bg-[#060d15]">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-3 dark:border-[#122030]">
            <div>
              <h3 className="font-serif text-base font-normal text-slate-900 dark:text-slate-100">
                {activeJob.source_filename}{" "}
                <span className="font-mono text-xs text-slate-500">({activeJob.id})</span>
              </h3>
              <p className="mt-0.5 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                Status: <span className="font-semibold uppercase text-amber-700 dark:text-[#eab354]">{activeJob.status}</span>{" "}
                &middot; {activeJob.segments.length} segments &middot; {(activeJob.media.duration_ms / 1000).toFixed(1)}s
              </p>
              {activeJob.error && (
                <p className="mt-1 font-mono text-xs text-rose-700 dark:text-rose-300">Error: {activeJob.error}</p>
              )}
            </div>
            {activeJob.status === "failed" && (
              <button
                type="button"
                disabled={busyAction !== null}
                onClick={() => void handleRetryAudio(activeJob.id)}
                className="bg-[#eab354] px-3.5 py-2 font-mono text-[11px] font-bold uppercase text-[#081018] disabled:opacity-50"
              >
                Retry Audio Build
              </button>
            )}
          </div>

          {(liveActivity.length > 0 || currentOp || isProcessing) && (
            <div className="space-y-2 border border-slate-200 bg-slate-50/60 p-3 dark:border-[#122030] dark:bg-[#050b12]">
              <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px]">
                <span className="font-semibold uppercase tracking-wider text-slate-800 dark:text-slate-200">
                  Live Audio Synthesis Activity
                </span>
                <span className="font-bold text-amber-700 dark:text-[#eab354]">
                  {progressPct}% {currentOp ? `— ${currentOp}` : ""}
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden bg-slate-200 dark:bg-[#122030]">
                <div
                  style={{ width: `${progressPct}%` }}
                  className={`h-full transition-all duration-300 ${
                    activeJob.status === "failed" ? "bg-rose-600" : "bg-[#eab354]"
                  }`}
                />
              </div>
              <ul className="max-h-40 space-y-1 overflow-y-auto pt-1 font-mono text-[10px]">
                {liveActivity.slice(-15).map((act) => (
                  <li key={act.id} className="flex justify-between gap-2 text-slate-600 dark:text-slate-300">
                    <span>
                      <strong className="uppercase">[{act.status}]</strong> {act.operation}
                      {act.detail ? ` — ${act.detail}` : ""}
                    </span>
                    <span>{act.progress_pct}%</span>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {mp3Artifact && (
            <div className="space-y-3 border border-emerald-300/70 bg-emerald-50/30 p-3 dark:border-emerald-800/60 dark:bg-[#050b12]">
              <audio controls src={artifactUrl(mp3Artifact.url)} className="w-full" />
              <div className="flex flex-wrap items-center gap-2">
                <a
                  href={artifactUrl(mp3Artifact.url)}
                  download={mp3Artifact.name}
                  className="inline-flex h-8 items-center bg-[#eab354] px-3 font-mono text-[11px] font-bold uppercase tracking-wider text-[#081018]"
                >
                  Download Audio MP3
                </a>
                {wavArtifact && (
                  <a
                    href={artifactUrl(wavArtifact.url)}
                    download={wavArtifact.name}
                    className="inline-flex h-8 items-center bg-emerald-600 px-3 font-mono text-[11px] font-bold uppercase tracking-wider text-white"
                  >
                    Download Audio WAV
                  </a>
                )}
                {srtArtifact && (
                  <a
                    href={artifactUrl(srtArtifact.url)}
                    download={srtArtifact.name}
                    className="inline-flex h-8 items-center border border-slate-300 bg-white px-3 font-mono text-[11px] font-medium uppercase tracking-wider text-slate-700 dark:border-[#1b2f44] dark:bg-[#050b12] dark:text-slate-300"
                  >
                    Subtitles SRT
                  </a>
                )}
                {jsonArtifact && (
                  <a
                    href={artifactUrl(jsonArtifact.url)}
                    download={jsonArtifact.name}
                    className="inline-flex h-8 items-center border border-slate-300 bg-white px-3 font-mono text-[11px] font-medium uppercase tracking-wider text-slate-700 dark:border-[#1b2f44] dark:bg-[#050b12] dark:text-slate-300"
                  >
                    Timestamps JSON
                  </a>
                )}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
