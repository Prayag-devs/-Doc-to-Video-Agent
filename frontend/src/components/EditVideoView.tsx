import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  artifactUrl,
  fillGapsWithAi,
  getVideoEdit,
  listVideoEdits,
  polishVideoEdit,
  proposeAiVideoEdit,
  renderVideoEdit,
  resolveAiProposal,
  resolveComparisonAnomaly,
  retryVideoEdit,
  saveVideoEditSegments,
  selectAiBackgroundAudio,
  subscribeVideoEditEvents,
  uploadVideoForEdit,
  validateVideoEditComparison,
} from "../api/client";
import { useTtsVoiceDefaults } from "../hooks/useTtsVoiceDefaults";
import type {
  AudioReplaceMode,
  AudioTimelineIssue,
  TranscriptSegment,
  VideoEditActivityEntry,
  VideoEditDetail,
} from "../types";
import { AudioVoiceControls } from "./AudioVoiceControls";
import { BackgroundMusicSection } from "./BackgroundMusicSection";
import { ComparisonAnomalyPanel } from "./ComparisonAnomalyPanel";
import { parseTimecodeToMs, parseTimestampedLines } from "../utils/timestamps";
import { VideoTimelineBar } from "./VideoTimelineBar";

const INPUT_CLASS =
  "h-10 w-full border border-slate-300 bg-white px-3 font-mono text-xs text-slate-900 placeholder:text-slate-400 focus:border-amber-600 focus:outline-none dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-100 dark:placeholder:text-slate-500 dark:focus:border-[#eab354]";

const PROMPT_EXAMPLES: string[] = [
  "Add narration to this silent section",
  "Explain the issue discussed in this video",
  "Remove unnecessary pauses",
  "Improve the transition between these two sentences",
  "Add background music",
];

function formatMs(ms: number): string {
  const secs = Math.floor(ms / 1000);
  const mins = Math.floor(secs / 60);
  const rem = secs % 60;
  return `${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}.${String(
    Math.floor((ms % 1000) / 100)
  )}`;
}

function formatDuration(ms: number): string {
  if (ms <= 0) return "—";
  return `${(ms / 1000).toFixed(1)}s`;
}

const MAX_VIDEO_UPLOAD_MB = 500;
const MAX_VIDEO_UPLOAD_BYTES = MAX_VIDEO_UPLOAD_MB * 1024 * 1024;

export function EditVideoView() {
  const queryClient = useQueryClient();
  const videoRef = useRef<HTMLVideoElement | null>(null);

  const [selectedEditId, setSelectedEditId] = useState<string | null>(null);
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [polishPrompt, setPolishPrompt] = useState("");
  const [targetLanguage, setTargetLanguage] = useState("en");
  const [audioMode, setAudioMode] = useState<AudioReplaceMode>("replace");
  const [preserveTiming, setPreserveTiming] = useState(true);
  const [tightenPauses, setTightenPauses] = useState(false);
  const [useStub, setUseStub] = useState(false);
  const [backgroundMusicId, setBackgroundMusicId] = useState<string | null>(null);
  const [backgroundMusicVolume, setBackgroundMusicVolume] = useState<number>(0.14);
  const [commercialUse, setCommercialUse] = useState<boolean>(false);

  const [draftSegments, setDraftSegments] = useState<TranscriptSegment[]>([]);
  const [transcriptTab, setTranscriptTab] = useState<"ai" | "original">("ai");
  const [videoPreviewMode, setVideoPreviewMode] = useState<"edited" | "original">("edited");
  const [currentTimeMs, setCurrentTimeMs] = useState(0);

  const [aiPromptText, setAiPromptText] = useState("");
  const [selectedSegmentIds, setSelectedSegmentIds] = useState<string[]>([]);
  const [selectedIssueId, setSelectedIssueId] = useState<string | null>(null);
  const [proposalEdits, setProposalEdits] = useState<Record<string, TranscriptSegment[]>>({});
  const [liveActivity, setLiveActivity] = useState<VideoEditActivityEntry[]>([]);

  const [historyOpen, setHistoryOpen] = useState(false);
  const [showUploadForm, setShowUploadForm] = useState(true);
  const [showChangesOnly, setShowChangesOnly] = useState(false);
  const [uploadScriptText, setUploadScriptText] = useState("");
  const [importScriptOpen, setImportScriptOpen] = useState(false);
  const [importScriptText, setImportScriptText] = useState("");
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

  const editsListQuery = useQuery({
    queryKey: ["video-edits"],
    queryFn: listVideoEdits,
    refetchInterval: (query) => {
      const items = query.state.data ?? [];
      const activeInList = items.some(
        (it) => it.status === "transcribing" || it.status === "polishing" || it.status === "rendering"
      );
      return activeInList ? 1200 : false;
    },
  });

  const activeEditQuery = useQuery({
    queryKey: ["video-edit", selectedEditId],
    queryFn: () => getVideoEdit(selectedEditId!),
    enabled: Boolean(selectedEditId),
    refetchInterval: (query) => {
      const st = query.state.data?.status;
      return st === "transcribing" || st === "polishing" || st === "rendering" ? 900 : false;
    },
  });

  const activeEdit: VideoEditDetail | null = activeEditQuery.data ?? null;
  const isProcessing =
    activeEdit?.status === "transcribing" ||
    activeEdit?.status === "polishing" ||
    activeEdit?.status === "rendering";

  useEffect(() => {
    if (!activeEdit) return;
    setDraftSegments(activeEdit.segments);
    setLiveActivity(activeEdit.activity_log ?? []);
    if (activeEdit.options.tts_model) setTtsModel(activeEdit.options.tts_model);
    if (activeEdit.options.tts_voice) setTtsVoice(activeEdit.options.tts_voice);
    if (activeEdit.options.tts_style) setTtsStyle(activeEdit.options.tts_style);
    if (activeEdit.options.polish_prompt !== undefined && activeEdit.options.polish_prompt !== null) {
      setPolishPrompt(activeEdit.options.polish_prompt);
    }
    if (activeEdit.options.audio_mode) setAudioMode(activeEdit.options.audio_mode);
    if (activeEdit.options.preserve_timing !== undefined) setPreserveTiming(activeEdit.options.preserve_timing);
    if (activeEdit.options.tighten_pauses !== undefined) setTightenPauses(activeEdit.options.tighten_pauses);
    setBackgroundMusicId(activeEdit.options.background_music_id ?? null);
    if (activeEdit.options.background_music_volume !== undefined) {
      setBackgroundMusicVolume(activeEdit.options.background_music_volume);
    }
    if (activeEdit.options.commercial_use !== undefined) {
      setCommercialUse(activeEdit.options.commercial_use);
    }
    if (activeEdit.status === "completed") {
      setVideoPreviewMode("edited");
    }
  }, [activeEdit?.id, activeEdit?.updated_at]);

  // Real-time SSE progress listener while backend processing runs
  useEffect(() => {
    if (!activeEdit || !isProcessing) return;
    return subscribeVideoEditEvents(
      activeEdit.id,
      (entry) => {
        setLiveActivity((prev) => (prev.some((p) => p.id === entry.id) ? prev : [...prev, entry]));
      },
      () => {
        void queryClient.invalidateQueries({ queryKey: ["video-edit", activeEdit.id] });
      }
    );
  }, [activeEdit?.id, isProcessing, queryClient]);

  const syncEditCache = (detail: VideoEditDetail) => {
    setSelectedEditId(detail.id);
    queryClient.setQueryData(["video-edit", detail.id], detail);
    void queryClient.invalidateQueries({ queryKey: ["video-edits"] });
  };

  const buildCurrentOptions = () => ({
    polish_prompt: polishPrompt.trim() || null,
    target_language: targetLanguage.trim() || "en",
    tts_model: ttsModel,
    tts_voice: ttsVoice,
    tts_style: ttsStyle.trim() || null,
    preserve_timing: preserveTiming,
    tighten_pauses: tightenPauses,
    audio_mode: audioMode,
    use_stub: activeEdit?.options.use_stub ?? useStub,
    background_music_id: backgroundMusicId,
    background_music_volume: backgroundMusicVolume,
    commercial_use: commercialUse,
  });

  const seekToMs = (ms: number) => {
    const clamped = Math.max(0, ms);
    setCurrentTimeMs(clamped);
    if (videoRef.current) {
      videoRef.current.currentTime = clamped / 1000;
    }
  };

  const handleUpload = async (e: FormEvent) => {
    e.preventDefault();
    if (!videoFile) {
      setError("Choose a video file (.mp4, .webm, .mov, .mkv) first.");
      return;
    }
    if (videoFile.size > MAX_VIDEO_UPLOAD_BYTES) {
      setError(
        `Video file "${videoFile.name}" (${(videoFile.size / (1024 * 1024)).toFixed(
          1
        )} MB) exceeds the ${MAX_VIDEO_UPLOAD_MB} MB limit. Please upload a video of ${MAX_VIDEO_UPLOAD_MB} MB or less.`
      );
      return;
    }
    const trimmedScript = uploadScriptText.trim();
    if (trimmedScript) {
      const { error: scriptErr } = parseTimestampedLines(trimmedScript);
      if (scriptErr) {
        setError(scriptErr);
        return;
      }
    }
    setError(null);
    setStatusNote(null);
    setBusyAction("upload");
    try {
      const created = await uploadVideoForEdit({
        videoFile,
        autoPolish: trimmedScript ? false : true,
        scriptText: trimmedScript || undefined,
        options: {
          ...buildCurrentOptions(),
          use_stub: useStub,
        },
      });
      syncEditCache(created);
      setStatusNote(
        trimmedScript
          ? `Uploaded video with ${created.segments.length} timestamped script segment(s) (transcription skipped). Review or click Replace Audio & Export Video.`
          : "Video uploaded — extracting audio, detecting silence/gaps, aligning timestamps, and polishing transcript..."
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to upload video");
    } finally {
      setBusyAction(null);
    }
  };

  const handleSaveSegments = async () => {
    if (!activeEdit) return;
    setError(null);
    setStatusNote(null);
    setBusyAction("save");
    try {
      const updated = await saveVideoEditSegments(activeEdit.id, draftSegments, buildCurrentOptions());
      syncEditCache(updated);
      setStatusNote("Saved AI transcript segments, timing adjustments, and audio/music settings.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save transcript edits");
    } finally {
      setBusyAction(null);
    }
  };

  const handleApplyTimestampedScript = async () => {
    if (!activeEdit) return;
    const { rows: parsed, error: parseErr } = parseTimestampedLines(importScriptText);
    if (parseErr) {
      setError(parseErr);
      return;
    }
    const nextSegments: TranscriptSegment[] = parsed.map((r, i) => {
      const startMs = parseTimecodeToMs(r.startText) ?? 0;
      const endMs = parseTimecodeToMs(r.endText) ?? startMs + 2500;
      const txt = r.text.trim();
      return {
        id: `seg-${i + 1}`,
        index: i + 1,
        start_ms: startMs,
        end_ms: Math.max(startMs + 100, endMs),
        raw_text: txt,
        edited_text: txt,
        words: [],
        origin: "manual",
        is_ai_generated: false,
        source_segment_ids: [`seg-${i + 1}`],
      };
    });
    setError(null);
    setStatusNote(null);
    setBusyAction("save");
    try {
      const updated = await saveVideoEditSegments(activeEdit.id, nextSegments, buildCurrentOptions());
      syncEditCache(updated);
      setDraftSegments(updated.segments);
      setTranscriptTab("ai");
      setImportScriptOpen(false);
      setImportScriptText("");
      setStatusNote(
        `Applied ${nextSegments.length} timestamped text segment(s). Click Replace Audio & Export Video to synthesize and merge audio.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to apply timestamped script");
    } finally {
      setBusyAction(null);
    }
  };

  const handlePolishWithAi = async (useRaw: boolean = false) => {
    if (!activeEdit) return;
    setError(null);
    setStatusNote(null);
    setBusyAction("polish");
    try {
      if (!useRaw && draftSegments.length > 0) {
        await saveVideoEditSegments(activeEdit.id, draftSegments, buildCurrentOptions());
      }
      const polished = await polishVideoEdit(activeEdit.id, {
        polishPrompt: polishPrompt.trim() || null,
        targetLanguage: targetLanguage.trim() || "en",
        useRaw,
      });
      syncEditCache(polished);
      setStatusNote("AI-generated transcript updated while preserving Original Transcript intact.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "AI transcript polish failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleRenderVideo = async () => {
    if (!activeEdit) return;
    setError(null);
    setStatusNote(null);
    setBusyAction("render");
    try {
      const saved = await saveVideoEditSegments(activeEdit.id, draftSegments, buildCurrentOptions());
      const rendered = await renderVideoEdit(saved.id, saved.options);
      syncEditCache(rendered);
      setStatusNote("Synthesizing synchronized voiceover & background music onto untouched video frames...");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start audio replacement render");
    } finally {
      setBusyAction(null);
    }
  };

  const openFromHistory = (editId: string) => {
    setSelectedEditId(editId);
    setHistoryOpen(false);
    setShowUploadForm(false);
    setShowChangesOnly(true);
    setSelectedSegmentIds([]);
    setSelectedIssueId(null);
    setProposalEdits({});
    setAiPromptText("");
    setTranscriptTab("ai");
    setError(null);
    setStatusNote(null);
  };

  const handleRetryVideoEdit = async (targetEditId: string, isCurrentActive: boolean) => {
    setSelectedEditId(targetEditId);
    setShowUploadForm(false);
    setError(null);
    setStatusNote(null);
    setBusyAction(`retry-${targetEditId}`);
    try {
      let optsToSend = undefined;
      if (isCurrentActive && activeEdit && draftSegments.length > 0) {
        const saved = await saveVideoEditSegments(activeEdit.id, draftSegments, buildCurrentOptions());
        optsToSend = saved.options;
      }
      const resumed = await retryVideoEdit(targetEditId, optsToSend);
      syncEditCache(resumed);
      setLiveActivity(resumed.activity_log ?? []);
      setStatusNote(
        "Resumed processing from saved transcript & cached audio clips (0 Whisper/LLM or cached TTS tokens re-spent)."
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to retry video edit");
    } finally {
      setBusyAction(null);
    }
  };

  const handleProposeAiEdit = async (
    promptOverride?: string,
    modeOverride?: "general" | "fill_gap" | "continuity",
    issueOverride?: AudioTimelineIssue | null
  ) => {
    if (!activeEdit) return;
    const promptVal = (promptOverride ?? aiPromptText).trim();
    if (!promptVal) {
      setError("Describe the change you want in the AI Video Editing Prompt Box first.");
      return;
    }
    setError(null);
    setStatusNote(null);
    setBusyAction("ai-edit");
    try {
      if (draftSegments.length > 0) {
        await saveVideoEditSegments(activeEdit.id, draftSegments, buildCurrentOptions());
      }
      const targetIssue = issueOverride ?? null;
      const updated = await proposeAiVideoEdit(activeEdit.id, {
        prompt: promptVal,
        playheadMs: targetIssue ? targetIssue.start_ms : currentTimeMs,
        selectedSegmentIds,
        selectedIssueId: targetIssue?.id ?? selectedIssueId,
        mode: modeOverride ?? "general",
      });
      syncEditCache(updated);
      setStatusNote("Prepared AI edit preview below — review, edit if needed, and Approve or Reject.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to generate AI edit proposal");
    } finally {
      setBusyAction(null);
    }
  };

  const handleResolveProposal = async (proposalId: string, decision: "approve" | "reject") => {
    if (!activeEdit) return;
    setError(null);
    setStatusNote(null);
    setBusyAction(`prop-${proposalId}`);
    try {
      const updated = await resolveAiProposal(activeEdit.id, proposalId, {
        decision,
        editedSegments: decision === "approve" ? proposalEdits[proposalId] : undefined,
      });
      syncEditCache(updated);
      setStatusNote(
        decision === "approve"
          ? "Approved and applied AI changes (Original Transcript unchanged)."
          : "Rejected AI proposal — no changes applied."
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to resolve AI proposal");
    } finally {
      setBusyAction(null);
    }
  };

  const handleAiSelectTrack = async () => {
    if (!activeEdit) return;
    setError(null);
    setStatusNote(null);
    setBusyAction("select-audio");
    try {
      const updated = await selectAiBackgroundAudio(activeEdit.id, {
        commercialUse,
        preferenceNote: polishPrompt.trim() || null,
      });
      syncEditCache(updated);
      setStatusNote(updated.ai_audio_selection?.reason ?? "AI audio selection finished.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to run AI audio selection");
    } finally {
      setBusyAction(null);
    }
  };

  const handleFillGapsWithAi = async (regenerateProposalId?: string) => {
    if (!activeEdit) return;
    setError(null);
    setStatusNote(null);
    setBusyAction("fill-gaps");
    try {
      if (draftSegments.length > 0) {
        await saveVideoEditSegments(activeEdit.id, draftSegments, buildCurrentOptions());
      }
      const updated = await fillGapsWithAi(activeEdit.id, {
        issueIds: selectedIssueId ? [selectedIssueId] : [],
        maxGaps: 3,
        customInstruction: aiPromptText.trim() || null,
        regenerateProposalId: regenerateProposalId ?? null,
      });
      syncEditCache(updated);
      setStatusNote(
        "AI generated contextual gap-fill narration & audio preview — review, listen, and Approve, Reject, or Regenerate."
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to generate gap-fill narration");
    } finally {
      setBusyAction(null);
    }
  };

  const handleResolveAnomaly = async (anomalyId: string, decision: "approve" | "dismiss") => {
    if (!activeEdit) return;
    setError(null);
    setStatusNote(null);
    setBusyAction(`anom-${anomalyId}`);
    try {
      const updated = await resolveComparisonAnomaly(activeEdit.id, anomalyId, decision);
      syncEditCache(updated);
      setStatusNote("Anomaly updated and comparison validation re-run.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to resolve anomaly");
    } finally {
      setBusyAction(null);
    }
  };

  const handleRerunValidation = async () => {
    if (!activeEdit) return;
    setError(null);
    setBusyAction("validate");
    try {
      const updated = await validateVideoEditComparison(activeEdit.id);
      syncEditCache(updated);
      setStatusNote("Completed Original vs Edited validation pass.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Validation failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleMergeWithNext = (idx: number) => {
    setDraftSegments((prev) => {
      if (idx < 0 || idx >= prev.length - 1) return prev;
      const curr = prev[idx];
      const next = prev[idx + 1];
      if (!curr || !next) return prev;
      const merged: TranscriptSegment = {
        ...curr,
        end_ms: Math.max(curr.start_ms + 250, next.end_ms),
        raw_text: `${curr.raw_text.trim()} ${next.raw_text.trim()}`.trim(),
        edited_text: `${curr.edited_text.trim()} ${next.edited_text.trim()}`.trim(),
        origin: "manual",
        source_segment_ids: [...(curr.source_segment_ids ?? [curr.id]), ...(next.source_segment_ids ?? [next.id])],
        provenance_note: "Manually merged for continuous sentence flow.",
      };
      return [...prev.slice(0, idx), merged, ...prev.slice(idx + 2)].map((s, i) => ({
        ...s,
        index: i + 1,
      }));
    });
    setStatusNote("Merged adjacent segments — click Save Edits to persist and re-analyze timeline.");
  };

  const handleSplitSegment = (idx: number) => {
    setDraftSegments((prev) => {
      const seg = prev[idx];
      if (!seg) return prev;
      const words = seg.edited_text.trim().split(/\s+/);
      if (words.length < 2) return prev;
      const splitWordIdx = Math.ceil(words.length / 2);
      const midMs = Math.round((seg.start_ms + seg.end_ms) / 2);
      const leftText = words.slice(0, splitWordIdx).join(" ");
      const rightText = words.slice(splitWordIdx).join(" ");
      const left: TranscriptSegment = {
        ...seg,
        end_ms: Math.max(seg.start_ms + 250, midMs),
        edited_text: leftText,
        origin: "manual",
      };
      const right: TranscriptSegment = {
        ...seg,
        id: `${seg.id}-b-${Date.now().toString(36).slice(-3)}`,
        start_ms: left.end_ms,
        end_ms: Math.max(left.end_ms + 250, seg.end_ms),
        raw_text: seg.raw_text,
        edited_text: rightText,
        origin: "manual",
      };
      return [...prev.slice(0, idx), left, right, ...prev.slice(idx + 1)].map((s, i) => ({
        ...s,
        index: i + 1,
      }));
    });
    setStatusNote("Split segment — adjust boundaries if needed and click Save Edits.");
  };

  const editedVideo = activeEdit?.artifacts.find((a) => a.kind === "edited_video") ?? null;
  const sourceVideo = activeEdit?.artifacts.find((a) => a.kind === "source_video") ?? null;
  const audioMp3 = activeEdit?.artifacts.find((a) => a.kind === "audio_mp3") ?? null;
  const subtitlesSrt = activeEdit?.artifacts.find((a) => a.kind === "subtitles_srt") ?? null;
  const transcriptJson = activeEdit?.artifacts.find((a) => a.kind === "transcript_json") ?? null;
  const playerArtifact = videoPreviewMode === "edited" && editedVideo ? editedVideo : sourceVideo;

  const originalSegments = useMemo<TranscriptSegment[]>(() => {
    if (!activeEdit) return [];
    if (activeEdit.original_segments && activeEdit.original_segments.length > 0) {
      return activeEdit.original_segments;
    }
    return activeEdit.segments;
  }, [activeEdit]);

  const activeDisplayedSegments = transcriptTab === "original" ? originalSegments : draftSegments;
  const activeSubtitle = useMemo(() => {
    return (
      activeDisplayedSegments.find((s) => currentTimeMs >= s.start_ms && currentTimeMs <= s.end_ms) ??
      null
    );
  }, [activeDisplayedSegments, currentTimeMs]);

  const progressPct = activeEdit?.progress_pct ?? (liveActivity.at(-1)?.progress_pct ?? 0);
  const currentOp = activeEdit?.current_operation ?? liveActivity.at(-1)?.operation ?? null;
  const pendingProposals = (activeEdit?.proposals ?? []).filter((p) => p.status === "pending");
  const approvedProposals = (activeEdit?.proposals ?? []).filter((p) => p.status === "approved");
  const changedSegmentEntries = useMemo(
    () =>
      draftSegments
        .map((seg, idx) => ({ seg, idx }))
        .filter(({ seg }) => seg.is_ai_generated || seg.edited_text.trim() !== seg.raw_text.trim()),
    [draftSegments]
  );
  const displayedAiEntries = useMemo(
    () =>
      showChangesOnly
        ? changedSegmentEntries
        : draftSegments.map((seg, idx) => ({ seg, idx })),
    [showChangesOnly, changedSegmentEntries, draftSegments]
  );
  const historyItems = (editsListQuery.data ?? []).filter((item) => item.media?.vcodec !== "audio_only");
  const latestHistory = historyItems[0] ?? null;

  return (
    <div className="space-y-6">
      {historyItems.length > 0 && (
        <div className="border border-slate-200 bg-white dark:border-[#122030] dark:bg-[#060d15]">
          <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-5">
            <div className="min-w-0 flex-1">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-[10px] uppercase tracking-wider text-amber-700 dark:text-[#eab354]">
                  Edit Video History &amp; Saved Progress ({historyItems.length})
                </span>
                {latestHistory && (
                  <span className="font-mono text-[10px] text-slate-500 dark:text-slate-400">
                    Latest: {latestHistory.source_filename} ({latestHistory.status} &middot;{" "}
                    {latestHistory.progress_pct ?? 0}%)
                  </span>
                )}
              </div>
              <p className="mt-0.5 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                Saved transcripts, edits, and cached audio clips are preserved here so you can reopen or retry without re-spending processed tokens.
              </p>
            </div>
            <button
              type="button"
              aria-expanded={historyOpen}
              onClick={() => setHistoryOpen((prev) => !prev)}
              className="shrink-0 border border-slate-300 bg-white px-3 py-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-slate-800 hover:border-amber-600 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-200"
            >
              {historyOpen ? "Hide History" : `Show History (${historyItems.length})`}
            </button>
          </div>

          {historyOpen && (
            <div className="space-y-2 border-t border-slate-200 p-4 sm:px-5 dark:border-[#122030]">
              {historyItems.map((item) => {
                const pct = item.progress_pct ?? 0;
                const isSelected = item.id === selectedEditId;
                const isItemActive =
                  item.status === "transcribing" || item.status === "polishing" || item.status === "rendering";
                return (
                  <div
                    key={item.id}
                    className={`flex flex-col justify-between gap-3 border p-3 font-mono text-[11px] sm:flex-row sm:items-center ${
                      isSelected
                        ? "border-amber-600 bg-amber-50/50 dark:border-[#eab354] dark:bg-[#0d1723]"
                        : "border-slate-200 bg-slate-50/40 dark:border-[#122030] dark:bg-[#050b12]"
                    }`}
                  >
                    <div className="min-w-0 flex-1 space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-bold text-slate-900 dark:text-slate-100">{item.source_filename}</span>
                        <span className="text-[10px] text-slate-400">({item.id})</span>
                        <span
                          className={`border px-1.5 py-0.5 text-[9px] font-bold uppercase ${
                            item.status === "completed"
                              ? "border-emerald-500 text-emerald-700 dark:text-emerald-300"
                              : item.status === "failed"
                              ? "border-rose-500 text-rose-700 dark:text-rose-300"
                              : "border-amber-500 text-amber-800 dark:text-[#eab354]"
                          }`}
                        >
                          {item.status}
                        </span>
                        <span className="text-[10px] text-slate-500 dark:text-slate-400">
                          {item.segments.length} segments &middot; {pct}%
                        </span>
                      </div>

                      <div className="h-1.5 w-full max-w-md overflow-hidden bg-slate-200 dark:bg-[#122030]">
                        <div
                          style={{ width: `${pct}%` }}
                          className={`h-full ${
                            item.status === "failed"
                              ? "bg-rose-600"
                              : item.status === "completed"
                              ? "bg-emerald-600"
                              : "bg-[#eab354]"
                          }`}
                        />
                      </div>

                      {item.current_operation && (
                        <p className="break-words text-[10px] text-slate-600 dark:text-slate-300">
                          Last Step: {item.current_operation}
                        </p>
                      )}
                      {item.error && (
                        <p className="break-words text-[10px] text-rose-600 dark:text-rose-400">
                          Error: {item.error}
                        </p>
                      )}
                    </div>

                    <div className="flex shrink-0 items-center gap-2">
                      <button
                        type="button"
                        onClick={() => openFromHistory(item.id)}
                        className="border border-slate-300 bg-white px-3 py-1.5 text-[10px] font-semibold uppercase text-slate-800 hover:border-amber-600 dark:border-[#18293b] dark:bg-[#060d15] dark:text-slate-200"
                      >
                        {isSelected ? "Opened" : "Open"}
                      </button>
                      <button
                        type="button"
                        disabled={busyAction !== null}
                        onClick={() => void handleRetryVideoEdit(item.id, isSelected)}
                        className="bg-[#eab354] px-3 py-1.5 text-[10px] font-bold uppercase text-[#081018] hover:bg-[#f2be66] disabled:opacity-50"
                      >
                        {busyAction === `retry-${item.id}`
                          ? "Retrying..."
                          : isItemActive
                          ? "Retry Stuck"
                          : "Retry"}
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {showUploadForm && (
      <form
        onSubmit={handleUpload}
        className="space-y-5 border border-slate-200 bg-white p-4 sm:p-6 dark:border-[#122030] dark:bg-[#060d15]"
      >
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-200 pb-3 dark:border-[#122030]">
          <div>
            <span className="font-mono text-[11px] uppercase tracking-wider text-amber-700 dark:text-[#eab354]">
              Edit Video Mode &mdash; Synchronized Audio &amp; AI Narration Studio
            </span>
            <h2 className="mt-1 font-serif text-lg font-normal text-slate-900 dark:text-slate-100">
              Upload Video, Synchronize Transcript &amp; Upgrade Audio (Lossless Video Copy)
            </h2>
            <p className="mt-1 font-mono text-[11px] text-slate-500 dark:text-slate-400">
              Preserves the original transcript, aligns speech &amp; silence gaps on the timeline, lets AI suggest contextual additions for review, and mixes copyright-safe music without touching video frames.
            </p>
          </div>
        </div>

        <div className="grid gap-4 md:grid-cols-[1.2fr_1fr]">
          <div className="space-y-2">
            <label
              htmlFor="vedit-file-input"
              className="block font-serif text-xs font-medium text-slate-700 dark:text-slate-300"
            >
              Video File (.mp4, .webm, .mov, .mkv &middot; Max {MAX_VIDEO_UPLOAD_MB} MB)
            </label>
            <input
              id="vedit-file-input"
              type="file"
              accept="video/*,.mp4,.webm,.mov,.mkv,.m4v"
              onChange={(e) => {
                const f = e.target.files?.[0] ?? null;
                setVideoFile(f);
                if (f && f.size > MAX_VIDEO_UPLOAD_BYTES) {
                  setError(
                    `Video file "${f.name}" (${(f.size / (1024 * 1024)).toFixed(
                      1
                    )} MB) exceeds the ${MAX_VIDEO_UPLOAD_MB} MB limit. Please upload a video of ${MAX_VIDEO_UPLOAD_MB} MB or less.`
                  );
                } else {
                  setError(null);
                }
              }}
              className="w-full border border-dashed border-slate-300 bg-slate-50/60 px-3 py-2.5 font-mono text-xs text-slate-800 file:mr-3 file:border-0 file:bg-[#eab354] file:px-3 file:py-1.5 file:font-mono file:text-[11px] file:font-bold file:uppercase file:text-[#081018] dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-200"
            />
            {videoFile && (
              <p
                className={`font-mono text-[11px] ${
                  videoFile.size > MAX_VIDEO_UPLOAD_BYTES
                    ? "text-rose-600 dark:text-rose-400"
                    : "text-amber-700 dark:text-[#eab354]"
                }`}
              >
                Selected: {videoFile.name} ({(videoFile.size / (1024 * 1024)).toFixed(2)} MB)
              </p>
            )}
          </div>

          <div className="space-y-2">
            <label
              htmlFor="vedit-polish-prompt"
              className="block font-serif text-xs font-medium text-slate-700 dark:text-slate-300"
            >
              AI Tone &amp; Cleanup Instructions (Optional)
            </label>
            <textarea
              id="vedit-polish-prompt"
              rows={2}
              value={polishPrompt}
              onChange={(e) => setPolishPrompt(e.target.value)}
              placeholder="e.g. Fix grammar & fillers, make concise and executive for a product launch demo..."
              className="w-full border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-900 placeholder:text-slate-400 focus:border-amber-600 focus:outline-none dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-100 dark:focus:border-[#eab354]"
            />
          </div>
        </div>

        <div className="space-y-1.5">
          <label
            htmlFor="vedit-script-text"
            className="block font-serif text-xs font-medium text-slate-700 dark:text-slate-300"
          >
            Text with Timestamps for Audio Creation (Optional &mdash; Skips Transcription)
          </label>
          <textarea
            id="vedit-script-text"
            rows={3}
            value={uploadScriptText}
            onChange={(e) => setUploadScriptText(e.target.value)}
            placeholder={
              "Optional: paste timestamped text to create audio directly without transcribing the video:\n[00:00 - 00:05] Welcome to Optimo360.\n[00:05 - 00:12] Click Login to open the Dashboard."
            }
            className="w-full border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-900 placeholder:text-slate-400 focus:border-amber-600 focus:outline-none dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-100 dark:focus:border-[#eab354]"
          />
        </div>

        <AudioVoiceControls
          idPrefix="vedit-tts"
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
        <p className="font-mono text-[10px] text-slate-500 dark:text-slate-400">
          Note: Gemini TTS synthesis is paced at max 10 calls/minute (already cached segments cost 0 calls). If Gemini is down or rate-limited, switch TTS Model above to OpenAI (gpt-4o-mini-tts).
        </p>

        <div className="grid items-end gap-4 border-t border-slate-200 pt-4 sm:grid-cols-2 lg:grid-cols-5 dark:border-[#122030]">
          <div className="space-y-1.5">
            <label htmlFor="vedit-audio-mode" className="block font-serif text-xs font-medium text-slate-700 dark:text-slate-300">
              Audio Track Mode
            </label>
            <select
              id="vedit-audio-mode"
              value={audioMode}
              onChange={(e) => setAudioMode(e.target.value === "mix_duck" ? "mix_duck" : "replace")}
              className={INPUT_CLASS}
            >
              <option value="replace">Replace Original Audio Completely</option>
              <option value="mix_duck">Keep Original Low (Duck 18%)</option>
            </select>
          </div>

          <div className="space-y-1.5">
            <label htmlFor="vedit-language" className="block font-serif text-xs font-medium text-slate-700 dark:text-slate-300">
              Spoken Language
            </label>
            <input
              id="vedit-language"
              type="text"
              value={targetLanguage}
              onChange={(e) => setTargetLanguage(e.target.value)}
              placeholder="en"
              className={INPUT_CLASS}
            />
          </div>

          <label className="flex h-10 cursor-pointer items-center gap-2 border border-slate-300 bg-white px-2.5 font-mono text-[11px] text-slate-800 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-200">
            <input
              type="checkbox"
              checked={preserveTiming}
              onChange={(e) => setPreserveTiming(e.target.checked)}
              className="h-3.5 w-3.5 accent-amber-600 dark:accent-[#eab354]"
            />
            <span>Auto-fit timestamps</span>
          </label>

          <label className="flex h-10 cursor-pointer items-center gap-2 border border-slate-300 bg-white px-2.5 font-mono text-[11px] text-slate-800 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-200">
            <input
              type="checkbox"
              checked={tightenPauses}
              onChange={(e) => setTightenPauses(e.target.checked)}
              className="h-3.5 w-3.5 accent-amber-600 dark:accent-[#eab354]"
            />
            <span>Tighten long pauses</span>
          </label>

          <label className="flex h-10 cursor-pointer items-center gap-2 border border-slate-300 bg-white px-2.5 font-mono text-[11px] text-slate-800 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-200">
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
          canAiSelect={Boolean(activeEdit) && !isProcessing && busyAction === null}
          aiSelection={activeEdit?.ai_audio_selection ?? null}
          busyAiSelect={busyAction === "select-audio"}
          onSelectTrack={(tid) => setBackgroundMusicId(tid)}
          onVolumeChange={(v) => setBackgroundMusicVolume(v)}
          onCommercialUseChange={(c) => setCommercialUse(c)}
          onAiSelectBestTrack={() => void handleAiSelectTrack()}
        />

        <div className="flex flex-wrap items-center justify-end gap-3">
          <button
            type="submit"
            disabled={busyAction !== null}
            className="inline-flex h-10 items-center bg-[#eab354] px-5 font-mono text-xs font-bold uppercase tracking-wider text-[#081018] transition hover:bg-[#f2be66] disabled:opacity-60"
          >
            {busyAction === "upload" ? "Uploading..." : "Upload & Transcribe Video"}
          </button>
        </div>
      </form>
      )}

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

      {activeEdit && (
        <div className="space-y-5 border border-slate-200 bg-white p-4 sm:p-6 dark:border-[#122030] dark:bg-[#060d15]">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-3 dark:border-[#122030]">
            <div>
              <h3 className="font-serif text-base font-normal text-slate-900 dark:text-slate-100">
                {activeEdit.source_filename}{" "}
                <span className="font-mono text-xs text-slate-500 dark:text-slate-400">
                  ({activeEdit.id})
                </span>
              </h3>
              <p className="mt-0.5 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                Status:{" "}
                <span className="font-semibold uppercase text-amber-700 dark:text-[#eab354]">
                  {activeEdit.status}
                </span>{" "}
                &middot; Duration: {formatDuration(activeEdit.media.duration_ms)} &middot; Codec:{" "}
                {activeEdit.media.vcodec ?? "unknown"}{" "}
                {activeEdit.media.width && activeEdit.media.height
                  ? `(${activeEdit.media.width}×${activeEdit.media.height})`
                  : ""}
                {backgroundMusicId ? ` · Music: ${backgroundMusicId}` : ""}
              </p>
              {activeEdit.polish_summary && (
                <p className="mt-1 font-mono text-[11px] text-emerald-700 dark:text-emerald-400">
                  AI Polish: {activeEdit.polish_summary}
                </p>
              )}
              {activeEdit.error && (
                <p className="mt-1 font-mono text-xs text-rose-700 dark:text-rose-300">
                  Error: {activeEdit.error}
                </p>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {!showUploadForm && (
                <button
                  type="button"
                  onClick={() => {
                    setShowUploadForm(true);
                    setShowChangesOnly(false);
                    setSelectedEditId(null);
                  }}
                  className="inline-flex h-9 items-center border border-slate-300 bg-white px-3 font-mono text-[11px] font-medium uppercase tracking-wider text-slate-800 hover:border-amber-600 dark:border-[#1b2f44] dark:bg-[#050b12] dark:text-slate-200"
                >
                  + Upload New Video
                </button>
              )}
              <button
                type="button"
                disabled={isProcessing || busyAction !== null || draftSegments.length === 0}
                onClick={() => void handleSaveSegments()}
                className="inline-flex h-9 items-center border border-slate-300 bg-white px-3.5 font-mono text-[11px] font-medium uppercase tracking-wider text-slate-800 transition hover:border-amber-600 disabled:opacity-50 dark:border-[#1b2f44] dark:bg-[#050b12] dark:text-slate-200 dark:hover:border-[#eab354]"
              >
                {busyAction === "save" ? "Saving..." : "Save Edits"}
              </button>
              <button
                type="button"
                disabled={isProcessing || busyAction !== null || draftSegments.length === 0}
                onClick={() => void handlePolishWithAi(false)}
                className="inline-flex h-9 items-center border border-amber-500/80 bg-amber-50/70 px-3.5 font-mono text-[11px] font-bold uppercase tracking-wider text-amber-900 transition hover:bg-amber-100 disabled:opacity-50 dark:border-[#9e7738] dark:bg-[#111c2a] dark:text-[#eab354]"
              >
                {busyAction === "polish" ? "Polishing..." : "Re-polish with AI"}
              </button>
              <button
                type="button"
                disabled={isProcessing || busyAction !== null || draftSegments.length === 0}
                onClick={() => void handleFillGapsWithAi()}
                className="inline-flex h-9 items-center border border-emerald-600/80 bg-emerald-50/70 px-3.5 font-mono text-[11px] font-bold uppercase tracking-wider text-emerald-800 transition hover:bg-emerald-100 disabled:opacity-50 dark:border-emerald-700 dark:bg-emerald-950/50 dark:text-emerald-300"
              >
                {busyAction === "fill-gaps" ? "Analyzing Gaps..." : "Fill Gaps with AI"}
              </button>
              <button
                type="button"
                disabled={isProcessing || busyAction !== null || draftSegments.length === 0}
                onClick={() => void handleRenderVideo()}
                className="inline-flex h-9 items-center bg-[#eab354] px-4 font-mono text-[11px] font-bold uppercase tracking-wider text-[#081018] transition hover:bg-[#f2be66] disabled:opacity-50"
              >
                {activeEdit.status === "rendering" || busyAction === "render"
                  ? "Merging Audio..."
                  : "Replace Audio & Export Video"}
              </button>
              {(activeEdit.status === "failed" || isProcessing) && (
                <button
                  type="button"
                  disabled={busyAction !== null}
                  onClick={() => void handleRetryVideoEdit(activeEdit.id, true)}
                  className="inline-flex h-9 items-center border border-rose-500 bg-rose-50 px-3.5 font-mono text-[11px] font-bold uppercase tracking-wider text-rose-800 transition hover:bg-rose-100 disabled:opacity-50 dark:border-rose-600 dark:bg-rose-950/60 dark:text-rose-200"
                >
                  {busyAction === `retry-${activeEdit.id}` ? "Retrying..." : "Retry Render"}
                </button>
              )}
            </div>
          </div>

          {!showUploadForm && (
            <div className="border border-slate-200 bg-slate-50/40 p-3 dark:border-[#122030] dark:bg-[#050b12]">
              <AudioVoiceControls
                idPrefix="vedit-tts"
                ttsModel={ttsModel}
                ttsVoice={ttsVoice}
                ttsStyle={ttsStyle}
                voices={voices}
                previewError={previewError}
                inputClass={INPUT_CLASS}
                showStylePresets={false}
                onModelChange={setTtsModel}
                onVoiceChange={setTtsVoice}
                onStyleChange={setTtsStyle}
                onPreviewError={setPreviewError}
              />
            </div>
          )}

          <p className="font-mono text-[10px] text-slate-500 dark:text-slate-400">
            Note: Live Gemini TTS is automatically paced at 10 calls/minute (cached audio clips reuse 0 calls). If Gemini is down or rate-limited, switch TTS Model to OpenAI (gpt-4o-mini-tts) and click Replace Audio / Retry.
          </p>

          {/* Real-Time Progress & Activity Tracker */}
          {(liveActivity.length > 0 ||
            currentOp ||
            isProcessing ||
            activeEdit.status === "failed" ||
            busyAction === `retry-${activeEdit.id}`) && (
            <div className="space-y-2 border border-slate-200 bg-slate-50/60 p-3 dark:border-[#122030] dark:bg-[#050b12]">
              <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px]">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-semibold uppercase tracking-wider text-slate-800 dark:text-slate-200">
                    Live Processing &amp; Sync Activity
                  </span>
                  {liveActivity.length > 0 && (
                    <span className="text-[10px] text-slate-500 dark:text-slate-400">
                      ({liveActivity.filter((a) => a.status === "completed").length} done
                      {liveActivity.some((a) => a.status === "in_progress")
                        ? ` · ${liveActivity.filter((a) => a.status === "in_progress").length} running`
                        : ""}
                      {liveActivity.some((a) => a.status === "failed")
                        ? ` · ${liveActivity.filter((a) => a.status === "failed").length} failed`
                        : ""}
                      )
                    </span>
                  )}
                </div>
                <span className="font-bold text-amber-700 dark:text-[#eab354]">
                  {progressPct}% {currentOp ? `— ${currentOp}` : ""}
                </span>
              </div>
              <div
                role="progressbar"
                aria-label="Video processing progress"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={progressPct}
                className="h-2 w-full overflow-hidden bg-slate-200 dark:bg-[#122030]"
              >
                <div
                  style={{ width: `${progressPct}%` }}
                  className={`h-full transition-all duration-300 ${
                    activeEdit.status === "failed" ? "bg-rose-600" : "bg-[#eab354]"
                  }`}
                />
              </div>
              {activeEdit.status === "failed" && activeEdit.error && (
                <div className="border border-rose-300 bg-rose-50 px-2.5 py-1.5 font-mono text-[10px] text-rose-700 dark:border-rose-500/40 dark:bg-rose-950/40 dark:text-rose-200">
                  <strong>Failure Reason:</strong> {activeEdit.error}
                </div>
              )}
              <ul className="max-h-48 space-y-1 overflow-y-auto pt-1 font-mono text-[10px]">
                {liveActivity.slice(-25).map((act) => (
                  <li
                    key={act.id}
                    className={`flex flex-wrap items-center justify-between gap-2 border-b border-slate-200/60 pb-1 last:border-0 dark:border-[#122030]/60 ${
                      act.status === "failed"
                        ? "text-rose-600 dark:text-rose-400"
                        : act.status === "in_progress"
                        ? "text-amber-700 dark:text-[#eab354]"
                        : act.status === "completed"
                        ? "text-emerald-700 dark:text-emerald-400"
                        : "text-slate-600 dark:text-slate-300"
                    }`}
                  >
                    <span className="break-words">
                      <strong className="uppercase">[{act.status}]</strong> {act.operation}
                      {act.detail ? ` — ${act.detail}` : ""}
                      {act.error ? ` (Error: ${act.error})` : ""}
                    </span>
                    <span className="shrink-0 text-slate-400">{act.progress_pct}%</span>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {playerArtifact && (
            <div className="space-y-3 border border-slate-200 bg-slate-50/50 p-3 dark:border-[#122030] dark:bg-[#050b12]">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  {editedVideo && (
                    <button
                      type="button"
                      onClick={() => setVideoPreviewMode("edited")}
                      className={`border px-2.5 py-1 font-mono text-[11px] uppercase ${
                        videoPreviewMode === "edited"
                          ? "border-amber-600 bg-amber-50 font-bold text-amber-900 dark:border-[#eab354] dark:bg-[#14202e] dark:text-[#eab354]"
                          : "border-slate-300 text-slate-600 dark:border-[#18293b] dark:text-slate-300"
                      }`}
                    >
                      Updated Video
                    </button>
                  )}
                  {sourceVideo && (
                    <button
                      type="button"
                      onClick={() => setVideoPreviewMode("original")}
                      className={`border px-2.5 py-1 font-mono text-[11px] uppercase ${
                        videoPreviewMode === "original" || !editedVideo
                          ? "border-amber-600 bg-amber-50 font-bold text-amber-900 dark:border-[#eab354] dark:bg-[#14202e] dark:text-[#eab354]"
                          : "border-slate-300 text-slate-600 dark:border-[#18293b] dark:text-slate-300"
                      }`}
                    >
                      Original Video
                    </button>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  {editedVideo && (
                    <a
                      href={artifactUrl(editedVideo.url)}
                      download={editedVideo.name}
                      className="inline-flex h-8 items-center bg-[#eab354] px-3 font-mono text-[11px] font-bold uppercase tracking-wider text-[#081018] transition hover:bg-[#f2be66]"
                    >
                      Download Edited Video
                    </a>
                  )}
                  {audioMp3 && (
                    <a
                      href={artifactUrl(audioMp3.url)}
                      download={audioMp3.name}
                      className="inline-flex h-8 items-center bg-emerald-600 px-3 font-mono text-[11px] font-bold uppercase tracking-wider text-white transition hover:bg-emerald-700"
                    >
                      Download Audio MP3
                    </a>
                  )}
                  {subtitlesSrt && (
                    <a
                      href={artifactUrl(subtitlesSrt.url)}
                      download={subtitlesSrt.name}
                      className="inline-flex h-8 items-center border border-slate-300 bg-white px-3 font-mono text-[11px] font-medium uppercase tracking-wider text-slate-700 dark:border-[#1b2f44] dark:bg-[#050b12] dark:text-slate-300"
                    >
                      Subtitles SRT
                    </a>
                  )}
                  {transcriptJson && (
                    <a
                      href={artifactUrl(transcriptJson.url)}
                      download={transcriptJson.name}
                      className="inline-flex h-8 items-center border border-slate-300 bg-white px-3 font-mono text-[11px] font-medium uppercase tracking-wider text-slate-700 dark:border-[#1b2f44] dark:bg-[#050b12] dark:text-slate-300"
                    >
                      Transcript JSON
                    </a>
                  )}
                </div>
              </div>

              <video
                ref={videoRef}
                key={playerArtifact.url}
                controls
                onTimeUpdate={(e) => setCurrentTimeMs(Math.round(e.currentTarget.currentTime * 1000))}
                className="aspect-video w-full border border-slate-200 bg-black dark:border-[#18293b]"
                src={artifactUrl(playerArtifact.url)}
              />

              {/* Synchronized Live Subtitle Bar */}
              <div className="border border-slate-200 bg-white px-3 py-2 font-mono text-xs text-slate-800 dark:border-[#18293b] dark:bg-[#060d15] dark:text-slate-200">
                <span className="mr-2 text-[10px] uppercase tracking-wider text-amber-700 dark:text-[#eab354]">
                  Synced Caption ({transcriptTab === "original" ? "Original" : "AI"}):
                </span>
                {activeSubtitle
                  ? transcriptTab === "original"
                    ? activeSubtitle.raw_text
                    : activeSubtitle.edited_text
                  : "(No spoken caption at current playhead)"}
              </div>
            </div>
          )}

          {/* Synchronized Timeline & Red Issue Highlights */}
          {(activeEdit.media.duration_ms > 0 || draftSegments.length > 0) && (
            <VideoTimelineBar
              durationMs={activeEdit.media.duration_ms}
              currentTimeMs={currentTimeMs}
              segments={activeDisplayedSegments}
              issues={activeEdit.timeline_issues ?? []}
              selectedIssueId={selectedIssueId}
              onSeekMs={seekToMs}
              onSelectIssue={(iss) => setSelectedIssueId(iss.id)}
              onSuggestNarration={(iss) => {
                setSelectedIssueId(iss.id);
                const promptText = `Add contextual AI narration for the ${iss.kind.replace(/_/g, " ")} from ${formatMs(
                  iss.start_ms
                )} to ${formatMs(iss.end_ms)} without changing unrelated sections.`;
                setAiPromptText(promptText);
                void handleProposeAiEdit(promptText, "fill_gap", iss);
              }}
            />
          )}

          {/* AI Video Editing Prompt Box & Pending Approval Preview */}
          <div className="space-y-3 border border-amber-300/70 bg-amber-50/30 p-4 dark:border-[#9e7738]/60 dark:bg-[#09121d]">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <span className="font-mono text-[10px] uppercase tracking-wider text-amber-700 dark:text-[#eab354]">
                  Contextual AI Video Editing Prompt Box
                </span>
                <p className="font-mono text-[11px] text-slate-600 dark:text-slate-300">
                  Describe changes in plain English. Proposals are previewed for approval and never overwrite unrelated sections or original speech.
                </p>
              </div>
              {selectedSegmentIds.length > 0 && (
                <span className="border border-amber-500 px-2 py-0.5 font-mono text-[10px] text-amber-800 dark:text-[#eab354]">
                  Scoped to {selectedSegmentIds.length} selected segment(s)
                </span>
              )}
            </div>

            <div className="flex flex-wrap gap-1.5">
              {PROMPT_EXAMPLES.map((ex) => (
                <button
                  key={ex}
                  type="button"
                  onClick={() => setAiPromptText(ex)}
                  className="border border-slate-300 bg-white px-2 py-1 font-mono text-[10px] text-slate-700 hover:border-amber-600 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-300"
                >
                  {ex}
                </button>
              ))}
            </div>

            <div className="flex flex-col gap-2 sm:flex-row">
              <textarea
                aria-label="AI Video Editing Prompt"
                rows={2}
                value={aiPromptText}
                onChange={(e) => setAiPromptText(e.target.value)}
                placeholder="e.g. Add narration to this silent section, explain the issue discussed, tighten pauses, or add background music..."
                className="flex-1 border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-900 placeholder:text-slate-400 focus:border-amber-600 focus:outline-none dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-100"
              />
              <button
                type="button"
                disabled={isProcessing || busyAction !== null || !aiPromptText.trim()}
                onClick={() => void handleProposeAiEdit()}
                className="inline-flex h-10 shrink-0 items-center bg-[#eab354] px-4 font-mono text-[11px] font-bold uppercase tracking-wider text-[#081018] hover:bg-[#f2be66] disabled:opacity-50"
              >
                {busyAction === "ai-edit" ? "Generating Preview..." : "Preview AI Changes"}
              </button>
            </div>

            {pendingProposals.map((prop) => {
              const editableSegs = proposalEdits[prop.id] ?? prop.proposed_segments;
              return (
                <div
                  key={prop.id}
                  className="space-y-3 border border-amber-500 bg-white p-3.5 dark:border-[#eab354] dark:bg-[#050b12]"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-2 dark:border-[#122030]">
                    <div>
                      <span className="font-mono text-[10px] font-bold uppercase text-amber-700 dark:text-[#eab354]">
                        Pending AI Change Preview
                      </span>
                      <p className="font-mono text-xs font-semibold text-slate-900 dark:text-slate-100">
                        {prop.summary}
                      </p>
                      {prop.is_ai_generated_content && (
                        <p className="mt-0.5 font-mono text-[10px] text-emerald-700 dark:text-emerald-400">
                          Includes AI-Generated Narration (distinct from original spoken audio &mdash; review before applying).
                        </p>
                      )}
                    </div>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        disabled={busyAction !== null}
                        onClick={() => void handleFillGapsWithAi(prop.id)}
                        className="border border-amber-500 px-3 py-1 font-mono text-[11px] font-semibold uppercase text-amber-800 hover:bg-amber-50 dark:text-[#eab354]"
                      >
                        Regenerate
                      </button>
                      <button
                        type="button"
                        disabled={busyAction !== null}
                        onClick={() => void handleResolveProposal(prop.id, "reject")}
                        className="border border-rose-400 px-3 py-1 font-mono text-[11px] font-semibold uppercase text-rose-700 hover:bg-rose-50 dark:text-rose-300"
                      >
                        Reject
                      </button>
                      <button
                        type="button"
                        disabled={busyAction !== null}
                        onClick={() => void handleResolveProposal(prop.id, "approve")}
                        className="bg-emerald-600 px-3 py-1 font-mono text-[11px] font-bold uppercase text-white hover:bg-emerald-700"
                      >
                        Approve &amp; Apply
                      </button>
                    </div>
                  </div>

                  <div className="space-y-2">
                    {prop.operations.map((op) => (
                      <div
                        key={op.op_id}
                        className="border border-slate-200 bg-slate-50/50 p-2 font-mono text-[11px] dark:border-[#122030] dark:bg-[#060d15]"
                      >
                        <span className="font-bold uppercase text-amber-700 dark:text-[#eab354]">
                          {op.action}
                        </span>{" "}
                        <span className="text-slate-500 dark:text-slate-400">&mdash; {op.rationale}</span>
                        {op.before_text !== undefined && op.before_text !== null && (
                          <p className="mt-1 text-slate-500 line-through">Before: {op.before_text}</p>
                        )}
                        {op.after_text !== undefined && op.after_text !== null && (
                          <p className="mt-0.5 text-emerald-700 dark:text-emerald-300">After: {op.after_text}</p>
                        )}
                        {op.preview_audio_url && (
                          <div className="mt-2 flex flex-wrap items-center gap-2">
                            <span className="text-[10px] uppercase text-emerald-700 dark:text-emerald-400">
                              Preview Generated Audio:
                            </span>
                            <audio
                              controls
                              src={artifactUrl(op.preview_audio_url)}
                              className="h-8 max-w-xs"
                            />
                          </div>
                        )}
                      </div>
                    ))}
                    {editableSegs
                      .filter((s) => s.is_ai_generated)
                      .map((genSeg) => (
                        <div key={genSeg.id} className="space-y-1">
                          <label className="block font-mono text-[10px] uppercase text-emerald-700 dark:text-emerald-400">
                            Review / Edit AI-Generated Narration ({formatMs(genSeg.start_ms)} - {formatMs(genSeg.end_ms)})
                          </label>
                          <textarea
                            rows={2}
                            value={genSeg.edited_text}
                            onChange={(e) => {
                              const nextText = e.target.value;
                              setProposalEdits((prev) => ({
                                ...prev,
                                [prop.id]: (prev[prop.id] ?? prop.proposed_segments).map((item) =>
                                  item.id === genSeg.id ? { ...item, edited_text: nextText } : item
                                ),
                              }));
                            }}
                            className="w-full border border-emerald-400 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 dark:bg-[#060d15] dark:text-slate-100"
                          />
                        </div>
                      ))}
                  </div>
                </div>
              );
            })}
          </div>

          <ComparisonAnomalyPanel
            comparison={activeEdit.comparison ?? null}
            busyAction={busyAction}
            onJumpMs={seekToMs}
            onResolveAnomaly={(aid, dec) => void handleResolveAnomaly(aid, dec)}
            onRerunValidation={() => void handleRerunValidation()}
          />

          {/* Independent Original Transcript & AI-Generated Transcript Tabs */}
          {draftSegments.length > 0 || originalSegments.length > 0 ? (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-2 dark:border-[#122030]">
                <div role="tablist" aria-label="Transcript versions" className="flex items-center gap-2">
                  <button
                    role="tab"
                    type="button"
                    aria-selected={transcriptTab === "ai"}
                    onClick={() => setTranscriptTab("ai")}
                    className={`border px-3 py-1.5 font-mono text-[11px] uppercase tracking-wider ${
                      transcriptTab === "ai"
                        ? "border-amber-600 bg-amber-50 font-bold text-amber-900 dark:border-[#eab354] dark:bg-[#14202e] dark:text-[#eab354]"
                        : "border-slate-300 text-slate-600 dark:border-[#18293b] dark:text-slate-300"
                    }`}
                  >
                    AI-Generated Transcript ({draftSegments.length})
                  </button>
                  <button
                    role="tab"
                    type="button"
                    aria-selected={transcriptTab === "original"}
                    onClick={() => setTranscriptTab("original")}
                    className={`border px-3 py-1.5 font-mono text-[11px] uppercase tracking-wider ${
                      transcriptTab === "original"
                        ? "border-amber-600 bg-amber-50 font-bold text-amber-900 dark:border-[#eab354] dark:bg-[#14202e] dark:text-[#eab354]"
                        : "border-slate-300 text-slate-600 dark:border-[#18293b] dark:text-slate-300"
                    }`}
                  >
                    Original Transcript ({originalSegments.length})
                  </button>
                </div>

                <div className="flex flex-wrap items-center gap-3">
                  <button
                    type="button"
                    aria-pressed={showChangesOnly}
                    onClick={() => setShowChangesOnly((prev) => !prev)}
                    className={`border px-2.5 py-1 font-mono text-[10px] uppercase tracking-wider ${
                      showChangesOnly
                        ? "border-emerald-600 bg-emerald-50 font-bold text-emerald-800 dark:border-emerald-600 dark:bg-emerald-950/50 dark:text-emerald-300"
                        : "border-slate-300 text-slate-700 hover:border-amber-600 dark:border-[#18293b] dark:text-slate-300"
                    }`}
                  >
                    {showChangesOnly
                      ? `Changes Only (${changedSegmentEntries.length})`
                      : `All Segments (${draftSegments.length})`}
                  </button>
                  <button
                    type="button"
                    aria-expanded={importScriptOpen}
                    onClick={() => setImportScriptOpen((prev) => !prev)}
                    className="border border-slate-300 bg-white px-2.5 py-1 font-mono text-[10px] uppercase tracking-wider text-slate-700 hover:border-amber-600 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-300"
                  >
                    + Script with Timestamps
                  </button>
                  <button
                    type="button"
                    disabled={isProcessing || busyAction !== null}
                    onClick={() => void handlePolishWithAi(true)}
                    className="font-mono text-[11px] text-amber-700 underline hover:text-amber-800 dark:text-[#eab354]"
                  >
                    Re-polish from Original Transcript
                  </button>
                </div>
              </div>

              {importScriptOpen && (
                <div className="space-y-2 border border-amber-300/80 bg-amber-50/40 p-3 dark:border-[#9e7738]/70 dark:bg-[#09121d]">
                  <label
                    htmlFor="vedit-import-script"
                    className="block font-mono text-[10px] font-semibold uppercase tracking-wider text-amber-800 dark:text-[#eab354]"
                  >
                    Replace Segments Using Text with Timestamps
                  </label>
                  <textarea
                    id="vedit-import-script"
                    rows={4}
                    value={importScriptText}
                    onChange={(e) => setImportScriptText(e.target.value)}
                    placeholder={
                      "[00:00 - 00:05] Welcome to Optimo360.\n[00:05 - 00:12] Click Login to open the Dashboard."
                    }
                    className="w-full border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-900 focus:border-amber-600 focus:outline-none dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-100"
                  />
                  <div className="flex flex-wrap items-center justify-end gap-2">
                    <button
                      type="button"
                      onClick={() => setImportScriptOpen(false)}
                      className="border border-slate-300 bg-white px-3 py-1 font-mono text-[10px] uppercase text-slate-700 dark:border-[#18293b] dark:bg-[#060d15] dark:text-slate-300"
                    >
                      Cancel
                    </button>
                    <button
                      type="button"
                      disabled={busyAction !== null || !importScriptText.trim()}
                      onClick={() => void handleApplyTimestampedScript()}
                      className="bg-[#eab354] px-3 py-1 font-mono text-[10px] font-bold uppercase text-[#081018] disabled:opacity-50"
                    >
                      Apply Timestamped Script
                    </button>
                  </div>
                </div>
              )}

              {(showChangesOnly || approvedProposals.length > 0) && (
                <div className="border border-emerald-300/70 bg-emerald-50/40 px-3 py-2 font-mono text-[11px] text-emerald-900 dark:border-emerald-800/70 dark:bg-emerald-950/20 dark:text-emerald-200">
                  <strong>Changes Applied:</strong> {changedSegmentEntries.length} modified/AI-added segment(s) out of{" "}
                  {draftSegments.length}
                  {approvedProposals.length > 0 ? ` · ${approvedProposals.length} approved AI proposal(s)` : ""}
                  {backgroundMusicId ? ` · Music: ${backgroundMusicId}` : ""}
                  {ttsVoice ? ` · Voice: ${ttsVoice}` : ""}
                </div>
              )}

              {transcriptTab === "original" ? (
                <div className="space-y-2.5">
                  <p className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                    Read-only baseline transcribed directly from source audio. Never overwritten by AI edits.
                  </p>
                  {originalSegments.map((orig) => {
                    const isPlayingHere = currentTimeMs >= orig.start_ms && currentTimeMs <= orig.end_ms;
                    const matchingAi = draftSegments.find(
                      (a) => a.id === orig.id || (a.source_segment_ids ?? []).includes(orig.id)
                    );
                    return (
                      <div
                        key={orig.id}
                        className={`grid gap-3 border p-3 md:grid-cols-[145px_1fr_1fr] ${
                          isPlayingHere
                            ? "border-amber-600 bg-amber-50/40 dark:border-[#eab354] dark:bg-[#111c2a]"
                            : "border-slate-200 bg-slate-50/50 dark:border-[#122030] dark:bg-[#050b12]"
                        }`}
                      >
                        <div className="space-y-1 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                          <span className="block font-bold text-slate-800 dark:text-slate-200">
                            Original #{orig.index}
                          </span>
                          <span className="block">
                            {formatMs(orig.start_ms)} &ndash; {formatMs(orig.end_ms)}
                          </span>
                          <button
                            type="button"
                            onClick={() => seekToMs(orig.start_ms)}
                            className="border border-slate-300 bg-white px-2 py-0.5 text-[10px] uppercase text-slate-700 hover:border-amber-600 dark:border-[#18293b] dark:bg-[#060d15] dark:text-slate-300"
                          >
                            Seek
                          </button>
                        </div>
                        <div>
                          <span className="mb-1 block font-mono text-[10px] uppercase tracking-wider text-slate-400">
                            Verbatim Original Speech
                          </span>
                          <p className="font-mono text-xs text-slate-800 dark:text-slate-200">{orig.raw_text}</p>
                        </div>
                        <div>
                          <span className="mb-1 block font-mono text-[10px] uppercase tracking-wider text-amber-700 dark:text-[#eab354]">
                            Current AI Version Comparison
                          </span>
                          <p className="font-mono text-xs text-slate-600 dark:text-slate-400">
                            {matchingAi ? matchingAi.edited_text : "(No mapped AI segment)"}
                          </p>
                        </div>
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div className="space-y-2.5">
                  {showChangesOnly && displayedAiEntries.length === 0 ? (
                    <div className="border border-slate-200 bg-slate-50/60 p-3 font-mono text-xs text-slate-600 dark:border-[#122030] dark:bg-[#050b12] dark:text-slate-300">
                      No transcript text changes found in this edit (settings like voice or background music may have changed).{" "}
                      <button
                        type="button"
                        onClick={() => setShowChangesOnly(false)}
                        className="ml-1 font-bold text-amber-700 underline dark:text-[#eab354]"
                      >
                        Show All Segments
                      </button>
                    </div>
                  ) : (
                  displayedAiEntries.map(({ seg, idx }) => {
                    const isPlayingHere = currentTimeMs >= seg.start_ms && currentTimeMs <= seg.end_ms;
                    const isSelected = selectedSegmentIds.includes(seg.id);
                    return (
                      <div
                        key={seg.id}
                        className={`grid gap-3 border p-3 md:grid-cols-[175px_1fr_1.3fr] ${
                          isPlayingHere
                            ? "border-amber-600 bg-amber-50/40 dark:border-[#eab354] dark:bg-[#111c2a]"
                            : "border-slate-200 bg-slate-50/50 dark:border-[#122030] dark:bg-[#050b12]"
                        }`}
                      >
                        <div className="space-y-1.5 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                          <div className="flex items-center justify-between gap-1">
                            <span className="font-bold text-slate-800 dark:text-slate-200">
                              Segment {seg.index}
                            </span>
                            {seg.is_ai_generated && (
                              <span className="border border-emerald-500 px-1 py-0.5 text-[9px] font-bold uppercase text-emerald-700 dark:text-emerald-300">
                                AI Added
                              </span>
                            )}
                          </div>
                          <span>
                            {formatMs(seg.start_ms)} &ndash; {formatMs(seg.end_ms)}
                          </span>
                          <div className="grid grid-cols-2 gap-1 pt-0.5">
                            <input
                              type="number"
                              aria-label={`Segment ${seg.index} start ms`}
                              value={seg.start_ms}
                              onChange={(e) => {
                                const v = Math.max(0, Number(e.target.value) || 0);
                                setDraftSegments((prev) =>
                                  prev.map((item, i) => (i === idx ? { ...item, start_ms: v } : item))
                                );
                              }}
                              className="w-full border border-slate-300 bg-white px-1.5 py-0.5 text-[10px] text-slate-800 dark:border-[#18293b] dark:bg-[#060d15] dark:text-slate-200"
                            />
                            <input
                              type="number"
                              aria-label={`Segment ${seg.index} end ms`}
                              value={seg.end_ms}
                              onChange={(e) => {
                                const v = Math.max(seg.start_ms, Number(e.target.value) || seg.start_ms);
                                setDraftSegments((prev) =>
                                  prev.map((item, i) => (i === idx ? { ...item, end_ms: v } : item))
                                );
                              }}
                              className="w-full border border-slate-300 bg-white px-1.5 py-0.5 text-[10px] text-slate-800 dark:border-[#18293b] dark:bg-[#060d15] dark:text-slate-200"
                            />
                          </div>
                          <div className="flex flex-wrap gap-1 pt-1">
                            <button
                              type="button"
                              onClick={() => seekToMs(seg.start_ms)}
                              className="border border-slate-300 bg-white px-1.5 py-0.5 text-[10px] uppercase text-slate-700 dark:border-[#18293b] dark:bg-[#060d15] dark:text-slate-300"
                            >
                              Seek
                            </button>
                            <button
                              type="button"
                              onClick={() =>
                                setSelectedSegmentIds((prev) =>
                                  prev.includes(seg.id) ? prev.filter((x) => x !== seg.id) : [...prev, seg.id]
                                )
                              }
                              className={`border px-1.5 py-0.5 text-[10px] uppercase ${
                                isSelected
                                  ? "border-amber-600 bg-amber-100 font-bold text-amber-900 dark:bg-[#14202e] dark:text-[#eab354]"
                                  : "border-slate-300 bg-white text-slate-700 dark:border-[#18293b] dark:bg-[#060d15] dark:text-slate-300"
                              }`}
                            >
                              {isSelected ? "Scoped" : "Target AI"}
                            </button>
                            {idx < draftSegments.length - 1 && (
                              <button
                                type="button"
                                onClick={() => handleMergeWithNext(idx)}
                                className="border border-slate-300 bg-white px-1.5 py-0.5 text-[10px] uppercase text-slate-700 dark:border-[#18293b] dark:bg-[#060d15] dark:text-slate-300"
                              >
                                Merge &darr;
                              </button>
                            )}
                            {seg.edited_text.trim().split(/\s+/).length >= 2 && (
                              <button
                                type="button"
                                onClick={() => handleSplitSegment(idx)}
                                className="border border-slate-300 bg-white px-1.5 py-0.5 text-[10px] uppercase text-slate-700 dark:border-[#18293b] dark:bg-[#060d15] dark:text-slate-300"
                              >
                                Split
                              </button>
                            )}
                          </div>
                        </div>
                        <div>
                          <span className="mb-1 block font-mono text-[10px] uppercase tracking-wider text-slate-400">
                            Original Speech
                          </span>
                          <p className="font-mono text-xs text-slate-600 dark:text-slate-400">
                            {seg.raw_text || "(AI-generated segment — not spoken in original audio)"}
                          </p>
                          {seg.provenance_note && (
                            <p className="mt-1 font-mono text-[10px] text-slate-500 dark:text-slate-400">
                              {seg.provenance_note}
                            </p>
                          )}
                        </div>
                        <div>
                          <label
                            htmlFor={`seg-edit-${seg.id}`}
                            className="mb-1 block font-mono text-[10px] uppercase tracking-wider text-amber-700 dark:text-[#eab354]"
                          >
                            Updated Narration (Grammar / Spelling / Tone)
                          </label>
                          <textarea
                            id={`seg-edit-${seg.id}`}
                            rows={2}
                            value={seg.edited_text}
                            onChange={(e) => {
                              const val = e.target.value;
                              setDraftSegments((prev) =>
                                prev.map((item, i) => (i === idx ? { ...item, edited_text: val } : item))
                              );
                            }}
                            className="w-full border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-900 focus:border-amber-600 focus:outline-none dark:border-[#18293b] dark:bg-[#060d15] dark:text-slate-100 dark:focus:border-[#eab354]"
                          />
                        </div>
                      </div>
                    );
                  })
                  )}
                </div>
              )}
            </div>
          ) : (
            isProcessing && (
              <p className="font-mono text-xs text-slate-600 dark:text-slate-300">
                Processing video audio in the background...
              </p>
            )
          )}
        </div>
      )}
    </div>
  );
}
