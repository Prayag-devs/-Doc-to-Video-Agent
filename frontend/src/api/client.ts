import type {
  BackgroundMusicTrack,
  NarrationTimestampsPayload,
  Plan,
  PlanScanResponse,
  PlanStep,
  RunDetail,
  RunOptions,
  TranscriptSegment,
  TtsVoiceInfo,
  TtsVoicesResponse,
  VideoEditActivityEntry,
  VideoEditDetail,
  VideoEditOptions,
} from "../types";

export const DEFAULT_TTS_VOICES: TtsVoiceInfo[] = [
  { name: "Kore", gender: "Female", language_codes: ["en-US"] },
  { name: "Puck", gender: "Male", language_codes: ["en-US"] },
  { name: "Charon", gender: "Male", language_codes: ["en-US"] },
  { name: "Aoede", gender: "Female", language_codes: ["en-US"] },
  { name: "Fenrir", gender: "Male", language_codes: ["en-US"] },
  { name: "Leda", gender: "Female", language_codes: ["en-US"] },
  { name: "Orus", gender: "Male", language_codes: ["en-US"] },
  { name: "Zephyr", gender: "Female", language_codes: ["en-US"] },
];

export const OPENAI_TTS_VOICES: TtsVoiceInfo[] = [
  { name: "marin", gender: "Female · Presentation", language_codes: ["en-US"] },
  { name: "cedar", gender: "Male · Presentation", language_codes: ["en-US"] },
  { name: "coral", gender: "Female", language_codes: ["en-US"] },
  { name: "sage", gender: "Female", language_codes: ["en-US"] },
  { name: "alloy", gender: "Neutral", language_codes: ["en-US"] },
  { name: "ash", gender: "Male", language_codes: ["en-US"] },
  { name: "ballad", gender: "Male", language_codes: ["en-US"] },
  { name: "echo", gender: "Male", language_codes: ["en-US"] },
  { name: "fable", gender: "Neutral", language_codes: ["en-US"] },
  { name: "nova", gender: "Female", language_codes: ["en-US"] },
  { name: "onyx", gender: "Male", language_codes: ["en-US"] },
  { name: "shimmer", gender: "Female", language_codes: ["en-US"] },
  { name: "verse", gender: "Male", language_codes: ["en-US"] },
];

const BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${BASE}${url}`, init);
  } catch (err) {
    const raw = err instanceof Error ? err.message : String(err);
    if (/failed to fetch|networkerror|load failed/i.test(raw)) {
      throw new Error(
        `Cannot reach backend server (${BASE}). Make sure uvicorn is running and restart it if you pulled backend updates.`
      );
    }
    throw new Error(`Network request failed for ${url}: ${raw}`);
  }
  if (!res.ok) {
    const statusLabel = `${res.status}${res.statusText ? ` ${res.statusText}` : ""}`;
    let detailMsg = "";
    try {
      const rawText = await res.text();
      if (rawText) {
        try {
          const payload = JSON.parse(rawText) as {
            detail?: string | Array<{ loc?: unknown[]; msg?: string }>;
            message?: string;
            error?: string;
          };
          if (typeof payload.detail === "string" && payload.detail.trim()) {
            detailMsg = payload.detail.trim();
          } else if (Array.isArray(payload.detail)) {
            detailMsg = payload.detail
              .map((item) => {
                const loc = Array.isArray(item.loc) ? item.loc.slice(1).join(".") : "";
                return loc ? `${loc}: ${item.msg ?? "invalid"}` : String(item.msg ?? "invalid");
              })
              .filter(Boolean)
              .join("; ");
          } else if (typeof payload.message === "string" && payload.message.trim()) {
            detailMsg = payload.message.trim();
          } else if (typeof payload.error === "string" && payload.error.trim()) {
            detailMsg = payload.error.trim();
          }
        } catch {
          detailMsg = rawText.trim().slice(0, 300);
        }
      }
    } catch {
      // ignore unreadable response stream
    }
    throw new Error(detailMsg ? `${detailMsg} (HTTP ${statusLabel})` : `Request failed: HTTP ${statusLabel}`);
  }
  return (await res.json()) as T;
}

export interface CreateRunParams {
  targetUrl: string;
  docFile?: File | null;
  docText?: string;
  docFilename?: string;
  credentials: Record<string, string>;
  options: Partial<RunOptions>;
}

export async function createRun(params: CreateRunParams): Promise<RunDetail> {
  const form = new FormData();
  form.set("target_url", params.targetUrl);
  if (params.docFile) {
    form.set("doc", params.docFile);
  } else {
    form.set("doc_text", params.docText ?? "");
    form.set("doc_filename", params.docFilename ?? "instructions.md");
  }
  form.set("credentials", JSON.stringify(params.credentials));
  form.set("options", JSON.stringify(params.options));

  return requestJson<RunDetail>("/runs", { method: "POST", body: form });
}

export async function listRuns(): Promise<RunDetail[]> {
  return requestJson<RunDetail[]>("/runs");
}

export async function getRun(runId: string): Promise<RunDetail> {
  return requestJson<RunDetail>(`/runs/${encodeURIComponent(runId)}`);
}

export interface PlanNarrationOptions {
  narrate?: boolean;
  tts_model?: string | null;
  tts_voice?: string | null;
  tts_style?: string | null;
}

export async function updatePlan(
  runId: string,
  steps: PlanStep[],
  notes?: string | null,
  narration?: PlanNarrationOptions
): Promise<Plan> {
  return requestJson<Plan>(`/runs/${encodeURIComponent(runId)}/plan`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      steps,
      notes: notes ?? null,
      ...(narration ?? {}),
    }),
  });
}

export async function promptPlan(
  runId: string,
  prompt: string,
  useAgentTestData: boolean = false
): Promise<Plan> {
  return requestJson<Plan>(`/runs/${encodeURIComponent(runId)}/prompt`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompt,
      use_agent_test_data: useAgentTestData,
    }),
  });
}

export async function resolvePlanWithAi(
  runId: string,
  opts?: {
    stepId?: string | null;
    issueMessage?: string | null;
    prompt?: string;
    includeWarnings?: boolean;
  }
): Promise<Plan> {
  return requestJson<Plan>(`/runs/${encodeURIComponent(runId)}/resolve`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      step_id: opts?.stepId ?? null,
      issue_message: opts?.issueMessage ?? null,
      prompt: opts?.prompt ?? "",
      include_warnings: opts?.includeWarnings ?? true,
    }),
  });
}

export async function scanPlan(
  runId: string,
  steps?: PlanStep[],
  notes?: string | null
): Promise<PlanScanResponse> {
  return requestJson<PlanScanResponse>(`/runs/${encodeURIComponent(runId)}/scan`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      steps: steps ?? null,
      notes: notes ?? null,
    }),
  });
}

export async function listTtsVoices(): Promise<TtsVoicesResponse> {
  return requestJson<TtsVoicesResponse>("/runs/voices");
}

export async function fetchNarrationTimestamps(pathOrUrl: string): Promise<NarrationTimestampsPayload> {
  const res = await fetch(artifactUrl(pathOrUrl));
  if (!res.ok) {
    throw new Error(`${res.status} ${res.statusText}`);
  }
  return (await res.json()) as NarrationTimestampsPayload;
}

export async function startRun(runId: string): Promise<RunDetail> {
  return requestJson<RunDetail>(`/runs/${encodeURIComponent(runId)}/start`, {
    method: "POST",
  });
}

export async function pauseRun(runId: string): Promise<RunDetail> {
  return requestJson<RunDetail>(`/runs/${encodeURIComponent(runId)}/pause`, {
    method: "POST",
  });
}

export async function cancelRun(runId: string): Promise<RunDetail> {
  return requestJson<RunDetail>(`/runs/${encodeURIComponent(runId)}/cancel`, {
    method: "POST",
  });
}

export async function retryRun(runId: string): Promise<RunDetail> {
  return requestJson<RunDetail>(`/runs/${encodeURIComponent(runId)}/retry`, {
    method: "POST",
  });
}

export interface ResumeRunPayload {
  updatedCredentials?: Record<string, string>;
  updatedInputValue?: string | null;
  note?: string | null;
  resolveWithAi?: boolean;
}

export async function resumeRun(
  runId: string,
  confirmStepIds: string[] = [],
  payload?: ResumeRunPayload | string
): Promise<RunDetail> {
  const opts: ResumeRunPayload =
    typeof payload === "string" ? { note: payload } : payload ?? {};
  return requestJson<RunDetail>(`/runs/${encodeURIComponent(runId)}/resume`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      confirm_step_ids: confirmStepIds,
      updated_credentials: opts.updatedCredentials ?? {},
      updated_input_value: opts.updatedInputValue ?? null,
      note: opts.note ?? null,
      resolve_with_ai: Boolean(opts.resolveWithAi),
    }),
  });
}

export function artifactUrl(pathOrUrl: string): string {
  if (pathOrUrl.startsWith("http://") || pathOrUrl.startsWith("https://")) {
    return pathOrUrl;
  }
  return `${BASE}${pathOrUrl}`;
}

let activePreviewAudio: HTMLAudioElement | null = null;
let activePreviewObjectUrl: string | null = null;

export function ttsVoicePreviewUrl(
  voice: string,
  model?: string | null,
  style?: string | null
): string {
  const params = new URLSearchParams({ voice });
  if (model) params.set("model", model);
  if (style) params.set("style", style);
  return `${BASE}/runs/voices/preview?${params.toString()}`;
}

export async function playVoicePreview(
  voice: string,
  model?: string | null,
  style?: string | null,
  onError?: (message: string) => void
): Promise<void> {
  if (typeof Audio === "undefined" || typeof fetch === "undefined") return;
  try {
    const res = await fetch(ttsVoicePreviewUrl(voice, model, style));
    if (!res.ok) {
      let message = `${res.status} ${res.statusText}`;
      try {
        const payload = (await res.json()) as { detail?: string };
        if (payload.detail) message = payload.detail;
      } catch {
        // ignore non-json error body
      }
      onError?.(message);
      return;
    }

    const blob = await res.blob();
    if (activePreviewAudio) {
      activePreviewAudio.pause();
      activePreviewAudio.currentTime = 0;
    }
    if (activePreviewObjectUrl && typeof URL.revokeObjectURL === "function") {
      URL.revokeObjectURL(activePreviewObjectUrl);
      activePreviewObjectUrl = null;
    }

    const src =
      typeof URL.createObjectURL === "function"
        ? (activePreviewObjectUrl = URL.createObjectURL(blob))
        : ttsVoicePreviewUrl(voice, model, style);

    const audio = new Audio(src);
    activePreviewAudio = audio;
    const result = audio.play();
    if (result && typeof result.catch === "function") {
      result.catch((err) => {
        onError?.(err instanceof Error ? err.message : "Audio playback was blocked by browser");
      });
    }
  } catch (err) {
    onError?.(err instanceof Error ? err.message : "Failed to play voice preview");
  }
}

export async function uploadVideoForEdit(params: {
  videoFile: File;
  options?: Partial<VideoEditOptions>;
  autoPolish?: boolean;
  scriptText?: string;
}): Promise<VideoEditDetail> {
  const form = new FormData();
  form.set("video", params.videoFile);
  if (params.options) {
    form.set("options", JSON.stringify(params.options));
  }
  form.set("auto_polish", String(params.autoPolish ?? true));
  if (params.scriptText?.trim()) {
    form.set("script_text", params.scriptText.trim());
  }
  return requestJson<VideoEditDetail>("/video-edits", { method: "POST", body: form });
}

export async function listVideoEdits(): Promise<VideoEditDetail[]> {
  return requestJson<VideoEditDetail[]>("/video-edits");
}

export async function getVideoEdit(editId: string): Promise<VideoEditDetail> {
  return requestJson<VideoEditDetail>(`/video-edits/${encodeURIComponent(editId)}`);
}

export async function saveVideoEditSegments(
  editId: string,
  segments: TranscriptSegment[],
  options?: VideoEditOptions
): Promise<VideoEditDetail> {
  return requestJson<VideoEditDetail>(`/video-edits/${encodeURIComponent(editId)}/segments`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ segments, options: options ?? null }),
  });
}

export async function polishVideoEdit(
  editId: string,
  params: { polishPrompt?: string | null; targetLanguage?: string; useRaw?: boolean }
): Promise<VideoEditDetail> {
  return requestJson<VideoEditDetail>(`/video-edits/${encodeURIComponent(editId)}/polish`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      polish_prompt: params.polishPrompt ?? null,
      target_language: params.targetLanguage ?? "en",
      use_raw: Boolean(params.useRaw),
    }),
  });
}

export async function renderVideoEdit(
  editId: string,
  options?: VideoEditOptions
): Promise<VideoEditDetail> {
  return requestJson<VideoEditDetail>(`/video-edits/${encodeURIComponent(editId)}/render`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ options: options ?? null }),
  });
}

export async function retryVideoEdit(
  editId: string,
  options?: VideoEditOptions
): Promise<VideoEditDetail> {
  return requestJson<VideoEditDetail>(`/video-edits/${encodeURIComponent(editId)}/retry`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ options: options ?? null }),
  });
}

export async function fetchMusicCatalog(): Promise<BackgroundMusicTrack[]> {
  return requestJson<BackgroundMusicTrack[]>("/video-edits/music");
}

export async function proposeAiVideoEdit(
  editId: string,
  params: {
    prompt: string;
    playheadMs?: number | null;
    selectedSegmentIds?: string[];
    selectedIssueId?: string | null;
    mode?: "general" | "fill_gap" | "continuity";
  }
): Promise<VideoEditDetail> {
  return requestJson<VideoEditDetail>(`/video-edits/${encodeURIComponent(editId)}/ai-edit`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompt: params.prompt,
      playhead_ms: params.playheadMs ?? null,
      selected_segment_ids: params.selectedSegmentIds ?? [],
      selected_issue_id: params.selectedIssueId ?? null,
      mode: params.mode ?? "general",
    }),
  });
}

export async function resolveAiProposal(
  editId: string,
  proposalId: string,
  params: {
    decision: "approve" | "reject";
    editedSegments?: TranscriptSegment[];
  }
): Promise<VideoEditDetail> {
  return requestJson<VideoEditDetail>(
    `/video-edits/${encodeURIComponent(editId)}/proposals/${encodeURIComponent(proposalId)}/resolve`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        decision: params.decision,
        edited_segments: params.editedSegments ?? null,
      }),
    }
  );
}

export function subscribeVideoEditEvents(
  editId: string,
  onActivity: (entry: VideoEditActivityEntry) => void,
  onDone?: () => void
): () => void {
  if (typeof EventSource === "undefined") {
    return () => {};
  }
  const source = new EventSource(`${BASE}/video-edits/${encodeURIComponent(editId)}/events`);
  source.addEventListener("activity", (ev) => {
    try {
      const parsed = JSON.parse((ev as MessageEvent).data) as VideoEditActivityEntry;
      onActivity(parsed);
    } catch {
      // ignore malformed event payload
    }
  });
  source.addEventListener("done", () => {
    onDone?.();
    source.close();
  });
  return () => {
    source.close();
  };
}

export async function selectAiBackgroundAudio(
  editId: string,
  params: { commercialUse?: boolean; preferenceNote?: string | null }
): Promise<VideoEditDetail> {
  return requestJson<VideoEditDetail>(`/video-edits/${encodeURIComponent(editId)}/select-audio`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      commercial_use: Boolean(params.commercialUse),
      preference_note: params.preferenceNote ?? null,
    }),
  });
}

export async function fillGapsWithAi(
  editId: string,
  params?: {
    issueIds?: string[];
    maxGaps?: number;
    customInstruction?: string | null;
    regenerateProposalId?: string | null;
  }
): Promise<VideoEditDetail> {
  return requestJson<VideoEditDetail>(`/video-edits/${encodeURIComponent(editId)}/fill-gaps`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      issue_ids: params?.issueIds ?? [],
      max_gaps: params?.maxGaps ?? 3,
      custom_instruction: params?.customInstruction ?? null,
      regenerate_proposal_id: params?.regenerateProposalId ?? null,
    }),
  });
}

export async function resolveComparisonAnomaly(
  editId: string,
  anomalyId: string,
  decision: "approve" | "dismiss"
): Promise<VideoEditDetail> {
  return requestJson<VideoEditDetail>(
    `/video-edits/${encodeURIComponent(editId)}/anomalies/${encodeURIComponent(anomalyId)}/resolve`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ decision }),
    }
  );
}

export async function validateVideoEditComparison(editId: string): Promise<VideoEditDetail> {
  return requestJson<VideoEditDetail>(`/video-edits/${encodeURIComponent(editId)}/validate`, {
    method: "POST",
  });
}

export interface TimestampedAudioSegmentInput {
  start_ms: number;
  end_ms: number;
  text: string;
}

export async function createAudioFromTimestamps(payload: {
  title?: string;
  segments?: TimestampedAudioSegmentInput[];
  script_text?: string | null;
  options: VideoEditOptions;
}): Promise<VideoEditDetail> {
  return requestJson<VideoEditDetail>("/video-edits/audio-from-script", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      title: payload.title?.trim() || "timestamped_audio",
      segments: payload.segments ?? [],
      script_text: payload.script_text ?? null,
      options: payload.options,
    }),
  });
}
