import type {
  NarrationTimestampsPayload,
  Plan,
  PlanStep,
  RunDetail,
  RunOptions,
  TtsVoiceInfo,
  TtsVoicesResponse,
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

const BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${url}`, init);
  if (!res.ok) {
    let message = `${res.status} ${res.statusText}`;
    try {
      const payload = (await res.json()) as { detail?: string };
      if (payload.detail) message = payload.detail;
    } catch {
      // ignore non-json error body
    }
    throw new Error(message);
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
