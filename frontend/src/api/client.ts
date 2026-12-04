import type {
  NarrationTimestampsPayload,
  Plan,
  PlanStep,
  RunDetail,
  RunOptions,
  TtsVoicesResponse,
} from "../types";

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

export async function cancelRun(runId: string): Promise<RunDetail> {
  return requestJson<RunDetail>(`/runs/${encodeURIComponent(runId)}/cancel`, {
    method: "POST",
  });
}

export async function resumeRun(
  runId: string,
  confirmStepIds: string[] = [],
  note?: string
): Promise<RunDetail> {
  return requestJson<RunDetail>(`/runs/${encodeURIComponent(runId)}/resume`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      confirm_step_ids: confirmStepIds,
      updated_credentials: {},
      note: note ?? null,
    }),
  });
}

export function artifactUrl(pathOrUrl: string): string {
  if (pathOrUrl.startsWith("http://") || pathOrUrl.startsWith("https://")) {
    return pathOrUrl;
  }
  return `${BASE}${pathOrUrl}`;
}
