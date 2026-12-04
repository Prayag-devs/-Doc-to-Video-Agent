export type RunStatus =
  | "pending"
  | "planning"
  | "planned"
  | "exploring"
  | "compiling"
  | "recording"
  | "repairing"
  | "waiting_handoff"
  | "completed"
  | "failed"
  | "cancelled";

export type StepStatus =
  | "pending"
  | "started"
  | "decided"
  | "acted"
  | "verified"
  | "failed"
  | "repaired"
  | "skipped";

export type PlanActionHint =
  | "goto"
  | "click"
  | "fill"
  | "press"
  | "select"
  | "scroll"
  | "wait_for"
  | "assert";

export interface AmbiguityFlag {
  step_id: string | null;
  severity: "warning" | "blocking";
  message: string;
  suggestion: string | null;
}

export interface PlanStep {
  id: string;
  order: number;
  title: string;
  intent: string;
  target_description: string;
  action_hint: PlanActionHint;
  input_value: string | null;
  expected_outcome: string;
  critical: boolean;
  confirmed: boolean;
  chapter_title: string | null;
  narration_text?: string | null;
}

export interface Plan {
  id: string;
  target_url: string;
  doc_title: string;
  requires_auth: boolean;
  steps: PlanStep[];
  ambiguities: AmbiguityFlag[];
  notes: string | null;
  model_used: string;
}

export interface RunOptions {
  fps: number;
  convert_mp4: boolean;
  use_stub: boolean;
  headless: boolean;
  decision_provider: "jev" | "openai" | "stub" | null;
  auto_start: boolean;
  narrate?: boolean;
  narration_script?: Record<string, string>;
  tts_model?: string | null;
  tts_voice?: string | null;
  tts_style?: string | null;
}

export interface TtsVoiceInfo {
  name: string;
  gender: string | null;
  language_codes: string[];
}

export interface TtsVoicesResponse {
  default_model: string;
  default_voice: string;
  default_style: string;
  voices: TtsVoiceInfo[];
}

export interface NarrationTimestampItem {
  step_id: number;
  title: string;
  text: string;
  start_ms: number;
  end_ms: number;
  duration_ms: number;
  start_timecode?: string;
  end_timecode?: string;
  clip_filename?: string;
  cached?: boolean;
}

export interface NarrationTimestampsPayload {
  total_clips: number;
  total_duration_ms: number;
  events: NarrationTimestampItem[];
}

export interface StepLogEntry {
  step_id: string;
  order: number;
  title: string;
  phase: "explore" | "replay" | "repair";
  status: StepStatus;
  action: string | null;
  confidence: number | null;
  used_fallback: boolean;
  screenshot_url: string | null;
  error: string | null;
  timestamp: string;
}

export interface ArtifactInfo {
  name: string;
  kind:
    | "video_webm"
    | "video_mp4"
    | "audio_mp3"
    | "audio_wav"
    | "timestamps"
    | "screenshot"
    | "storyboard"
    | "report"
    | "trace";
  path: string;
  url: string;
  size_bytes: number;
}

export interface HandoffInfo {
  reason: string;
  step_id: string | null;
  screenshot_url: string | null;
  instructions: string;
}

export interface RunDetail {
  id: string;
  status: RunStatus;
  target_url: string;
  doc_filename: string;
  options: RunOptions;
  plan: Plan | null;
  steps: StepLogEntry[];
  artifacts: ArtifactInfo[];
  handoff: HandoffInfo | null;
  error: string | null;
  created_at: string;
  updated_at: string;
}

export type SSEEventType =
  | "run.status"
  | "plan.ready"
  | "step.started"
  | "step.decision"
  | "step.action"
  | "step.verified"
  | "step.failed"
  | "handoff.required"
  | "run.completed"
  | "run.failed";

export interface SSEEventMessage {
  event: SSEEventType;
  run_id: string;
  step_id: string | null;
  data: Record<string, unknown>;
  timestamp: string;
}
