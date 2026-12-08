export type RunStatus =
  | "pending"
  | "planning"
  | "planned"
  | "exploring"
  | "compiling"
  | "recording"
  | "repairing"
  | "paused"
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

export type AmbiguityKind = "missing_data" | "irreversible" | "ambiguous_target" | "general";

export interface AmbiguityFlag {
  step_id: string | null;
  severity: "warning" | "blocking";
  kind?: AmbiguityKind;
  message: string;
  suggestion: string | null;
}

export type InputMode = "human_type" | "fill_at_once";
export type WorkflowScope = "single_flow" | "whole_app";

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
  chapter_id?: string | null;
  chapter_index?: number | null;
  narration_text?: string | null;
  input_mode?: InputMode;
  condition_expression?: string | null;
}

export interface Plan {
  id: string;
  target_url: string;
  doc_title: string;
  requires_auth: boolean;
  workflow_scope?: WorkflowScope;
  discovered_routes?: string[];
  steps: PlanStep[];
  ambiguities: AmbiguityFlag[];
  notes: string | null;
  model_used: string;
  test_data_applied?: boolean;
  missing_data_step_ids?: string[];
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
  record_whole_app?: boolean;
  default_input_mode?: InputMode;
  adaptive_replan?: boolean;
  segment_by_chapter?: boolean | null;
  max_steps_per_run?: number | null;
  max_run_seconds?: number | null;
  max_discovery_routes?: number;
  agent_prompt?: string | null;
  test_environment?: boolean;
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
  step_title?: string | null;
  action_hint?: string | null;
  expected_input?: string | null;
  secret_key?: string | null;
  current_url?: string | null;
  screenshot_url: string | null;
  instructions: string;
}

export interface RunModelInfo {
  planner_model: string;
  complex_planner_model: string;
  decision_provider: string;
  decision_model: string;
  fallback_model: string;
  tts_model: string | null;
  tts_voice: string | null;
}

export interface RunDetail {
  id: string;
  status: RunStatus;
  target_url: string;
  doc_filename: string;
  options: RunOptions;
  plan: Plan | null;
  storyboard?: { steps?: Array<{ id: string }> } | null;
  steps: StepLogEntry[];
  artifacts: ArtifactInfo[];
  handoff: HandoffInfo | null;
  model_info?: RunModelInfo | null;
  error: string | null;
  created_at: string;
  updated_at: string;
}

export type SSEEventType =
  | "run.status"
  | "plan.ready"
  | "plan.adapted"
  | "app.discovered"
  | "perf.metric"
  | "chapter.completed"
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
