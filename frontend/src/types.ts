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

export interface PlanScanResponse {
  plan: Plan;
  blocking_count: number;
  warning_count: number;
  missing_data_count: number;
  has_issues: boolean;
  message: string;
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

export type VideoEditStatus =
  | "uploaded"
  | "transcribing"
  | "polishing"
  | "ready"
  | "rendering"
  | "completed"
  | "failed";

export type AudioReplaceMode = "replace" | "mix_duck";

export type VideoEditArtifactKind =
  | "source_video"
  | "edited_video"
  | "extracted_audio"
  | "audio_mp3"
  | "transcript_json"
  | "subtitles_srt";

export type SegmentOrigin =
  | "original_asr"
  | "ai_polished"
  | "merged_sentence"
  | "ai_generated"
  | "manual";

export type TimelineIssueKind =
  | "long_pause"
  | "silent_section"
  | "speech_without_transcript"
  | "transcript_without_audio"
  | "large_gap";

export interface WordTiming {
  word: string;
  start_ms: number;
  end_ms: number;
}

export interface TranscriptSegment {
  id: string;
  index: number;
  start_ms: number;
  end_ms: number;
  raw_text: string;
  edited_text: string;
  speaker?: string | null;
  words?: WordTiming[];
  origin?: SegmentOrigin;
  is_ai_generated?: boolean;
  source_segment_ids?: string[];
  provenance_note?: string | null;
  preview_audio_url?: string | null;
}

export interface AudioTimelineIssue {
  id: string;
  kind: TimelineIssueKind;
  severity: "warning" | "high";
  start_ms: number;
  end_ms: number;
  duration_ms: number;
  title: string;
  description: string;
  related_segment_ids: string[];
  suggested_action?: string | null;
  resolved: boolean;
}

export interface VideoEditActivityEntry {
  id: string;
  operation: string;
  detail: string;
  segment_id?: string | null;
  status: "pending" | "in_progress" | "completed" | "failed";
  progress_pct: number;
  error?: string | null;
  timestamp: string;
}

export interface VideoEditProposalOperation {
  op_id: string;
  action:
    | "update_segment"
    | "merge_segments"
    | "insert_segment"
    | "adjust_timing"
    | "trim_pauses"
    | "set_music";
  target_segment_ids: string[];
  start_ms?: number | null;
  end_ms?: number | null;
  before_text?: string | null;
  after_text?: string | null;
  music_track_id?: string | null;
  preview_audio_url?: string | null;
  rationale: string;
  is_ai_generated: boolean;
}

export interface VideoEditProposal {
  id: string;
  prompt: string;
  summary: string;
  status: "pending" | "approved" | "rejected";
  is_ai_generated_content: boolean;
  operations: VideoEditProposalOperation[];
  proposed_segments: TranscriptSegment[];
  proposed_options?: VideoEditOptions | null;
  created_at: string;
}

export interface BackgroundMusicTrack {
  id: string;
  name: string;
  genre: string;
  mood: string;
  duration_sec: number;
  bpm: number;
  license_name: string;
  commercial_use_allowed: boolean;
  attribution_required: boolean;
  attribution_text: string;
  description: string;
  preview_url: string;
  source_kind?: "local_dir" | "generative_cc0";
  license_status?: "verified_commercial" | "non_commercial" | "unverified";
  license_notes?: string;
  artist?: string | null;
  file_name?: string | null;
}

export interface AiAudioSelectionResult {
  selected_track_id?: string | null;
  selected_track_name?: string | null;
  reason: string;
  recommended_volume: number;
  loop_required: boolean;
  trim_required: boolean;
  fade_applied: boolean;
  license_status: "verified_commercial" | "non_commercial" | "unverified";
  commercial_use_permitted: boolean;
  license_warning?: string | null;
  selected_at: string;
}

export type AnomalySeverity = "critical" | "warning" | "validated";

export type AnomalyKind =
  | "duration_mismatch"
  | "audio_video_desync"
  | "missing_sentence"
  | "duplicated_sentence"
  | "sentence_order_change"
  | "unintended_silence"
  | "audio_overlap"
  | "abrupt_transition"
  | "incorrect_ai_narration"
  | "validated_section";

export interface ComparisonAnomaly {
  id: string;
  kind: AnomalyKind;
  severity: AnomalySeverity;
  title: string;
  description: string;
  timestamp_ms: number;
  end_ms: number;
  original_content: string;
  edited_content: string;
  suggested_correction?: string | null;
  related_segment_ids: string[];
  auto_fixable: boolean;
  status: "open" | "approved" | "dismissed";
}

export interface VideoEditComparisonReport {
  overall_status: "validated" | "warnings" | "critical";
  summary: string;
  original_duration_ms: number;
  edited_duration_ms: number;
  original_segment_count: number;
  edited_segment_count: number;
  original_word_count: number;
  edited_word_count: number;
  ai_added_segments: number;
  audio_track_name?: string | null;
  critical_count: number;
  warning_count: number;
  validated_count: number;
  anomalies: ComparisonAnomaly[];
  checked_at: string;
}

export interface MediaMetadata {
  duration_ms: number;
  width?: number | null;
  height?: number | null;
  vcodec?: string | null;
  acodec?: string | null;
  has_audio: boolean;
}

export interface VideoEditOptions {
  polish_prompt?: string | null;
  target_language?: string;
  tts_model?: string | null;
  tts_voice: string;
  tts_style?: string | null;
  preserve_timing?: boolean;
  audio_mode?: AudioReplaceMode;
  use_stub?: boolean;
  background_music_id?: string | null;
  background_music_volume?: number;
  tighten_pauses?: boolean;
  commercial_use?: boolean;
  auto_selected_music?: boolean;
}

export interface VideoEditArtifact {
  name: string;
  kind: VideoEditArtifactKind;
  path: string;
  url: string;
  size_bytes: number;
}

export interface VideoEditDetail {
  id: string;
  status: VideoEditStatus;
  source_filename: string;
  media: MediaMetadata;
  options: VideoEditOptions;
  original_segments?: TranscriptSegment[];
  segments: TranscriptSegment[];
  timeline_issues?: AudioTimelineIssue[];
  activity_log?: VideoEditActivityEntry[];
  progress_pct?: number;
  current_operation?: string | null;
  proposals?: VideoEditProposal[];
  ai_audio_selection?: AiAudioSelectionResult | null;
  comparison?: VideoEditComparisonReport | null;
  artifacts: VideoEditArtifact[];
  polish_summary?: string | null;
  error?: string | null;
  created_at: string;
  updated_at: string;
}
