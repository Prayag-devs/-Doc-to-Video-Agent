import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { EditVideoView } from "../EditVideoView";
import type { VideoEditDetail } from "../../types";

const READY_EDIT: VideoEditDetail = {
  id: "vedit-abc123",
  status: "ready",
  source_filename: "product_demo.mp4",
  media: {
    duration_ms: 8500,
    width: 1280,
    height: 720,
    vcodec: "h264",
    acodec: "aac",
    has_audio: true,
  },
  options: {
    polish_prompt: "Fix grammar and sound executive.",
    target_language: "en",
    tts_model: "gemini-3.8-flash-tts",
    tts_voice: "Kore",
    tts_style: "clear, calm, professional software walkthrough",
    preserve_timing: true,
    tighten_pauses: false,
    audio_mode: "replace",
    use_stub: true,
    background_music_id: null,
    background_music_volume: 0.14,
  },
  original_segments: [
    {
      id: "seg-1",
      index: 1,
      start_ms: 0,
      end_ms: 4200,
      raw_text: "uh welcome to the demo, today we gonna click save.",
      edited_text: "uh welcome to the demo, today we gonna click save.",
      origin: "original_asr",
    },
  ],
  segments: [
    {
      id: "seg-1",
      index: 1,
      start_ms: 0,
      end_ms: 4200,
      raw_text: "uh welcome to the demo, today we gonna click save.",
      edited_text: "Welcome to the demo. Today, we will click Save.",
      origin: "ai_polished",
    },
  ],
  timeline_issues: [
    {
      id: "issue-silence-1",
      kind: "silent_section",
      severity: "warning",
      start_ms: 4300,
      end_ms: 7800,
      duration_ms: 3500,
      title: "Silent section (3.5s)",
      description: "Sustained silence (3.5s) from 4.3s to 7.8s.",
      related_segment_ids: [],
      suggested_action: "Optionally request contextual AI narration.",
      resolved: false,
    },
  ],
  activity_log: [
    {
      id: "act-1",
      operation: "Processing source audio",
      detail: "Extracted 16kHz PCM WAV",
      status: "completed",
      progress_pct: 25,
      timestamp: "2026-12-08T05:00:00Z",
    },
    {
      id: "act-2",
      operation: "Completed synchronization",
      detail: "Ready: 1 original, 1 AI segments, 1 timeline note(s)",
      status: "completed",
      progress_pct: 100,
      timestamp: "2026-12-08T05:00:01Z",
    },
  ],
  progress_pct: 100,
  current_operation: "Completed synchronization",
  proposals: [],
  ai_audio_selection: null,
  comparison: {
    overall_status: "warnings",
    summary: "Compared 1 original vs 1 edited segment(s): 0 critical, 1 warning(s), 1 validated check(s).",
    original_duration_ms: 8500,
    edited_duration_ms: 8500,
    original_segment_count: 1,
    edited_segment_count: 1,
    original_word_count: 10,
    edited_word_count: 9,
    ai_added_segments: 0,
    audio_track_name: null,
    critical_count: 0,
    warning_count: 1,
    validated_count: 1,
    anomalies: [
      {
        id: "anom-abrupt-1",
        kind: "abrupt_transition",
        severity: "warning",
        title: "Abrupt pause after intro",
        description: "Check transition smoothness around 4.2s.",
        timestamp_ms: 4200,
        end_ms: 4500,
        original_content: "save.",
        edited_content: "Save",
        suggested_correction: "Ensure terminal punctuation.",
        related_segment_ids: ["seg-1"],
        auto_fixable: true,
        status: "open",
      },
      {
        id: "val-duration-ok",
        kind: "validated_section",
        severity: "validated",
        title: "Video duration & stream preserved",
        description: "Original (8.5s) matches edited output (8.5s).",
        timestamp_ms: 0,
        end_ms: 8500,
        original_content: "",
        edited_content: "",
        related_segment_ids: [],
        auto_fixable: false,
        status: "approved",
      },
    ],
    checked_at: "2026-12-08T05:00:01Z",
  },
  artifacts: [
    {
      name: "source.mp4",
      kind: "source_video",
      path: "source.mp4",
      url: "/video-edits/vedit-abc123/artifacts/source.mp4",
      size_bytes: 2048,
    },
  ],
  polish_summary: "Removed speech fillers and corrected grammar.",
  error: null,
  created_at: "2026-12-08T05:00:00Z",
  updated_at: "2026-12-08T05:00:01Z",
};

const MUSIC_TRACKS = [
  {
    id: "local-ncm-soft",
    name: "Atlasaudio Soft Presentation 621608",
    genre: "Soft Presentation Ambient",
    mood: "Calm & Non-Intrusive",
    duration_sec: 136,
    bpm: 84,
    license_name: "Unverified Local File License (Missing Metadata)",
    commercial_use_allowed: false,
    attribution_required: true,
    attribution_text: "Verify commercial rights before external distribution.",
    description: "Local NCM MP3 track.",
    preview_url: "/video-edits/music/local-ncm-soft/preview",
    source_kind: "local_dir",
    license_status: "unverified",
    license_notes: "No embedded license tag.",
    file_name: "atlasaudio-soft-presentation-621608.mp3",
  },
];

const COMPLETED_EDIT: VideoEditDetail = {
  ...READY_EDIT,
  status: "completed",
  options: {
    ...READY_EDIT.options,
    tts_voice: "Puck",
    tts_style: "warm, confident executive product presentation",
  },
  artifacts: [
    ...READY_EDIT.artifacts,
    {
      name: "edited_product_demo.mp4",
      kind: "edited_video",
      path: "edited_product_demo.mp4",
      url: "/video-edits/vedit-abc123/artifacts/edited_product_demo.mp4",
      size_bytes: 4096,
    },
    {
      name: "edited_product_demo_audio.mp3",
      kind: "audio_mp3",
      path: "edited_product_demo_audio.mp3",
      url: "/video-edits/vedit-abc123/artifacts/edited_product_demo_audio.mp3",
      size_bytes: 1024,
    },
    {
      name: "subtitles.srt",
      kind: "subtitles_srt",
      path: "subtitles.srt",
      url: "/video-edits/vedit-abc123/artifacts/subtitles.srt",
      size_bytes: 256,
    },
    {
      name: "transcript.json",
      kind: "transcript_json",
      path: "transcript.json",
      url: "/video-edits/vedit-abc123/artifacts/transcript.json",
      size_bytes: 512,
    },
  ],
};

function renderWithQuery() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <EditVideoView />
    </QueryClientProvider>
  );
}

describe("EditVideoView", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("uploads video, shows original vs polished transcript, edits text, applies voice style, and exports merged video", async () => {
    const user = userEvent.setup();
    vi.stubGlobal(
      "Audio",
      class {
        src = "";
        currentTime = 0;
        play = vi.fn().mockResolvedValue(undefined);
        pause = vi.fn();
      }
    );
    let rendered = false;

    const fetchMock = vi.fn().mockImplementation((url: string, init?: RequestInit) => {
      const target = String(url);
      const method = (init?.method ?? "GET").toUpperCase();

      if (target === "/runs/voices") {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              default_model: "gemini-3.8-flash-tts",
              default_voice: "Kore",
              default_style: "clear, calm, professional software walkthrough",
              voices: [
                { name: "Kore", gender: "Female", language_codes: ["en-US"] },
                { name: "Puck", gender: "Male", language_codes: ["en-US"] },
              ],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          )
        );
      }
      if (target.includes("/runs/voices/preview")) {
        return Promise.resolve(new Response(new Blob([new Uint8Array([82, 73])], { type: "audio/wav" }), { status: 200 }));
      }
      if (target === "/video-edits/music" && method === "GET") {
        return Promise.resolve(new Response(JSON.stringify(MUSIC_TRACKS), { status: 200, headers: { "Content-Type": "application/json" } }));
      }
      if (target === "/video-edits" && method === "GET") {
        return Promise.resolve(
          new Response(JSON.stringify(rendered ? [COMPLETED_EDIT] : []), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }
      if (target === "/video-edits" && method === "POST") {
        return Promise.resolve(new Response(JSON.stringify(READY_EDIT), { status: 201, headers: { "Content-Type": "application/json" } }));
      }
      if (target === "/video-edits/vedit-abc123" && method === "GET") {
        return Promise.resolve(
          new Response(JSON.stringify(rendered ? COMPLETED_EDIT : READY_EDIT), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }
      if (target === "/video-edits/vedit-abc123/segments" && method === "PUT") {
        return Promise.resolve(new Response(JSON.stringify(READY_EDIT), { status: 200, headers: { "Content-Type": "application/json" } }));
      }
      if (target === "/video-edits/vedit-abc123/polish" && method === "POST") {
        return Promise.resolve(new Response(JSON.stringify(READY_EDIT), { status: 200, headers: { "Content-Type": "application/json" } }));
      }
      if (target === "/video-edits/vedit-abc123/select-audio" && method === "POST") {
        const selectedDetail: VideoEditDetail = {
          ...READY_EDIT,
          updated_at: "2026-12-08T05:00:01.5Z",
          options: {
            ...READY_EDIT.options,
            background_music_id: "local-ncm-soft",
            background_music_volume: 0.12,
            auto_selected_music: true,
          },
          ai_audio_selection: {
            selected_track_id: "local-ncm-soft",
            selected_track_name: "Atlasaudio Soft Presentation 621608",
            reason: "Selected soft non-intrusive track matching technical pacing.",
            recommended_volume: 0.12,
            loop_required: false,
            trim_required: true,
            fade_applied: true,
            license_status: "unverified",
            commercial_use_permitted: false,
            license_warning: "Verify commercial rights before commercial publication.",
            selected_at: "2026-12-08T05:00:01Z",
          },
        };
        return Promise.resolve(new Response(JSON.stringify(selectedDetail), { status: 200, headers: { "Content-Type": "application/json" } }));
      }
      if (target === "/video-edits/vedit-abc123/fill-gaps" && method === "POST") {
        const fgEdit: VideoEditDetail = {
          ...READY_EDIT,
          updated_at: "2026-12-08T05:00:02Z",
          proposals: [
            {
              id: "prop-1",
              prompt: "Fill Gaps with AI",
              summary: "Proposed narration for 1 detected timeline gap.",
              status: "pending",
              is_ai_generated_content: true,
              operations: [
                {
                  op_id: "op-1",
                  action: "insert_segment",
                  target_segment_ids: ["ai-gen-1"],
                  start_ms: 4300,
                  end_ms: 7800,
                  before_text: "(silent / uncovered video window)",
                  after_text: "Let's pause to confirm the saved state on screen.",
                  preview_audio_url: "/video-edits/vedit-abc123/artifacts/previews/prop-1_ai-gen-1.wav",
                  rationale: "Contextual AI narration tailored to surrounding segments.",
                  is_ai_generated: true,
                },
              ],
              proposed_segments: [
                ...READY_EDIT.segments,
                {
                  id: "ai-gen-1",
                  index: 2,
                  start_ms: 4300,
                  end_ms: 7800,
                  raw_text: "",
                  edited_text: "Let's pause to confirm the saved state on screen.",
                  origin: "ai_generated",
                  is_ai_generated: true,
                  preview_audio_url: "/video-edits/vedit-abc123/artifacts/previews/prop-1_ai-gen-1.wav",
                },
              ],
              created_at: "2026-12-08T05:00:02Z",
            },
          ],
        };
        return Promise.resolve(new Response(JSON.stringify(fgEdit), { status: 200, headers: { "Content-Type": "application/json" } }));
      }
      if (target === "/video-edits/vedit-abc123/anomalies/anom-abrupt-1/resolve" && method === "POST") {
        const cleanEdit: VideoEditDetail = {
          ...READY_EDIT,
          updated_at: "2026-12-08T05:00:02.5Z",
          comparison: {
            ...READY_EDIT.comparison!,
            overall_status: "validated",
            warning_count: 0,
            anomalies: READY_EDIT.comparison!.anomalies.filter((a) => a.id !== "anom-abrupt-1"),
          },
        };
        return Promise.resolve(new Response(JSON.stringify(cleanEdit), { status: 200, headers: { "Content-Type": "application/json" } }));
      }
      if (target === "/video-edits/vedit-abc123/ai-edit" && method === "POST") {
        const proposedEdit: VideoEditDetail = {
          ...READY_EDIT,
          updated_at: "2026-12-08T05:00:02Z",
          proposals: [
            {
              id: "prop-1",
              prompt: "Add narration to silent section",
              summary: "Propose contextual AI narration at 4.3s-7.8s.",
              status: "pending",
              is_ai_generated_content: true,
              operations: [
                {
                  op_id: "op-1",
                  action: "insert_segment",
                  target_segment_ids: ["ai-gen-1"],
                  start_ms: 4300,
                  end_ms: 7800,
                  before_text: "(silent / uncovered video window)",
                  after_text: "Let's pause to confirm the saved state on screen.",
                  rationale: "Contextual AI narration tailored to surrounding segments.",
                  is_ai_generated: true,
                },
              ],
              proposed_segments: [
                ...READY_EDIT.segments,
                {
                  id: "ai-gen-1",
                  index: 2,
                  start_ms: 4300,
                  end_ms: 7800,
                  raw_text: "",
                  edited_text: "Let's pause to confirm the saved state on screen.",
                  origin: "ai_generated",
                  is_ai_generated: true,
                },
              ],
              created_at: "2026-12-08T05:00:02Z",
            },
          ],
        };
        return Promise.resolve(new Response(JSON.stringify(proposedEdit), { status: 200, headers: { "Content-Type": "application/json" } }));
      }
      if (target === "/video-edits/vedit-abc123/proposals/prop-1/resolve" && method === "POST") {
        const appliedEdit: VideoEditDetail = {
          ...READY_EDIT,
          updated_at: "2026-12-08T05:00:03Z",
          segments: [
            ...READY_EDIT.segments,
            {
              id: "ai-gen-1",
              index: 2,
              start_ms: 4300,
              end_ms: 7800,
              raw_text: "",
              edited_text: "Let's pause to confirm the saved state on screen.",
              origin: "ai_generated",
              is_ai_generated: true,
            },
          ],
          proposals: [],
        };
        return Promise.resolve(new Response(JSON.stringify(appliedEdit), { status: 200, headers: { "Content-Type": "application/json" } }));
      }
      if (target === "/video-edits/vedit-abc123/render" && method === "POST") {
        rendered = true;
        return Promise.resolve(new Response(JSON.stringify(COMPLETED_EDIT), { status: 200, headers: { "Content-Type": "application/json" } }));
      }
      if (target === "/video-edits/vedit-abc123/retry" && method === "POST") {
        rendered = true;
        return Promise.resolve(new Response(JSON.stringify(COMPLETED_EDIT), { status: 200, headers: { "Content-Type": "application/json" } }));
      }
      return Promise.resolve(new Response(JSON.stringify({}), { status: 200, headers: { "Content-Type": "application/json" } }));
    });
    vi.stubGlobal("fetch", fetchMock);

    renderWithQuery();

    const fileInput = screen.getByLabelText(/Video File/i);
    const fakeVideo = new File([new Uint8Array([0, 1, 2, 3])], "product_demo.mp4", { type: "video/mp4" });
    await user.upload(fileInput, fakeVideo);

    await user.click(screen.getByRole("button", { name: "warm, confident executive product presentation" }));
    await user.selectOptions(screen.getByLabelText(/Audio Voice/i), "Puck");

    await user.click(screen.getByRole("button", { name: "Upload & Transcribe Video" }));

    await waitFor(() => {
      expect(screen.getByText(/uh welcome to the demo, today we gonna click save\./i)).toBeInTheDocument();
    });

    // Verify local NCM audio library, license disclosure & AI Select Audio button
    expect(screen.getByText("Atlasaudio Soft Presentation 621608")).toBeInTheDocument();
    expect(screen.getByText("License Unverified")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "AI Select Audio" }));
    await waitFor(() => {
      expect(screen.getAllByText(/Selected soft non-intrusive track matching technical pacing\./i).length).toBeGreaterThanOrEqual(1);
    });

    // Verify Comparison & Anomaly Detection Results (Orange warning + Green validated)
    expect(screen.getByText(/Original vs Edited Comparison/i)).toBeInTheDocument();
    expect(screen.getByText("ORANGE REVIEW")).toBeInTheDocument();
    expect(screen.getByText("GREEN VALIDATED")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Approve Suggested Fix" }));

    // Verify live progress bar and red timeline issue + jump
    expect(screen.getByRole("progressbar", { name: /Video processing progress/i })).toHaveAttribute(
      "aria-valuenow",
      "100"
    );
    expect(screen.getByText(/Sustained silence \(3\.5s\)/i)).toBeInTheDocument();

    // Switch between AI-Generated Transcript and Original Transcript tabs cleanly
    await user.click(screen.getByRole("tab", { name: /Original Transcript/i }));
    expect(screen.getByText(/Verbatim Original Speech/i)).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: /AI-Generated Transcript/i }));

    // Trigger dedicated 'Fill Gaps with AI' button, verify preview audio + Approve
    await user.click(screen.getByRole("button", { name: "Fill Gaps with AI" }));
    await waitFor(() => {
      expect(screen.getByText(/Pending AI Change Preview/i)).toBeInTheDocument();
      expect(screen.getByText(/Preview Generated Audio:/i)).toBeInTheDocument();
    });
    await user.click(screen.getByRole("button", { name: /Approve & Apply/i }));
    await waitFor(() => {
      expect(screen.getByDisplayValue(/Let's pause to confirm the saved state on screen\./i)).toBeInTheDocument();
    });

    const editTextarea = screen.getByLabelText(/Updated Narration/i, {
      selector: "#seg-edit-seg-1",
    }) as HTMLTextAreaElement;
    expect(editTextarea.value).toBe("Welcome to the demo. Today, we will click Save.");

    await user.click(screen.getByRole("button", { name: "Re-polish with AI" }));
    await user.click(screen.getByRole("button", { name: "Replace Audio & Export Video" }));

    await waitFor(() => {
      expect(screen.getByRole("link", { name: "Download Edited Video" })).toHaveAttribute(
        "href",
        "/video-edits/vedit-abc123/artifacts/edited_product_demo.mp4"
      );
      expect(screen.getByRole("link", { name: "Download Audio MP3" })).toBeInTheDocument();
      expect(screen.getByRole("link", { name: "Subtitles SRT" })).toBeInTheDocument();
      expect(screen.getByRole("link", { name: "Transcript JSON" })).toBeInTheDocument();
    });

    // Verify top collapsible Edit Video History & Saved Progress section renders collapsed by default,
    // expands when toggled, and Retry calls /retry without losing progress.
    expect(screen.getByText(/Edit Video History & Saved Progress \(1\)/i)).toBeInTheDocument();
    const toggleBtn = screen.getByRole("button", { name: /Show History \(1\)/i });
    expect(toggleBtn).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByRole("button", { name: "Retry" })).not.toBeInTheDocument();

    await user.click(toggleBtn);
    expect(screen.getByRole("button", { name: /Hide History/i })).toHaveAttribute("aria-expanded", "true");

    // Clicking Open (or Opened) hides the new upload form and focuses on Changes Only
    await user.click(screen.getByRole("button", { name: /^Open(?:ed)?$/i }));
    expect(screen.queryByRole("button", { name: /Upload & Transcribe Video/i })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Changes Only \(/i })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByText(/Changes Applied:/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /\+ Upload New Video/i })).toBeInTheDocument();
    expect(screen.getByText(/10 calls\/minute/i)).toBeInTheDocument();

    // Switching TTS Model to OpenAI in History view automatically selects an OpenAI presentation voice
    await user.selectOptions(screen.getByLabelText("TTS Model"), "gpt-4o-mini-tts");
    expect((screen.getByLabelText("Audio Voice") as HTMLSelectElement).value).toBe("marin");

    // Expand History again and click Retry
    await user.click(screen.getByRole("button", { name: /Show History \(1\)/i }));
    await user.click(screen.getByRole("button", { name: "Retry" }));
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/video-edits/vedit-abc123/retry",
        expect.objectContaining({ method: "POST" })
      );
    });

    // Verify readable error formatting when backend returns an error payload
    fetchMock.mockImplementationOnce(async () =>
      new Response(
        JSON.stringify({ detail: "Gemini TTS quota exceeded while synthesizing Segment 3" }),
        { status: 429, headers: { "Content-Type": "application/json" } }
      )
    );
    await user.click(screen.getByRole("button", { name: "Retry" }));
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(
        "Gemini TTS quota exceeded while synthesizing Segment 3 (HTTP 429)"
      );
    });

    // Test + Script with Timestamps importer inside Edit Video workspace
    await user.click(screen.getByRole("button", { name: /\+ Script with Timestamps/i }));
    await user.click(screen.getByLabelText(/Replace Segments Using Text with Timestamps/i));
    await user.paste("[00:00 - 00:04] Custom scripted intro.");
    await user.click(screen.getByRole("button", { name: /Apply Timestamped Script/i }));
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/video-edits/vedit-abc123/segments",
        expect.objectContaining({ method: "PUT" })
      );
    });

    // Returning to upload form validates >500 MB videos immediately and displays timestamped script option
    await user.click(screen.getByRole("button", { name: /\+ Upload New Video/i }));
    expect(screen.getByLabelText(/Text with Timestamps for Audio Creation/i)).toBeInTheDocument();
    const bigFile = new File([new Uint8Array([0])], "huge_presentation.mp4", { type: "video/mp4" });
    Object.defineProperty(bigFile, "size", { value: 505 * 1024 * 1024 });
    const oversizedFileInput = screen.getByLabelText(/Video File/i);
    await user.upload(oversizedFileInput, bigFile);
    expect(screen.getByRole("alert")).toHaveTextContent(
      'Video file "huge_presentation.mp4" (505.0 MB) exceeds the 500 MB limit'
    );
  }, 15000);
});
