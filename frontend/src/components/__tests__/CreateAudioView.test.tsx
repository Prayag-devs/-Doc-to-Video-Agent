import type { ReactElement } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { CreateAudioView } from "../CreateAudioView";

function renderWithQuery(ui: ReactElement) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(<QueryClientProvider client={client}>{ui}</QueryClientProvider>);
}

describe("CreateAudioView", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("parses timestamped script into segments and creates synchronized audio downloads", async () => {
    const user = userEvent.setup();
    const job = {
      id: "aud-123abc",
      status: "completed",
      source_filename: "demo_voiceover.audio",
      media: { duration_ms: 9000, vcodec: "audio_only", has_audio: true, size_bytes: 0 },
      options: { tts_model: "gpt-4o-mini-tts", tts_voice: "marin", use_stub: true },
      original_segments: [],
      segments: [
        {
          id: "seg-1",
          index: 1,
          start_ms: 0,
          end_ms: 4000,
          raw_text: "Welcome to Optimo360.",
          edited_text: "Welcome to Optimo360.",
          words: [],
        },
        {
          id: "seg-2",
          index: 2,
          start_ms: 4000,
          end_ms: 9000,
          raw_text: "Click Save to continue.",
          edited_text: "Click Save to continue.",
          words: [],
        },
      ],
      timeline_issues: [],
      activity_log: [{ id: "a1", operation: "Completed synchronized audio export", detail: "", status: "completed", progress_pct: 100, timestamp: "2026-12-10T09:00:00Z" }],
      progress_pct: 100,
      current_operation: "Completed synchronized audio export",
      proposals: [],
      artifacts: [
        { name: "demo_voiceover.mp3", kind: "audio_mp3", path: "demo_voiceover.mp3", url: "/video-edits/aud-123abc/artifacts/demo_voiceover.mp3", size_bytes: 5000 },
        { name: "demo_voiceover.wav", kind: "extracted_audio", path: "demo_voiceover.wav", url: "/video-edits/aud-123abc/artifacts/demo_voiceover.wav", size_bytes: 15000 },
        { name: "subtitles.srt", kind: "subtitles_srt", path: "subtitles.srt", url: "/video-edits/aud-123abc/artifacts/subtitles.srt", size_bytes: 120 },
        { name: "transcript.json", kind: "transcript_json", path: "transcript.json", url: "/video-edits/aud-123abc/artifacts/transcript.json", size_bytes: 320 },
      ],
      created_at: "2026-12-10T09:00:00Z",
      updated_at: "2026-12-10T09:00:01Z",
    };

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/runs/voices") {
        return new Response(JSON.stringify({ default_model: "gemini-3.8-flash-tts", default_voice: "Kore", voices: [{ name: "Kore", gender: "Female" }] }), { status: 200, headers: { "Content-Type": "application/json" } });
      }
      if (url === "/video-edits/music") {
        return new Response(JSON.stringify([]), { status: 200, headers: { "Content-Type": "application/json" } });
      }
      if (url === "/video-edits") {
        return new Response(JSON.stringify([job]), { status: 200, headers: { "Content-Type": "application/json" } });
      }
      if (url === "/video-edits/audio-from-script" && init?.method === "POST") {
        return new Response(JSON.stringify(job), { status: 201, headers: { "Content-Type": "application/json" } });
      }
      if (url === "/video-edits/aud-123abc") {
        return new Response(JSON.stringify(job), { status: 200, headers: { "Content-Type": "application/json" } });
      }
      return new Response("Not Found", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    renderWithQuery(<CreateAudioView />);

    await user.clear(screen.getByLabelText("Audio Output Title"));
    await user.type(screen.getByLabelText("Audio Output Title"), "demo_voiceover");
    await user.click(screen.getByLabelText(/Paste Script with Timestamps/i));
    await user.paste(
      "[00:00 - 00:04] Welcome to Optimo360.\n00:04 -> 00:09 Click Save to continue."
    );
    await user.click(screen.getByRole("button", { name: /Parse Script into Segments/i }));

    expect(screen.getByDisplayValue("Welcome to Optimo360.")).toBeInTheDocument();
    expect(screen.getByDisplayValue("Click Save to continue.")).toBeInTheDocument();

    await user.selectOptions(screen.getByLabelText("TTS Model"), "gpt-4o-mini-tts");
    await user.click(screen.getByRole("button", { name: /Create Synchronized Audio/i }));

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/video-edits/audio-from-script",
        expect.objectContaining({ method: "POST" })
      );
      expect(screen.getByRole("link", { name: "Download Audio MP3" })).toBeInTheDocument();
      expect(screen.getByRole("link", { name: "Download Audio WAV" })).toBeInTheDocument();
      expect(screen.getByRole("link", { name: "Subtitles SRT" })).toBeInTheDocument();
      expect(screen.getByRole("link", { name: "Timestamps JSON" })).toBeInTheDocument();
    });
  });
});
