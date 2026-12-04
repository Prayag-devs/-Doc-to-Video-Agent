import { render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ResultView } from "../ResultView";
import type { RunDetail } from "../../types";

describe("ResultView", () => {
  it("renders separate narration audio player, download links, and timestamp table", async () => {
    const timestampsPayload = {
      total_clips: 1,
      total_duration_ms: 2150,
      events: [
        {
          step_id: 1,
          title: "Open Login",
          text: "Opening the Optimo360 portal.",
          start_ms: 0,
          end_ms: 950,
          duration_ms: 950,
          start_timecode: "00:00:00,000",
          end_timecode: "00:00:00,950",
        },
      ],
    };

    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify(timestampsPayload), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      )
    );

    const run: RunDetail = {
      id: "run-res-1",
      status: "completed",
      target_url: "http://127.0.0.1:8000",
      doc_filename: "walkthrough.md",
      options: {
        fps: 30,
        convert_mp4: true,
        use_stub: true,
        headless: true,
        decision_provider: "stub",
        auto_start: false,
        narrate: true,
      },
      plan: null,
      steps: [],
      artifacts: [
        {
          name: "take_0.mp4",
          kind: "video_mp4",
          path: "take_0.mp4",
          url: "/runs/run-res-1/artifacts/take_0.mp4",
          size_bytes: 20480,
        },
        {
          name: "take_0_narration.mp3",
          kind: "audio_mp3",
          path: "take_0_narration.mp3",
          url: "/runs/run-res-1/artifacts/take_0_narration.mp3",
          size_bytes: 4096,
        },
        {
          name: "take_0_timestamps.json",
          kind: "timestamps",
          path: "take_0_timestamps.json",
          url: "/runs/run-res-1/artifacts/take_0_timestamps.json",
          size_bytes: 512,
        },
        {
          name: "take_0_subtitles.srt",
          kind: "timestamps",
          path: "take_0_subtitles.srt",
          url: "/runs/run-res-1/artifacts/take_0_subtitles.srt",
          size_bytes: 256,
        },
      ],
      handoff: null,
      error: null,
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
    };

    render(<ResultView run={run} />);

    expect(screen.getByRole("link", { name: "Download MP4" })).toHaveAttribute(
      "href",
      "/runs/run-res-1/artifacts/take_0.mp4"
    );
    expect(screen.getByRole("link", { name: "Download Narration MP3" })).toHaveAttribute(
      "href",
      "/runs/run-res-1/artifacts/take_0_narration.mp3"
    );
    expect(screen.getByRole("link", { name: "Timestamps JSON" })).toHaveAttribute(
      "href",
      "/runs/run-res-1/artifacts/take_0_timestamps.json"
    );
    expect(screen.getByRole("link", { name: "Subtitles SRT" })).toHaveAttribute(
      "href",
      "/runs/run-res-1/artifacts/take_0_subtitles.srt"
    );
    expect(screen.getByLabelText("Separate narration audio player")).toBeInTheDocument();

    await waitFor(() =>
      expect(screen.getByText("Opening the Optimo360 portal.")).toBeInTheDocument()
    );
    expect(screen.getByText("00:00:00,950")).toBeInTheDocument();
  });
});
