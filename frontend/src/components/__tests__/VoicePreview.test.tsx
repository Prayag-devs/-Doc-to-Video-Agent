import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { NewRunForm } from "../NewRunForm";
import { PlanEditor } from "../PlanEditor";
import type { Plan } from "../../types";

const SAMPLE_PLAN: Plan = {
  id: "plan-v1",
  target_url: "http://127.0.0.1:8000",
  doc_title: "Voice Test",
  requires_auth: false,
  model_used: "stub",
  notes: null,
  ambiguities: [],
  steps: [
    {
      id: "step-1",
      order: 1,
      title: "Open Home",
      intent: "Navigate",
      target_description: "Home",
      action_hint: "goto",
      input_value: null,
      expected_outcome: "Loaded",
      critical: true,
      confirmed: true,
      chapter_title: "Open Home",
    },
  ],
};

describe("Voice preview playback & dynamic .env defaults", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("loads .env defaults and plays fetched Gemini voice sample (never beeps on errors)", async () => {
    const playMock = vi.fn().mockResolvedValue(undefined);
    const pauseMock = vi.fn();
    const audioSrcs: string[] = [];
    const fetchCalls: string[] = [];

    class MockAudio {
      src: string;
      currentTime = 0;
      play = playMock;
      pause = pauseMock;
      constructor(src: string) {
        this.src = src;
        audioSrcs.push(src);
      }
    }

    vi.stubGlobal("Audio", MockAudio);
    Object.defineProperty(URL, "createObjectURL", {
      configurable: true,
      writable: true,
      value: vi.fn(() => "blob:mock-wav"),
    });
    Object.defineProperty(URL, "revokeObjectURL", {
      configurable: true,
      writable: true,
      value: vi.fn(),
    });

    let failPreview = false;
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string) => {
        fetchCalls.push(String(url));
        if (String(url).includes("/runs/voices/preview")) {
          if (failPreview) {
            return Promise.resolve(
              new Response(
                JSON.stringify({ detail: "GEMINI_API_KEY is not configured in .env." }),
                { status: 400, headers: { "Content-Type": "application/json" } }
              )
            );
          }
          return Promise.resolve(
            new Response(new Blob([new Uint8Array([82, 73, 70, 70])], { type: "audio/wav" }), {
              status: 200,
              headers: { "Content-Type": "audio/wav" },
            })
          );
        }
        return Promise.resolve(
          new Response(
            JSON.stringify({
              default_model: "gemini-3.8-flash-lite-tts",
              default_voice: "Aoede",
              default_style: "concise walkthrough",
              voices: [
                { name: "Kore", gender: "Female", language_codes: ["en-US"] },
                { name: "Puck", gender: "Male", language_codes: ["en-US"] },
                { name: "Aoede", gender: "Female", language_codes: ["en-US"] },
              ],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          )
        );
      })
    );

    const user = userEvent.setup();
    render(<NewRunForm onCreated={vi.fn()} />);

    const voiceSelect = screen.getByLabelText("Audio Voice");
    await waitFor(() => expect(voiceSelect).toHaveValue("Aoede"));
    expect(screen.getByLabelText("TTS Model")).toHaveValue("gemini-3.8-flash-lite-tts");

    await user.selectOptions(voiceSelect, "Puck");
    await waitFor(() => expect(playMock).toHaveBeenCalledTimes(1));
    expect(fetchCalls.at(-1)).toContain("/runs/voices/preview?voice=Puck");
    expect(audioSrcs.at(-1)).toBe("blob:mock-wav");

    await user.click(screen.getByRole("button", { name: "Preview selected voice" }));
    await waitFor(() => expect(playMock).toHaveBeenCalledTimes(2));

    failPreview = true;
    await user.click(screen.getByRole("button", { name: "Preview selected voice" }));
    await waitFor(() =>
      expect(screen.getByText(/GEMINI_API_KEY is not configured in \.env/i)).toBeInTheDocument()
    );
    expect(playMock).toHaveBeenCalledTimes(2);

    failPreview = false;
    render(
      <PlanEditor
        runId="run-v1"
        plan={SAMPLE_PLAN}
        onPlanSaved={vi.fn()}
        onStarted={vi.fn()}
      />
    );

    const planVoiceSelect = screen.getByLabelText("Plan TTS Voice");
    await waitFor(() => expect(planVoiceSelect).toHaveValue("Aoede"));
    await user.selectOptions(planVoiceSelect, "Puck");
    await waitFor(() => expect(playMock).toHaveBeenCalledTimes(3));
  });
});
