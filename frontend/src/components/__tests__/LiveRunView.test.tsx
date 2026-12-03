import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LiveRunView } from "../LiveRunView";
import type { RunDetail } from "../../types";

class MockEventSource {
  static instances: MockEventSource[] = [];
  url: string;
  onopen: (() => void) | null = null;
  onerror: (() => void) | null = null;
  listeners: Record<string, Array<(ev: MessageEvent<string>) => void>> = {};
  close = vi.fn();

  constructor(url: string) {
    this.url = url;
    MockEventSource.instances.push(this);
  }

  addEventListener(type: string, cb: (ev: MessageEvent<string>) => void) {
    this.listeners[type] ??= [];
    this.listeners[type]!.push(cb);
  }

  emit(type: string, payload: unknown) {
    const ev = new MessageEvent<string>(type, { data: JSON.stringify(payload) });
    for (const cb of this.listeners[type] ?? []) {
      cb(ev);
    }
  }
}

const BASE_RUN: RunDetail = {
  id: "run-live-1",
  status: "exploring",
  target_url: "http://127.0.0.1:8000",
  doc_filename: "guide.md",
  options: {
    fps: 30,
    convert_mp4: false,
    use_stub: true,
    headless: true,
    decision_provider: "stub",
    auto_start: false,
  },
  plan: null,
  steps: [],
  artifacts: [],
  handoff: null,
  error: null,
  created_at: new Date().toISOString(),
  updated_at: new Date().toISOString(),
};

describe("LiveRunView", () => {
  afterEach(() => {
    MockEventSource.instances = [];
    vi.unstubAllGlobals();
  });

  it("renders SSE timeline, confidence badge, screenshot, and handles handoff resume & cancel", async () => {
    const user = userEvent.setup();
    vi.stubGlobal("EventSource", MockEventSource);
    const fetchMock = vi.fn().mockImplementation(() =>
      Promise.resolve(
        new Response(JSON.stringify(BASE_RUN), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      )
    );
    vi.stubGlobal("fetch", fetchMock);

    const onRefresh = vi.fn();
    render(<LiveRunView run={BASE_RUN} onRefresh={onRefresh} onViewResults={vi.fn()} />);

    const es = MockEventSource.instances[0]!;
    expect(es.url).toContain("/runs/run-live-1/events");

    act(() => {
      es.onopen?.();
      es.emit("step.decision", {
        event: "step.decision",
        run_id: "run-live-1",
        step_id: "step-1",
        data: { confidence: 0.91, phase: "explore" },
        timestamp: new Date().toISOString(),
      });
      es.emit("step.verified", {
        event: "step.verified",
        run_id: "run-live-1",
        step_id: "step-1",
        data: {
          score: 0.96,
          screenshot_url: "/runs/run-live-1/artifacts/screenshots/step-1.png",
        },
        timestamp: new Date().toISOString(),
      });
      es.emit("handoff.required", {
        event: "handoff.required",
        run_id: "run-live-1",
        step_id: "step-2",
        data: { reason: "CAPTCHA challenge detected" },
        timestamp: new Date().toISOString(),
      });
    });

    expect(screen.getByText("91%")).toBeInTheDocument();
    expect(screen.getByText("96%")).toBeInTheDocument();
    expect(screen.getByAltText("Latest execution frame")).toHaveAttribute(
      "src",
      "/runs/run-live-1/artifacts/screenshots/step-1.png"
    );
    const banner = screen.getByRole("region", { name: "Handoff required" });
    expect(within(banner).getByText("CAPTCHA challenge detected")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Resume Run" }));
    await waitFor(() =>
      expect(fetchMock).toHaveBeenCalledWith(
        "/runs/run-live-1/resume",
        expect.objectContaining({ method: "POST" })
      )
    );

    await user.click(screen.getByRole("button", { name: "Cancel Run" }));
    await waitFor(() =>
      expect(fetchMock).toHaveBeenCalledWith(
        "/runs/run-live-1/cancel",
        expect.objectContaining({ method: "POST" })
      )
    );
    await waitFor(() => expect(onRefresh).toHaveBeenCalledTimes(2));
  });
});
