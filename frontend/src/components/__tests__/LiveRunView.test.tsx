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
      es.emit("perf.metric", {
        event: "perf.metric",
        run_id: "run-live-1",
        step_id: "step-1",
        data: { performance_tier: "slow", dom_settled_ms: 1820 },
        timestamp: new Date().toISOString(),
      });
      es.emit("chapter.completed", {
        event: "chapter.completed",
        run_id: "run-live-1",
        step_id: null,
        data: { segment: 1, total_segments: 3, chapter_title: "Dashboard" },
        timestamp: new Date().toISOString(),
      });
      es.emit("plan.adapted", {
        event: "plan.adapted",
        run_id: "run-live-1",
        step_id: "step-2",
        data: { replan_count: 1, reason: "Button renamed" },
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
    expect(screen.getByText(/Perf: slow \(1820ms\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Chapters: 1\/3/i)).toBeInTheDocument();
    expect(screen.getByText(/Adapted Plans: 1/i)).toBeInTheDocument();

    const progressRegion = screen.getByRole("region", { name: "Video creation progress" });
    expect(within(progressRegion).getByRole("progressbar")).toBeInTheDocument();
    expect(within(progressRegion).getByText(/Latest Completed Step/i)).toBeInTheDocument();

    act(() => {
      es.emit("step.failed", {
        event: "step.failed",
        run_id: "run-live-1",
        step_id: "sb-20",
        data: {
          phase: "replay",
          title: "Link the Supplier",
          error: 'Locator.click: Timeout 10000ms exceeded.\nCall log:\n  - waiting for get_by_role("dialog", name="Add Customer")',
        },
        timestamp: new Date().toISOString(),
      });
    });

    const errorsRegion = screen.getByRole("region", { name: "Errors" });
    expect(within(errorsRegion).getByText(/sb-20/i)).toBeInTheDocument();
    expect(within(errorsRegion).getByText(/Timeout 10000ms exceeded/i)).toBeInTheDocument();

    const gotoErrBtn = within(errorsRegion).getByRole("button", { name: /Go to Step/i });
    await user.click(gotoErrBtn);
    expect(document.querySelector('[data-step-id="sb-20"]')).toHaveAttribute("data-highlighted", "true");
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

  it("supports Pause Run while active and Resume Run when paused", async () => {
    const user = userEvent.setup();
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ id: "run-pause-1", status: "paused" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    );
    vi.stubGlobal("fetch", fetchMock);
    const onRefresh = vi.fn();

    const { rerender } = render(
      <LiveRunView
        run={{
          id: "run-pause-1",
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
        }}
        onRefresh={onRefresh}
        onViewResults={vi.fn()}
      />
    );

    await user.click(screen.getByRole("button", { name: "Pause Run" }));
    await waitFor(() =>
      expect(fetchMock).toHaveBeenCalledWith(
        "/runs/run-pause-1/pause",
        expect.objectContaining({ method: "POST" })
      )
    );

    rerender(
      <LiveRunView
        run={{
          id: "run-pause-1",
          status: "paused",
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
        }}
        onRefresh={onRefresh}
        onViewResults={vi.fn()}
      />
    );

    await user.click(screen.getByRole("button", { name: "Resume Run" }));
    await waitFor(() =>
      expect(fetchMock).toHaveBeenCalledWith(
        "/runs/run-pause-1/resume",
        expect.objectContaining({ method: "POST" })
      )
    );
  });

  it("displays readable error details and sends input/note when retrying from Human Handoff", async () => {
    const user = userEvent.setup();
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ id: "run-h-1", status: "exploring" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    );
    vi.stubGlobal("fetch", fetchMock);

    render(
      <LiveRunView
        run={{
          ...BASE_RUN,
          id: "run-h-1",
          status: "waiting_handoff",
          handoff: {
            reason: "Missing credential in Credentials Vault: org_key\nWaiting for step-2",
            step_id: "step-2",
            step_title: "Enter Organization Key",
            action_hint: "fill",
            expected_input: "{{secret:org_key}}",
            secret_key: "org_key",
            current_url: "http://127.0.0.1:8000/settings",
            screenshot_url: null,
            instructions: "Provide missing input below and retry.",
          },
        }}
        onRefresh={vi.fn()}
        onViewResults={vi.fn()}
      />
    );

    const banner = screen.getByRole("region", { name: "Handoff required" });
    expect(within(banner).getByText("Enter Organization Key")).toBeInTheDocument();
    expect(within(banner).getByText(/Missing credential in Credentials Vault: org_key/i)).toBeInTheDocument();
    expect(within(banner).getByText(/What's Missing \/ App Validation/i)).toBeInTheDocument();
    expect(within(banner).getByText(/Troubleshooting:/i)).toBeInTheDocument();
    expect(within(banner).getByText(/http:\/\/127\.0\.0\.1:8000\/settings/)).toBeInTheDocument();

    const valueInput = within(banner).getByLabelText(/Credential \/ Input for org_key/i);
    const noteInput = within(banner).getByLabelText(/Instruction \/ Prompt for Agent/i);
    await user.type(valueInput, "SecretVal123");
    await user.type(noteInput, "Use Company Key textbox");

    await user.click(within(banner).getByRole("button", { name: "Apply Input & Retry Step" }));
    await waitFor(() =>
      expect(fetchMock).toHaveBeenCalledWith(
        "/runs/run-h-1/resume",
        expect.objectContaining({
          method: "POST",
          body: JSON.stringify({
            confirm_step_ids: [],
            updated_credentials: { org_key: "SecretVal123" },
            updated_input_value: "SecretVal123",
            note: "Use Company Key textbox",
            resolve_with_ai: false,
          }),
        })
      )
    );

    await user.click(within(banner).getByRole("button", { name: "Resolve with AI" }));
    await waitFor(() =>
      expect(fetchMock).toHaveBeenCalledWith(
        "/runs/run-h-1/resume",
        expect.objectContaining({
          method: "POST",
          body: JSON.stringify({
            confirm_step_ids: [],
            updated_credentials: {},
            updated_input_value: null,
            note: null,
            resolve_with_ai: true,
          }),
        })
      )
    );
  });

  it("hides input box for click/assert handoffs and displays readable verify summary", async () => {
    render(
      <LiveRunView
        run={{
          ...BASE_RUN,
          id: "run-h-assert",
          status: "waiting_handoff",
          handoff: {
            reason:
              'Verification failed for "Select the Supplier" — expected: Supplier selected at https://example.test/customers (score=0.02)',
            step_id: "adapt-3-1",
            step_title: "Select the Supplier",
            action_hint: "assert",
            expected_input: null,
            secret_key: null,
            current_url: "https://example.test/customers",
            screenshot_url: null,
            instructions: "No typed value is needed for this step.",
          },
        }}
        onRefresh={vi.fn()}
        onViewResults={vi.fn()}
      />
    );

    const banner = screen.getByRole("region", { name: "Handoff required" });
    expect(within(banner).getByText('Expected "Supplier selected" for "Select the Supplier"')).toBeInTheDocument();
    expect(within(banner).queryByLabelText(/Input \/ Value for This Step/i)).not.toBeInTheDocument();
    expect(within(banner).getByLabelText(/Instruction \/ Prompt for Agent/i)).toBeInTheDocument();
    expect(within(banner).getByRole("button", { name: "Resolve with AI" })).toBeInTheDocument();
  });
});
