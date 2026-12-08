import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "../../App";
import type { RunDetail } from "../../types";

const FAILED_RUN: RunDetail = {
  id: "run-failed-1",
  status: "failed",
  target_url: "http://127.0.0.1:8000",
  doc_filename: "guide.md",
  options: {
    fps: 30,
    convert_mp4: true,
    use_stub: false,
    headless: true,
    decision_provider: "jev",
    auto_start: false,
    narrate: true,
    tts_model: "gemini-3.8-flash-tts",
    tts_voice: "Kore",
  },
  plan: {
    id: "plan-1",
    target_url: "http://127.0.0.1:8000",
    doc_title: "Failed Walkthrough",
    requires_auth: false,
    workflow_scope: "single_flow",
    steps: [],
    ambiguities: [],
    notes: null,
    model_used: "gpt-6.2-astra",
  },
  steps: [],
  artifacts: [],
  handoff: null,
  model_info: {
    planner_model: "gpt-6.2-astra",
    complex_planner_model: "gpt-6.2-astra",
    decision_provider: "jev",
    decision_model: "jev-1.14.0",
    fallback_model: "gpt-6.1-terra",
    tts_model: "gemini-3.8-flash-tts",
    tts_voice: "Kore",
  },
  error: "Run duration budget exceeded",
  created_at: new Date().toISOString(),
  updated_at: new Date().toISOString(),
};

describe("Recent Run Status Retry & View Model", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("displays model details via View Model and retries a failed run safely", async () => {
    vi.stubGlobal(
      "EventSource",
      class {
        onopen: (() => void) | null = null;
        onerror: (() => void) | null = null;
        addEventListener() {}
        close() {}
      }
    );
    let retried = false;
    const fetchMock = vi.fn().mockImplementation((url: string, init?: RequestInit) => {
      const target = String(url);
      if (target.endsWith("/retry") && init?.method === "POST") {
        retried = true;
        return Promise.resolve(
          new Response(JSON.stringify({ ...FAILED_RUN, status: "exploring", error: null }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }
      if (target === "/runs") {
        return Promise.resolve(
          new Response(
            JSON.stringify([{ ...FAILED_RUN, status: retried ? "exploring" : "failed" }]),
            { status: 200, headers: { "Content-Type": "application/json" } }
          )
        );
      }
      return Promise.resolve(
        new Response(
          JSON.stringify({ ...FAILED_RUN, status: retried ? "exploring" : "failed" }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        )
      );
    });
    vi.stubGlobal("fetch", fetchMock);

    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });

    const user = userEvent.setup();
    render(
      <QueryClientProvider client={queryClient}>
        <App />
      </QueryClientProvider>
    );

    const viewModelBtn = await screen.findByRole("button", { name: "View Model" });
    await user.click(viewModelBtn);

    const modelRegion = screen.getByRole("region", { name: "Run model details" });
    expect(within(modelRegion).getAllByText("gpt-6.2-astra").length).toBeGreaterThanOrEqual(1);
    expect(within(modelRegion).getByText("jev (jev-1.14.0)")).toBeInTheDocument();
    expect(within(modelRegion).getByText("gemini-3.8-flash-tts (Kore)")).toBeInTheDocument();

    const retryBtn = screen.getByRole("button", { name: "Retry" });
    await user.click(retryBtn);

    await waitFor(() =>
      expect(fetchMock).toHaveBeenCalledWith(
        "/runs/run-failed-1/retry",
        expect.objectContaining({ method: "POST" })
      )
    );
    await waitFor(() => expect(screen.queryByRole("button", { name: "Retry" })).not.toBeInTheDocument());
  });
});
