import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { PlanEditor } from "../PlanEditor";
import type { Plan } from "../../types";

const SAMPLE_PLAN: Plan = {
  id: "plan-1",
  target_url: "http://127.0.0.1:8000/settings",
  doc_title: "Settings Walkthrough",
  requires_auth: false,
  model_used: "stub-planner-1",
  notes: "Initial draft",
  ambiguities: [
    {
      step_id: "step-2",
      severity: "blocking",
      message: "Step 2 (Delete Workspace) appears irreversible; confirmation required.",
      suggestion: "Mark confirmed before starting.",
    },
  ],
  steps: [
    {
      id: "step-1",
      order: 1,
      title: "Enter Name",
      intent: "Fill Display Name",
      target_description: "Display Name",
      action_hint: "fill",
      input_value: "Acme Labs",
      expected_outcome: "Display Name populated",
      critical: true,
      confirmed: true,
      chapter_title: "Enter Name",
    },
    {
      id: "step-2",
      order: 2,
      title: "Delete Workspace",
      intent: "Click Delete Workspace",
      target_description: "Delete Workspace",
      action_hint: "click",
      input_value: null,
      expected_outcome: "Workspace removed",
      critical: true,
      confirmed: false,
      chapter_title: "Delete Workspace",
    },
  ],
};

describe("PlanEditor", () => {
  it("renders ambiguity warnings, edits steps, saves plan, and starts run", async () => {
    const user = userEvent.setup();
    const fetchMock = vi.fn().mockImplementation((url: string) => {
      if (url.endsWith("/plan")) {
        return Promise.resolve(
          new Response(JSON.stringify(SAMPLE_PLAN), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }
      return Promise.resolve(
        new Response(
          JSON.stringify({
            id: "run-1",
            status: "exploring",
            target_url: SAMPLE_PLAN.target_url,
            doc_filename: "guide.md",
            options: { fps: 30, convert_mp4: false, use_stub: true, headless: true, decision_provider: "stub", auto_start: false },
            plan: SAMPLE_PLAN,
            steps: [],
            artifacts: [],
            handoff: null,
            error: null,
            created_at: new Date().toISOString(),
            updated_at: new Date().toISOString(),
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        )
      );
    });
    vi.stubGlobal("fetch", fetchMock);

    const onPlanSaved = vi.fn();
    const onStarted = vi.fn();

    render(
      <PlanEditor
        runId="run-1"
        plan={SAMPLE_PLAN}
        onPlanSaved={onPlanSaved}
        onStarted={onStarted}
      />
    );

    expect(screen.getByText(/appears irreversible/i)).toBeInTheDocument();
    expect(screen.getByLabelText("Step 1 target")).toHaveValue("Display Name");

    const targetInput = screen.getByLabelText("Step 1 target");
    await user.clear(targetInput);
    await user.type(targetInput, "Organization Name");

    const confirmedCheckboxes = screen.getAllByLabelText("Confirmed");
    await user.click(confirmedCheckboxes[1]!);

    await user.click(screen.getByRole("button", { name: "Start Run" }));

    await waitFor(() => expect(onPlanSaved).toHaveBeenCalled());
    await waitFor(() => expect(onStarted).toHaveBeenCalled());

    const putCall = fetchMock.mock.calls.find((c) => String(c[0]).endsWith("/plan"));
    expect(putCall).toBeDefined();
    const putBody = JSON.parse(String((putCall?.[1] as RequestInit).body)) as {
      steps: Array<{ target_description: string; confirmed: boolean }>;
    };
    expect(putBody.steps[0]?.target_description).toBe("Organization Name");
    expect(putBody.steps[1]?.confirmed).toBe(true);
  });
});
