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

    await user.selectOptions(screen.getByLabelText("Step 1 input mode"), "fill_at_once");

    const confirmedCheckboxes = screen.getAllByLabelText("Confirmed");
    await user.click(confirmedCheckboxes[1]!);

    await user.click(screen.getByRole("button", { name: "Start Run" }));

    await waitFor(() => expect(onPlanSaved).toHaveBeenCalled());
    await waitFor(() => expect(onStarted).toHaveBeenCalled());

    const putCall = fetchMock.mock.calls.find((c) => String(c[0]).endsWith("/plan"));
    expect(putCall).toBeDefined();
    const putBody = JSON.parse(String((putCall?.[1] as RequestInit).body)) as {
      steps: Array<{ target_description: string; confirmed: boolean; input_mode?: string }>;
    };
    expect(putBody.steps[0]?.target_description).toBe("Organization Name");
    expect(putBody.steps[0]?.input_mode).toBe("fill_at_once");
    expect(putBody.steps[1]?.confirmed).toBe(true);
  });

  it("routes Go to Step on warnings, offers agent test data notification, and refines plan via Prompt Agent", async () => {
    const user = userEvent.setup();
    const missingPlan: Plan = {
      id: "plan-missing",
      target_url: "http://127.0.0.1:8000/customer",
      doc_title: "Customer Walkthrough",
      requires_auth: false,
      model_used: "gpt-6-luna",
      notes: "Draft",
      missing_data_step_ids: ["step-2"],
      test_data_applied: false,
      ambiguities: [
        {
          step_id: "enter-contact-name",
          severity: "warning",
          kind: "missing_data",
          message: "The guide provides no contact person details.",
          suggestion: "Supply contact details.",
        },
      ],
      steps: [
        {
          id: "step-1",
          order: 1,
          title: "Open Masters",
          intent: "Click Masters link",
          target_description: "Masters",
          action_hint: "click",
          input_value: null,
          expected_outcome: "Masters opened",
          critical: true,
          confirmed: true,
          chapter_title: "Open Masters",
        },
        {
          id: "step-2",
          order: 2,
          title: "Enter Contact Name",
          intent: "Fill contact person name",
          target_description: "Contact Name",
          action_hint: "fill",
          input_value: null,
          expected_outcome: "Contact filled",
          critical: true,
          confirmed: false,
          chapter_title: "Enter Contact Name",
        },
      ],
    };

    const updatedWithTestData: Plan = {
      ...missingPlan,
      test_data_applied: true,
      missing_data_step_ids: [],
      ambiguities: [],
      steps: [
        missingPlan.steps[0]!,
        { ...missingPlan.steps[1]!, input_value: "Alex Morgan", confirmed: true },
      ],
    };

    const updatedWithPrompt: Plan = {
      ...updatedWithTestData,
      steps: [
        updatedWithTestData.steps[0]!,
        { ...updatedWithTestData.steps[1]!, input_value: "Priya Test", input_mode: "fill_at_once" },
      ],
    };

    const fetchMock = vi.fn().mockImplementation((url: string, init?: RequestInit) => {
      if (url.endsWith("/prompt")) {
        const parsed = JSON.parse(String(init?.body ?? "{}")) as {
          prompt?: string;
          use_agent_test_data?: boolean;
        };
        const payload = parsed.use_agent_test_data ? updatedWithTestData : updatedWithPrompt;
        return Promise.resolve(
          new Response(JSON.stringify(payload), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }
      return Promise.resolve(
        new Response(JSON.stringify(missingPlan), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
    });
    vi.stubGlobal("fetch", fetchMock);

    const onPlanSaved = vi.fn();
    render(
      <PlanEditor
        runId="run-missing"
        plan={missingPlan}
        options={{
          fps: 30,
          convert_mp4: false,
          use_stub: true,
          headless: true,
          decision_provider: "stub",
          auto_start: false,
          test_environment: true,
        }}
        onPlanSaved={onPlanSaved}
        onStarted={vi.fn()}
      />
    );

    // Go to Step resolves alias ID [enter-contact-name] to Step #2 and highlights it
    await user.click(screen.getByRole("button", { name: /Go to Step #2/i }));
    const step2Card = document.getElementById("plan-step-step-2");
    expect(step2Card).toHaveAttribute("data-highlighted", "true");

    // Notification offers agent test data when user omitted details in test environment
    const notice = screen.getByRole("status", { name: "Test data notification" });
    expect(notice).toHaveTextContent(/haven't provided the details/i);
    await user.click(screen.getByRole("button", { name: /Use Agent Test Data/i }));

    await waitFor(() => expect(screen.getByLabelText("Step 2 input")).toHaveValue("Alex Morgan"));

    // Prompt Agent refines plan steps
    const promptInput = screen.getByLabelText("Agent prompt");
    await user.type(promptInput, "Set contact name to Priya Test at once");
    await user.click(screen.getByRole("button", { name: "Apply Prompt" }));

    await waitFor(() => expect(screen.getByLabelText("Step 2 input")).toHaveValue("Priya Test"));
    expect(onPlanSaved).toHaveBeenCalledTimes(2);
  });

  it("resolves blocking issues with AI, scans again, and reports clean or remaining warnings", async () => {
    const user = userEvent.setup();
    const blockingPlan: Plan = {
      id: "plan-block",
      target_url: "http://127.0.0.1:8000/customers",
      doc_title: "Customer Onboarding",
      requires_auth: false,
      model_used: "gpt-6.2-sol",
      notes: "Draft with blocker",
      ambiguities: [
        {
          step_id: "step-1",
          severity: "blocking",
          kind: "missing_data",
          message: "Step 1 target description 'button' is ambiguous.",
          suggestion: "Clarify or click Resolve with AI.",
        },
      ],
      steps: [
        {
          id: "step-1",
          order: 1,
          title: "Open Add Customer",
          intent: "Open form",
          target_description: "button",
          action_hint: "click",
          input_value: null,
          expected_outcome: "Form visible",
          critical: true,
          confirmed: false,
          chapter_title: "Open Add Customer",
        },
      ],
    };

    const resolvedCleanPlan: Plan = {
      ...blockingPlan,
      ambiguities: [],
      missing_data_step_ids: [],
      steps: [
        {
          ...blockingPlan.steps[0]!,
          target_description: "Add Customer",
          confirmed: true,
        },
      ],
    };

    const remainingWarningPlan: Plan = {
      ...blockingPlan,
      ambiguities: [
        {
          step_id: "step-1",
          severity: "warning",
          kind: "ambiguous_target",
          message: "Confirm exact button label before recording.",
          suggestion: "Check label",
        },
      ],
    };

    let scanAttempt = 0;
    const fetchMock = vi.fn().mockImplementation((url: string) => {
      if (url.endsWith("/resolve")) {
        return Promise.resolve(
          new Response(JSON.stringify(resolvedCleanPlan), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        );
      }
      if (url.endsWith("/scan")) {
        scanAttempt += 1;
        if (scanAttempt === 1) {
          return Promise.resolve(
            new Response(
              JSON.stringify({
                plan: remainingWarningPlan,
                blocking_count: 0,
                warning_count: 1,
                missing_data_count: 0,
                has_issues: true,
                message: "Scan found 1 warning(s).",
              }),
              { status: 200, headers: { "Content-Type": "application/json" } }
            )
          );
        }
        return Promise.resolve(
          new Response(
            JSON.stringify({
              plan: resolvedCleanPlan,
              blocking_count: 0,
              warning_count: 0,
              missing_data_count: 0,
              has_issues: false,
              message: "There are no warnings — plan scan passed cleanly.",
            }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          )
        );
      }
      return Promise.resolve(new Response(JSON.stringify(blockingPlan), { status: 200 }));
    });
    vi.stubGlobal("fetch", fetchMock);

    const onPlanSaved = vi.fn();
    render(
      <PlanEditor
        runId="run-block"
        plan={blockingPlan}
        onPlanSaved={onPlanSaved}
        onStarted={vi.fn()}
      />
    );

    // Clicking Resolve with AI inside the blocking section resolves then rescans
    await user.click(screen.getByRole("button", { name: /Resolve blocking issue with AI/i }));
    await waitFor(() =>
      expect(screen.getByRole("status", { name: "Plan scan result" })).toHaveTextContent(
        /Scan found 1 warning\(s\)/i
      )
    );
    expect(fetchMock.mock.calls.some((c) => String(c[0]).endsWith("/resolve"))).toBe(true);
    expect(fetchMock.mock.calls.some((c) => String(c[0]).endsWith("/scan"))).toBe(true);

    // Second Resolve with AI passes rescan cleanly with no warnings message
    await user.click(screen.getByRole("button", { name: /^Resolve with AI$/i }));
    await waitFor(() =>
      expect(screen.getByRole("status", { name: "Plan scan result" })).toHaveTextContent(
        /There are no warnings/i
      )
    );
  });
});
