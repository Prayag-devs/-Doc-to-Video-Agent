import { useEffect, useState } from "react";
import type { SSEEventMessage, SSEEventType } from "../types";

const EVENT_TYPES: SSEEventType[] = [
  "run.status",
  "plan.ready",
  "plan.adapted",
  "app.discovered",
  "perf.metric",
  "chapter.completed",
  "step.started",
  "step.decision",
  "step.action",
  "step.verified",
  "step.failed",
  "handoff.required",
  "run.completed",
  "run.failed",
];

const BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "";

export interface UseRunEventsState {
  events: SSEEventMessage[];
  connected: boolean;
  latestScreenshot: string | null;
}

export function useRunEvents(runId: string | null, enabled: boolean): UseRunEventsState {
  const [events, setEvents] = useState<SSEEventMessage[]>([]);
  const [connected, setConnected] = useState(false);
  const [latestScreenshot, setLatestScreenshot] = useState<string | null>(null);

  useEffect(() => {
    if (!runId || !enabled || typeof EventSource === "undefined") {
      setConnected(false);
      return;
    }

    setEvents([]);
    const es = new EventSource(`${BASE}/runs/${encodeURIComponent(runId)}/events`);
    es.onopen = () => setConnected(true);
    es.onerror = () => setConnected(false);

    const handleEvent = (rawEvent: MessageEvent<string>) => {
      try {
        const parsed = JSON.parse(rawEvent.data) as SSEEventMessage;
        setEvents((prev) => [...prev, parsed]);
        const shot = parsed.data.screenshot_url ?? parsed.data.screenshot;
        if (typeof shot === "string" && shot.length > 0) {
          setLatestScreenshot(shot);
        }
        if (parsed.event === "run.completed" || parsed.event === "run.failed") {
          es.close();
          setConnected(false);
        }
      } catch {
        // ignore malformed chunk
      }
    };

    for (const evtName of EVENT_TYPES) {
      es.addEventListener(evtName, handleEvent as EventListener);
    }

    return () => {
      es.close();
      setConnected(false);
    };
  }, [runId, enabled]);

  return { events, connected, latestScreenshot };
}
