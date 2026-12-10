export interface EditableTimestampRow {
  id: string;
  startText: string;
  endText: string;
  text: string;
}

export function formatTimecode(ms: number): string {
  const safe = Math.max(0, Math.round(ms));
  const totalSecs = Math.floor(safe / 1000);
  const mins = Math.floor(totalSecs / 60);
  const secs = totalSecs % 60;
  const remMs = safe % 1000;
  const base = `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  return remMs ? `${base}.${String(remMs).padStart(3, "0").replace(/0+$/, "")}` : base;
}

export function parseTimecodeToMs(token: string): number | null {
  const clean = token.trim().replace(",", ".");
  if (!clean) return null;
  if (/^\d+(?:\.\d+)?ms$/i.test(clean)) {
    return Math.max(0, Math.round(parseFloat(clean.slice(0, -2))));
  }
  if (/^\d+(?:\.\d+)?s$/i.test(clean)) {
    return Math.max(0, Math.round(parseFloat(clean.slice(0, -1)) * 1000));
  }
  if (clean.includes(":")) {
    const parts = clean.split(":").map((p) => Number(p));
    if (parts.some((n) => Number.isNaN(n) || n < 0)) return null;
    if (parts.length === 2) {
      const [mins = 0, secs = 0] = parts;
      return Math.max(0, Math.round((mins * 60 + secs) * 1000));
    }
    if (parts.length === 3) {
      const [hrs = 0, mins = 0, secs = 0] = parts;
      return Math.max(0, Math.round((hrs * 3600 + mins * 60 + secs) * 1000));
    }
    return null;
  }
  const num = Number(clean);
  if (Number.isNaN(num) || num < 0) return null;
  return Math.max(0, Math.round(num * 1000));
}

const TC_ATOM =
  "(?:\\d{1,2}:\\d{2}:\\d{2}(?:[.,]\\d{1,3})?|\\d{1,3}:\\d{2}(?:[.,]\\d{1,3})?|\\d+(?:\\.\\d+)?(?:ms|s)?)";
const RANGE_RE = new RegExp(
  `^\\s*[\\[\\(]?\\s*(${TC_ATOM})\\s*(?:-|–|—|to|-->|->)\\s*(${TC_ATOM})\\s*[\\]\\)]?\\s*[:\\-–—]?\\s*(.*)$`,
  "i"
);
const START_ONLY_RE = new RegExp(
  "^\\s*[\\[\\(]?\\s*(\\d{1,2}:\\d{2}(?::\\d{2})?(?:[.,]\\d{1,3})?|\\d+(?:\\.\\d+)?s)\\s*[\\]\\)]?\\s*[:\\-–—]?\\s+(.+)$",
  "i"
);

export function parseTimestampedLines(rawText: string): {
  rows: EditableTimestampRow[];
  error: string | null;
} {
  const lines = rawText.replace(/\r\n/g, "\n").split("\n");
  const pending: Array<{ startMs: number; endMs: number | null; text: string }> = [];

  for (let i = 0; i < lines.length; i += 1) {
    const line = (lines[i] ?? "").trim();
    if (!line) continue;
    const nextLineTrimmed = i + 1 < lines.length ? (lines[i + 1] ?? "").trim() : "";
    if (/^\d+$/.test(line) && nextLineTrimmed && RANGE_RE.test(nextLineTrimmed)) {
      continue;
    }
    const rMatch = line.match(RANGE_RE);
    if (rMatch) {
      const startMs = parseTimecodeToMs(rMatch[1] ?? "");
      const endMs = parseTimecodeToMs(rMatch[2] ?? "");
      let body = (rMatch[3] ?? "").trim();
      if (startMs === null || endMs === null) {
        return { rows: [], error: `Invalid timestamp range on line: ${line}` };
      }
      if (!body) {
        const extra: string[] = [];
        while (i + 1 < lines.length) {
          const nxt = (lines[i + 1] ?? "").trim();
          if (!nxt || RANGE_RE.test(nxt) || START_ONLY_RE.test(nxt)) break;
          extra.push(nxt);
          i += 1;
        }
        body = extra.join(" ").trim();
      }
      if (body) pending.push({ startMs, endMs, text: body });
      continue;
    }
    const sMatch = line.match(START_ONLY_RE);
    if (sMatch) {
      const startMs = parseTimecodeToMs(sMatch[1] ?? "");
      const body = (sMatch[2] ?? "").trim();
      if (startMs === null) {
        return { rows: [], error: `Invalid timestamp on line: ${line}` };
      }
      if (body) pending.push({ startMs, endMs: null, text: body });
      continue;
    }
    const prevItem = pending.at(-1);
    if (prevItem) {
      prevItem.text = `${prevItem.text} ${line}`.trim();
    } else {
      return {
        rows: [],
        error: `Could not parse timestamp on line "${line}". Use "[00:00 - 00:05] Text" or "00:00 Text".`,
      };
    }
  }

  if (pending.length === 0) {
    return { rows: [], error: "Paste at least one line with timestamps and text." };
  }

  const rows: EditableTimestampRow[] = [];
  for (let i = 0; i < pending.length; i += 1) {
    const cur = pending[i];
    if (!cur) continue;
    const nextItem = pending[i + 1];
    let resolvedEnd = cur.endMs;
    if (resolvedEnd === null) {
      if (nextItem && nextItem.startMs > cur.startMs) {
        resolvedEnd = nextItem.startMs;
      } else {
        const words = Math.max(1, cur.text.split(/\s+/).length);
        resolvedEnd = cur.startMs + Math.max(2500, words * 420);
      }
    }
    if (resolvedEnd <= cur.startMs) {
      return {
        rows: [],
        error: `End timestamp (${formatTimecode(resolvedEnd)}) must be after start (${formatTimecode(cur.startMs)}).`,
      };
    }
    rows.push({
      id: `row-${i + 1}-${cur.startMs}`,
      startText: formatTimecode(cur.startMs),
      endText: formatTimecode(resolvedEnd),
      text: cur.text,
    });
  }
  return { rows, error: null };
}
