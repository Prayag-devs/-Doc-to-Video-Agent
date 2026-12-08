import { useEffect, useState } from "react";
import { artifactUrl, fetchNarrationTimestamps } from "../api/client";
import type { NarrationTimestampsPayload, RunDetail } from "../types";

interface ResultViewProps {
  run: RunDetail;
}

function formatMsTimecode(ms: number): string {
  const secs = Math.floor(ms / 1000);
  const mins = Math.floor(secs / 60);
  const hrs = Math.floor(mins / 60);
  const pad2 = (n: number) => String(n).padStart(2, "0");
  const pad3 = (n: number) => String(n).padStart(3, "0");
  return `${pad2(hrs)}:${pad2(mins % 60)}:${pad2(secs % 60)},${pad3(ms % 1000)}`;
}

export function ResultView({ run }: ResultViewProps) {
  const mp4 = run.artifacts.find((a) => a.kind === "video_mp4");
  const webm = run.artifacts.find((a) => a.kind === "video_webm");
  const primaryVideo = mp4 ?? webm;
  const audioMp3 = run.artifacts.find((a) => a.kind === "audio_mp3");
  const timestampsJson = run.artifacts.find(
    (a) => a.kind === "timestamps" && a.name.toLowerCase().endsWith(".json")
  );
  const subtitlesSrt = run.artifacts.find(
    (a) => a.kind === "timestamps" && a.name.toLowerCase().endsWith(".srt")
  );
  const screenshots = run.artifacts.filter((a) => a.kind === "screenshot");
  const report = run.artifacts.find((a) => a.kind === "report");
  const storyboard = run.artifacts.find((a) => a.kind === "storyboard");

  const [timestamps, setTimestamps] = useState<NarrationTimestampsPayload | null>(null);

  useEffect(() => {
    if (!timestampsJson) {
      setTimestamps(null);
      return;
    }
    let cancelled = false;
    void fetchNarrationTimestamps(timestampsJson.url)
      .then((payload) => {
        if (!cancelled) setTimestamps(payload);
      })
      .catch(() => {
        if (!cancelled) setTimestamps(null);
      });
    return () => {
      cancelled = true;
    };
  }, [timestampsJson?.url]);

  return (
    <div className="space-y-6">
      <div className="space-y-4 border border-slate-200 bg-white p-4 sm:p-6 dark:border-[#122030] dark:bg-[#060d15]">
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-200 pb-4 dark:border-[#122030]">
          <div>
            <span className="font-mono text-[11px] uppercase tracking-wider text-amber-700 dark:text-[#eab354]">
              Recorded Output
            </span>
            <h2 className="mt-1 font-serif text-xl font-normal text-slate-900 dark:text-slate-100">
              {run.plan?.doc_title ?? run.doc_filename}
            </h2>
            <p className="mt-1 font-mono text-xs text-slate-500 dark:text-slate-400">
              Run <span className="text-slate-900 dark:text-slate-200">{run.id}</span> &middot; Status:{" "}
              <span className="text-emerald-700 dark:text-emerald-400">{run.status}</span>
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {webm && (
              <a
                href={artifactUrl(webm.url)}
                download={webm.name}
                className="inline-flex h-9 items-center border border-slate-300 bg-white px-3.5 font-mono text-[11px] font-medium uppercase tracking-wider text-slate-800 transition hover:border-amber-600 dark:border-[#1b2f44] dark:bg-[#050b12] dark:text-slate-200 dark:hover:border-[#eab354]"
              >
                Download WebM
              </a>
            )}
            {mp4 && (
              <a
                href={artifactUrl(mp4.url)}
                download={mp4.name}
                className="inline-flex h-9 items-center bg-[#eab354] px-3.5 font-mono text-[11px] font-bold uppercase tracking-wider text-[#081018] transition hover:bg-[#f2be66]"
              >
                Download MP4
              </a>
            )}
            {audioMp3 && (
              <a
                href={artifactUrl(audioMp3.url)}
                download={audioMp3.name}
                className="inline-flex h-9 items-center bg-emerald-600 px-3.5 font-mono text-[11px] font-bold uppercase tracking-wider text-white transition hover:bg-emerald-700"
              >
                Download Narration MP3
              </a>
            )}
            {timestampsJson && (
              <a
                href={artifactUrl(timestampsJson.url)}
                download={timestampsJson.name}
                className="inline-flex h-9 items-center border border-slate-300 bg-white px-3.5 font-mono text-[11px] font-medium uppercase tracking-wider text-slate-800 transition hover:border-amber-600 dark:border-[#1b2f44] dark:bg-[#050b12] dark:text-slate-200 dark:hover:border-[#eab354]"
              >
                Timestamps JSON
              </a>
            )}
            {subtitlesSrt && (
              <a
                href={artifactUrl(subtitlesSrt.url)}
                download={subtitlesSrt.name}
                className="inline-flex h-9 items-center border border-slate-300 bg-white px-3.5 font-mono text-[11px] font-medium uppercase tracking-wider text-slate-800 transition hover:border-amber-600 dark:border-[#1b2f44] dark:bg-[#050b12] dark:text-slate-200 dark:hover:border-[#eab354]"
              >
                Subtitles SRT
              </a>
            )}
            {storyboard && (
              <a
                href={artifactUrl(storyboard.url)}
                download={storyboard.name}
                className="inline-flex h-9 items-center border border-slate-300 bg-white px-3.5 font-mono text-[11px] font-medium uppercase tracking-wider text-slate-600 transition hover:border-amber-600 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-300 dark:hover:border-[#eab354]"
              >
                Storyboard JSON
              </a>
            )}
            {report && (
              <a
                href={artifactUrl(report.url)}
                download={report.name}
                className="inline-flex h-9 items-center border border-slate-300 bg-white px-3.5 font-mono text-[11px] font-medium uppercase tracking-wider text-slate-600 transition hover:border-amber-600 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-300 dark:hover:border-[#eab354]"
              >
                Step Report JSON
              </a>
            )}
          </div>
        </div>

        {primaryVideo ? (
          <video
            controls
            src={artifactUrl(primaryVideo.url)}
            className="aspect-video max-h-[540px] w-full border border-slate-200 bg-black dark:border-[#122030]"
          />
        ) : (
          <div className="border border-dashed border-slate-300 bg-slate-50 p-8 text-center font-mono text-xs text-slate-500 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-400">
            No video artifact was produced for this run.
          </div>
        )}
      </div>

      {(audioMp3 || timestampsJson || subtitlesSrt) && (
        <div className="space-y-4 border border-slate-200 bg-white p-4 sm:p-6 dark:border-[#122030] dark:bg-[#060d15]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="font-serif text-base font-normal text-slate-900 dark:text-[#eab354]">
                Separate Narration Audio &amp; Timestamps
              </h3>
              <p className="mt-1 font-mono text-xs text-slate-500 dark:text-slate-400">
                Voiceover is muxed into the MP4 video and available separately with synced timestamps.
              </p>
            </div>
            {timestamps && (
              <span className="border border-slate-300 bg-slate-50 px-3 py-1 font-mono text-xs tabular-nums text-slate-700 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-300">
                Timeline: {(timestamps.total_duration_ms / 1000).toFixed(2)}s
              </span>
            )}
          </div>

          {audioMp3 && (
            <audio
              aria-label="Separate narration audio player"
              controls
              src={artifactUrl(audioMp3.url)}
              className="w-full"
            />
          )}

          {timestamps && timestamps.events.length > 0 && (
            <div className="overflow-x-auto border border-slate-200 bg-white dark:border-[#122030] dark:bg-[#050b12]">
              <table className="w-full text-left text-xs text-slate-700 dark:text-slate-300">
                <thead className="border-b border-slate-200 bg-slate-50 font-mono text-[11px] uppercase tracking-wider text-slate-500 dark:border-[#122030] dark:bg-[#08121d] dark:text-slate-400">
                  <tr>
                    <th className="px-3.5 py-2.5 font-medium">Step</th>
                    <th className="px-3.5 py-2.5 font-medium">Start</th>
                    <th className="px-3.5 py-2.5 font-medium">End</th>
                    <th className="px-3.5 py-2.5 font-medium">Duration</th>
                    <th className="px-3.5 py-2.5 font-medium">Transcript</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 dark:divide-[#122030]">
                  {timestamps.events.map((item) => (
                    <tr key={`${item.step_id}-${item.start_ms}`}>
                      <td className="px-3.5 py-2.5 font-mono font-medium text-amber-800 dark:text-[#eab354]">
                        #{item.step_id} {item.title}
                      </td>
                      <td className="px-3.5 py-2.5 font-mono tabular-nums">
                        {item.start_timecode ?? formatMsTimecode(item.start_ms)}
                      </td>
                      <td className="px-3.5 py-2.5 font-mono tabular-nums">
                        {item.end_timecode ?? formatMsTimecode(item.end_ms)}
                      </td>
                      <td className="px-3.5 py-2.5 font-mono tabular-nums">{item.duration_ms}ms</td>
                      <td className="px-3.5 py-2.5 text-slate-800 dark:text-slate-200">{item.text}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      <div className="border border-slate-200 bg-white p-4 sm:p-6 dark:border-[#122030] dark:bg-[#060d15]">
        <h3 className="mb-4 font-serif text-base font-normal text-slate-900 dark:text-slate-100">
          Step Log &amp; Masked Screenshots ({screenshots.length})
        </h3>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {run.steps
            .filter((s) => s.screenshot_url)
            .map((step, idx) => (
              <div
                key={`${step.step_id}-${idx}`}
                className="overflow-hidden border border-slate-200 bg-white dark:border-[#122030] dark:bg-[#050b12]"
              >
                {step.screenshot_url && (
                  <img
                    src={artifactUrl(step.screenshot_url)}
                    alt={step.title}
                    className="h-44 w-full border-b border-slate-200 bg-slate-50 object-cover dark:border-[#122030] dark:bg-[#060d15]"
                  />
                )}
                <div className="space-y-1 p-3.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-mono font-medium text-amber-700 dark:text-[#eab354]">
                      {step.phase}
                    </span>
                    <span className="font-mono text-slate-500 dark:text-slate-400">{step.status}</span>
                  </div>
                  <p className="truncate font-serif text-sm text-slate-900 dark:text-slate-100">
                    {step.title}
                  </p>
                  {step.action && (
                    <p className="font-mono text-xs text-slate-500 dark:text-slate-400">Action: {step.action}</p>
                  )}
                </div>
              </div>
            ))}
        </div>
      </div>
    </div>
  );
}
