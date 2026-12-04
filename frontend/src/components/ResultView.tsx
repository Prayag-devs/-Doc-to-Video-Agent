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
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <span className="text-xs font-semibold uppercase tracking-wider text-emerald-400">
              Recorded Output
            </span>
            <h2 className="text-xl font-semibold text-white">
              {run.plan?.doc_title ?? run.doc_filename}
            </h2>
            <p className="text-xs text-slate-400">
              Run {run.id} • Status: <span className="text-slate-200">{run.status}</span>
            </p>
          </div>

          <div className="flex flex-wrap gap-2">
            {webm && (
              <a
                href={artifactUrl(webm.url)}
                download={webm.name}
                className="rounded-lg bg-blue-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-blue-500"
              >
                Download WebM
              </a>
            )}
            {mp4 && (
              <a
                href={artifactUrl(mp4.url)}
                download={mp4.name}
                className="rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-500"
              >
                Download MP4
              </a>
            )}
            {audioMp3 && (
              <a
                href={artifactUrl(audioMp3.url)}
                download={audioMp3.name}
                className="rounded-lg bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
              >
                Download Narration MP3
              </a>
            )}
            {timestampsJson && (
              <a
                href={artifactUrl(timestampsJson.url)}
                download={timestampsJson.name}
                className="rounded-lg border border-emerald-500/40 bg-emerald-950/60 px-3.5 py-2 text-xs font-medium text-emerald-200 hover:bg-emerald-900/60"
              >
                Timestamps JSON
              </a>
            )}
            {subtitlesSrt && (
              <a
                href={artifactUrl(subtitlesSrt.url)}
                download={subtitlesSrt.name}
                className="rounded-lg border border-emerald-500/40 bg-emerald-950/60 px-3.5 py-2 text-xs font-medium text-emerald-200 hover:bg-emerald-900/60"
              >
                Subtitles SRT
              </a>
            )}
            {storyboard && (
              <a
                href={artifactUrl(storyboard.url)}
                download={storyboard.name}
                className="rounded-lg border border-slate-700 bg-slate-800 px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700"
              >
                Storyboard JSON
              </a>
            )}
            {report && (
              <a
                href={artifactUrl(report.url)}
                download={report.name}
                className="rounded-lg border border-slate-700 bg-slate-800 px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700"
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
            className="w-full max-h-[540px] rounded-xl border border-slate-800 bg-black"
          />
        ) : (
          <div className="rounded-xl border border-dashed border-slate-700 p-8 text-center text-sm text-slate-400">
            No video artifact was produced for this run.
          </div>
        )}
      </div>

      {(audioMp3 || timestampsJson || subtitlesSrt) && (
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold uppercase tracking-wider text-emerald-400">
                Separate Narration Audio & Timestamps
              </h3>
              <p className="text-xs text-slate-400">
                Voiceover is muxed into the MP4 video and available separately with synced timestamps.
              </p>
            </div>
            {timestamps && (
              <span className="rounded-full border border-slate-700 bg-slate-950 px-3 py-1 text-xs text-slate-300">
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
            <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-950/60">
              <table className="w-full text-left text-xs text-slate-300">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="px-3 py-2 font-medium">Step</th>
                    <th className="px-3 py-2 font-medium">Start</th>
                    <th className="px-3 py-2 font-medium">End</th>
                    <th className="px-3 py-2 font-medium">Duration</th>
                    <th className="px-3 py-2 font-medium">Transcript</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {timestamps.events.map((item) => (
                    <tr key={`${item.step_id}-${item.start_ms}`}>
                      <td className="px-3 py-2 font-mono text-blue-300">
                        #{item.step_id} {item.title}
                      </td>
                      <td className="px-3 py-2 font-mono">
                        {item.start_timecode ?? formatMsTimecode(item.start_ms)}
                      </td>
                      <td className="px-3 py-2 font-mono">
                        {item.end_timecode ?? formatMsTimecode(item.end_ms)}
                      </td>
                      <td className="px-3 py-2 font-mono">{item.duration_ms}ms</td>
                      <td className="px-3 py-2 text-slate-200">{item.text}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6">
        <h3 className="mb-4 text-sm font-semibold uppercase tracking-wider text-slate-400">
          Step Log & Masked Screenshots ({screenshots.length})
        </h3>
        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
          {run.steps
            .filter((s) => s.screenshot_url)
            .map((step, idx) => (
              <div
                key={`${step.step_id}-${idx}`}
                className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950/80"
              >
                {step.screenshot_url && (
                  <img
                    src={artifactUrl(step.screenshot_url)}
                    alt={step.title}
                    className="h-44 w-full object-cover border-b border-slate-800"
                  />
                )}
                <div className="p-3 space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-mono text-blue-300">{step.phase}</span>
                    <span className="text-slate-400">{step.status}</span>
                  </div>
                  <p className="text-sm font-medium text-white truncate">{step.title}</p>
                  {step.action && <p className="text-xs text-slate-400">Action: {step.action}</p>}
                </div>
              </div>
            ))}
        </div>
      </div>
    </div>
  );
}
