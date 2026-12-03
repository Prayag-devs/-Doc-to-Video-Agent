import { artifactUrl } from "../api/client";
import type { RunDetail } from "../types";

interface ResultViewProps {
  run: RunDetail;
}

export function ResultView({ run }: ResultViewProps) {
  const mp4 = run.artifacts.find((a) => a.kind === "video_mp4");
  const webm = run.artifacts.find((a) => a.kind === "video_webm");
  const primaryVideo = mp4 ?? webm;
  const screenshots = run.artifacts.filter((a) => a.kind === "screenshot");
  const report = run.artifacts.find((a) => a.kind === "report");
  const storyboard = run.artifacts.find((a) => a.kind === "storyboard");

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
