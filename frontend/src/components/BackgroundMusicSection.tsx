import { useQuery } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { artifactUrl, fetchMusicCatalog } from "../api/client";
import type { AiAudioSelectionResult, BackgroundMusicTrack } from "../types";

interface BackgroundMusicSectionProps {
  selectedTrackId: string | null;
  volume: number;
  commercialUse: boolean;
  canAiSelect: boolean;
  aiSelection: AiAudioSelectionResult | null;
  busyAiSelect: boolean;
  onSelectTrack: (trackId: string | null) => void;
  onVolumeChange: (volume: number) => void;
  onCommercialUseChange: (commercial: boolean) => void;
  onAiSelectBestTrack: () => void;
}

export function BackgroundMusicSection({
  selectedTrackId,
  volume,
  commercialUse,
  canAiSelect,
  aiSelection,
  busyAiSelect,
  onSelectTrack,
  onVolumeChange,
  onCommercialUseChange,
  onAiSelectBestTrack,
}: BackgroundMusicSectionProps) {
  const [playingTrackId, setPlayingTrackId] = useState<string | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);

  const catalogQuery = useQuery({
    queryKey: ["video-edit-music"],
    queryFn: fetchMusicCatalog,
  });

  const tracks: BackgroundMusicTrack[] = catalogQuery.data ?? [];

  const handleTogglePreview = async (track: BackgroundMusicTrack) => {
    if (playingTrackId === track.id) {
      audioRef.current?.pause();
      setPlayingTrackId(null);
      return;
    }
    try {
      if (audioRef.current) {
        audioRef.current.pause();
      }
      const nextAudio = new Audio(artifactUrl(track.preview_url));
      nextAudio.onended = () => setPlayingTrackId(null);
      audioRef.current = nextAudio;
      setPlayingTrackId(track.id);
      await nextAudio.play();
    } catch {
      setPlayingTrackId(null);
    }
  };

  return (
    <div className="space-y-3 border border-slate-200 bg-slate-50/40 p-4 dark:border-[#122030] dark:bg-[#050b12]">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <span className="font-mono text-[10px] uppercase tracking-wider text-amber-700 dark:text-[#eab354]">
            AI-Based Background Audio Selection (Local NCM Library)
          </span>
          <h4 className="font-serif text-sm font-normal text-slate-900 dark:text-slate-100">
            Local Background Audio &amp; License Check
          </h4>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <label className="flex cursor-pointer items-center gap-1.5 font-mono text-[11px] text-slate-700 dark:text-slate-300">
            <input
              type="checkbox"
              checked={commercialUse}
              onChange={(e) => onCommercialUseChange(e.target.checked)}
              className="h-3.5 w-3.5 accent-amber-600 dark:accent-[#eab354]"
            />
            <span>Commercial Use Only</span>
          </label>

          <button
            type="button"
            disabled={!canAiSelect || busyAiSelect || tracks.length === 0}
            onClick={onAiSelectBestTrack}
            className="inline-flex h-8 items-center border border-amber-600 bg-amber-50 px-3 font-mono text-[10px] font-bold uppercase tracking-wider text-amber-900 transition hover:bg-amber-100 disabled:opacity-50 dark:border-[#eab354] dark:bg-[#14202e] dark:text-[#eab354]"
          >
            {busyAiSelect ? "Selecting Audio..." : "AI Select Audio"}
          </button>

          <label
            htmlFor="vedit-music-vol"
            className="flex items-center gap-2 font-mono text-[11px] text-slate-700 dark:text-slate-300"
          >
            <span>Volume ({Math.round(volume * 100)}%)</span>
            <input
              id="vedit-music-vol"
              type="range"
              min={0.04}
              max={0.4}
              step={0.02}
              value={volume}
              onChange={(e) => onVolumeChange(Number(e.target.value))}
              className="w-24 accent-amber-600 dark:accent-[#eab354]"
            />
          </label>

          {selectedTrackId && (
            <button
              type="button"
              onClick={() => onSelectTrack(null)}
              className="border border-slate-300 bg-white px-2.5 py-1 font-mono text-[10px] uppercase text-slate-700 hover:border-rose-500 dark:border-[#18293b] dark:bg-[#060d15] dark:text-slate-300"
            >
              Remove Music
            </button>
          )}
        </div>
      </div>

      {aiSelection && (
        <div className="space-y-1 border border-amber-400/70 bg-amber-50/50 p-2.5 font-mono text-[11px] dark:border-[#9e7738] dark:bg-[#0c1622]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-bold text-amber-900 dark:text-[#eab354]">
              AI Selection: {aiSelection.selected_track_name ?? "No Eligible Track"} (
              {Math.round(aiSelection.recommended_volume * 100)}% vol
              {aiSelection.loop_required ? ", Loop" : ""}
              {aiSelection.trim_required ? ", Trim" : ""}
              {aiSelection.fade_applied ? ", Fade In/Out" : ""})
            </span>
            <span
              className={`border px-1.5 py-0.5 text-[9px] font-bold uppercase ${
                aiSelection.commercial_use_permitted
                  ? "border-emerald-500 text-emerald-700 dark:text-emerald-300"
                  : "border-amber-500 text-amber-800 dark:text-amber-300"
              }`}
            >
              {aiSelection.license_status}
            </span>
          </div>
          <p className="text-slate-700 dark:text-slate-300">{aiSelection.reason}</p>
          {aiSelection.license_warning && (
            <p className="text-[10px] font-semibold text-rose-700 dark:text-rose-400">
              License Warning: {aiSelection.license_warning}
            </p>
          )}
        </div>
      )}

      {tracks.length === 0 ? (
        <p className="font-mono text-xs text-slate-500 dark:text-slate-400">
          No audio files found in C:\Users\praya\Downloads\NCM.
        </p>
      ) : (
        <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
          {tracks.map((track) => {
            const isSelected = selectedTrackId === track.id;
            const isPlaying = playingTrackId === track.id;
            const licStatus = track.license_status ?? (track.commercial_use_allowed ? "verified_commercial" : "unverified");
            const blockedForCommercial = commercialUse && !track.commercial_use_allowed;
            return (
              <div
                key={track.id}
                className={`flex flex-col justify-between gap-2 border p-3 font-mono text-[11px] transition ${
                  isSelected
                    ? "border-amber-600 bg-amber-50/70 dark:border-[#eab354] dark:bg-[#111c2a]"
                    : "border-slate-200 bg-white dark:border-[#122030] dark:bg-[#060d15]"
                }`}
              >
                <div>
                  <div className="flex items-start justify-between gap-2">
                    <span className="font-bold text-slate-900 dark:text-slate-100">{track.name}</span>
                    <span
                      className={`shrink-0 border px-1.5 py-0.5 text-[9px] font-bold uppercase ${
                        licStatus === "verified_commercial"
                          ? "border-emerald-400 bg-emerald-50 text-emerald-800 dark:border-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300"
                          : licStatus === "non_commercial"
                          ? "border-rose-400 bg-rose-50 text-rose-800 dark:border-rose-700 dark:bg-rose-950/60 dark:text-rose-300"
                          : "border-amber-400 bg-amber-50 text-amber-800 dark:border-amber-700 dark:bg-amber-950/60 dark:text-amber-300"
                      }`}
                    >
                      {licStatus === "verified_commercial"
                        ? "Commercial OK"
                        : licStatus === "non_commercial"
                        ? "Non-Commercial"
                        : "License Unverified"}
                    </span>
                  </div>
                  <p className="mt-0.5 text-[10px] text-amber-700 dark:text-[#eab354]">
                    {track.genre} &middot; {track.mood} &middot; {track.duration_sec}s
                  </p>
                  {track.file_name && (
                    <p className="mt-0.5 truncate text-[10px] text-slate-400">{track.file_name}</p>
                  )}
                  <p className="mt-1 text-[10px] text-slate-500 dark:text-slate-400">
                    License: {track.license_name}
                  </p>
                  <p className="text-[10px] text-slate-500 dark:text-slate-400">
                    Attribution: {track.attribution_text}
                  </p>
                </div>

                <div className="flex items-center gap-2 pt-1">
                  <button
                    type="button"
                    onClick={() => void handleTogglePreview(track)}
                    className="border border-slate-300 bg-white px-2.5 py-1 text-[10px] font-semibold uppercase text-slate-800 hover:border-amber-600 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-200"
                  >
                    {isPlaying ? "Pause Preview" : "Preview Track"}
                  </button>
                  <button
                    type="button"
                    disabled={blockedForCommercial}
                    title={
                      blockedForCommercial
                        ? "Disabled when Commercial Use Only is enabled because track license is not verified for commercial use."
                        : undefined
                    }
                    onClick={() => onSelectTrack(isSelected ? null : track.id)}
                    className={`px-2.5 py-1 text-[10px] font-bold uppercase disabled:opacity-40 ${
                      isSelected
                        ? "bg-[#eab354] text-[#081018]"
                        : "border border-amber-600/80 text-amber-800 hover:bg-amber-50 dark:border-[#9e7738] dark:text-[#eab354]"
                    }`}
                  >
                    {isSelected ? "Selected" : "Use Track"}
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
