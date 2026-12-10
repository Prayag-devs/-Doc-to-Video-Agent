import { OPENAI_TTS_VOICES, playVoicePreview } from "../api/client";
import type { TtsVoiceInfo } from "../types";
import { TTS_STYLE_PRESETS } from "../hooks/useTtsVoiceDefaults";

const OPENAI_MODEL_LABELS: Record<string, string> = {
  "gpt-4o-mini-tts": "gpt-4o-mini-tts (OpenAI · Best for Presentations)",
  "tts-1-hd": "tts-1-hd (OpenAI HD)",
  "tts-1": "tts-1 (OpenAI Standard)",
};

export function isOpenAiTtsModel(model: string): boolean {
  const low = model.trim().toLowerCase();
  return low.startsWith("gpt-4o-mini-tts") || low.startsWith("tts-1") || low.startsWith("openai");
}

interface AudioVoiceControlsProps {
  idPrefix?: string;
  ttsModel: string;
  ttsVoice: string;
  ttsStyle: string;
  voices: TtsVoiceInfo[];
  previewError: string | null;
  inputClass: string;
  showStylePresets?: boolean;
  onModelChange: (model: string) => void;
  onVoiceChange: (voice: string) => void;
  onStyleChange: (style: string) => void;
  onPreviewError: (err: string | null) => void;
}

export function AudioVoiceControls({
  idPrefix = "opt-tts",
  ttsModel,
  ttsVoice,
  ttsStyle,
  voices,
  previewError,
  inputClass,
  showStylePresets = false,
  onModelChange,
  onVoiceChange,
  onStyleChange,
  onPreviewError,
}: AudioVoiceControlsProps) {
  const usingOpenAi = isOpenAiTtsModel(ttsModel);
  const displayedVoices = usingOpenAi ? OPENAI_TTS_VOICES : voices;
  const modelChoices = Array.from(
    new Set([
      "gemini-3.8-flash-tts",
      "gemini-3.8-flash-lite-tts",
      "gpt-4o-mini-tts",
      "tts-1-hd",
      "tts-1",
      ...(ttsModel ? [ttsModel] : []),
    ])
  );

  return (
    <div className="space-y-3">
      <div className="grid gap-4 md:grid-cols-3">
        <div className="space-y-1.5">
          <label
            htmlFor={`${idPrefix}-model`}
            className="block font-serif text-xs font-medium text-slate-700 dark:text-slate-300"
          >
            TTS Model
          </label>
          <select
            id={`${idPrefix}-model`}
            value={ttsModel}
            onChange={(e) => {
              const nextModel = e.target.value;
              const nextOpenAi = isOpenAiTtsModel(nextModel);
              onPreviewError(null);
              onModelChange(nextModel);
              if (nextOpenAi && !OPENAI_TTS_VOICES.some((v) => v.name === ttsVoice)) {
                onVoiceChange("marin");
              } else if (!nextOpenAi && OPENAI_TTS_VOICES.some((v) => v.name === ttsVoice)) {
                onVoiceChange(voices[0]?.name ?? "Kore");
              }
            }}
            className={inputClass}
          >
            {modelChoices.map((m) => (
              <option key={m} value={m}>
                {OPENAI_MODEL_LABELS[m] ?? m}
              </option>
            ))}
          </select>
        </div>

        <div className="space-y-1.5">
          <label
            htmlFor={`${idPrefix}-voice`}
            className="block font-serif text-xs font-medium text-slate-700 dark:text-slate-300"
          >
            Audio Voice
          </label>
          <div className="flex items-stretch gap-1.5">
            <select
              id={`${idPrefix}-voice`}
              value={ttsVoice}
              onChange={(e) => {
                const nextVoice = e.target.value;
                onPreviewError(null);
                onVoiceChange(nextVoice);
                void playVoicePreview(nextVoice, ttsModel, ttsStyle, onPreviewError);
              }}
              className={`${inputClass} flex-1`}
            >
              {displayedVoices.map((v) => (
                <option key={v.name} value={v.name}>
                  {v.name}
                  {v.gender ? ` (${v.gender})` : ""}
                </option>
              ))}
            </select>
            <button
              type="button"
              onClick={() => {
                onPreviewError(null);
                void playVoicePreview(ttsVoice, ttsModel, ttsStyle, onPreviewError);
              }}
              aria-label="Preview selected voice"
              title="Play voice preview"
              className="inline-flex h-10 w-10 shrink-0 items-center justify-center border border-slate-300 bg-white text-slate-700 transition hover:border-amber-600 hover:text-amber-700 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-200 dark:hover:border-[#eab354] dark:hover:text-[#eab354]"
            >
              <svg className="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
                <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
                <path d="M19.07 4.93a10 10 0 0 1 0 14.14" />
              </svg>
            </button>
          </div>
        </div>

        <div className="space-y-1.5">
          <label
            htmlFor={`${idPrefix}-style`}
            className="block font-serif text-xs font-medium text-slate-700 dark:text-slate-300"
          >
            Delivery Style
          </label>
          <input
            id={`${idPrefix}-style`}
            type="text"
            value={ttsStyle}
            onChange={(e) => onStyleChange(e.target.value)}
            className={inputClass}
          />
        </div>
      </div>

      {showStylePresets && (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="font-mono text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400">
            Style Presets:
          </span>
          {TTS_STYLE_PRESETS.map((preset) => (
            <button
              key={preset}
              type="button"
              onClick={() => onStyleChange(preset)}
              className={`border px-2 py-0.5 font-mono text-[10px] transition ${
                ttsStyle.trim().toLowerCase() === preset.toLowerCase()
                  ? "border-amber-600 bg-amber-50 text-amber-800 dark:border-[#eab354] dark:bg-[#14202e] dark:text-[#eab354]"
                  : "border-slate-300 bg-white text-slate-600 hover:border-amber-600 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-300 dark:hover:border-[#eab354]"
              }`}
            >
              {preset}
            </button>
          ))}
        </div>
      )}

      {previewError && (
        <div
          role="alert"
          className="border border-rose-300 bg-rose-50 px-3 py-2 font-mono text-xs text-rose-700 dark:border-rose-500/40 dark:bg-rose-950/50 dark:text-rose-200"
        >
          {previewError}
        </div>
      )}
    </div>
  );
}
