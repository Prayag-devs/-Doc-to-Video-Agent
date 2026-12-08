import { useEffect, useRef, useState, type FormEvent } from "react";
import { createRun, DEFAULT_TTS_VOICES, listTtsVoices, playVoicePreview } from "../api/client";
import type { InputMode, RunDetail, RunOptions, TtsVoiceInfo } from "../types";

interface NewRunFormProps {
  onCreated: (run: RunDetail) => void;
}

interface CredentialRow {
  key: string;
  value: string;
}

const INPUT_CLASS =
  "h-10 w-full border border-slate-300 bg-white px-3 font-mono text-xs text-slate-900 placeholder:text-slate-400 focus:border-amber-600 focus:outline-none dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-100 dark:placeholder:text-slate-500 dark:focus:border-[#eab354]";

export function NewRunForm({ onCreated }: NewRunFormProps) {
  const [targetUrl, setTargetUrl] = useState("http://127.0.0.1:8000");
  const [docFile, setDocFile] = useState<File | null>(null);
  const [docText, setDocText] = useState(
    "# Demo Walkthrough\n1. Fill \"Acme Studio\" into Display Name\n2. Click \"Save Settings\"\n"
  );
  const [creds, setCreds] = useState<CredentialRow[]>([
    { key: "username", value: "" },
    { key: "password", value: "" },
  ]);
  const [fps, setFps] = useState<30 | 60>(30);
  const [convertMp4, setConvertMp4] = useState(true);
  const [useStub, setUseStub] = useState(false);
  const [provider, setProvider] = useState<"jev" | "openai" | "stub">("jev");
  const [narrate, setNarrate] = useState(true);
  const [ttsModel, setTtsModel] = useState("gemini-3.8-flash-tts");
  const [ttsVoice, setTtsVoice] = useState("Kore");
  const [ttsStyle, setTtsStyle] = useState("clear, calm, professional software walkthrough");
  const [recordWholeApp, setRecordWholeApp] = useState(false);
  const [defaultInputMode, setDefaultInputMode] = useState<InputMode>("human_type");
  const [adaptiveReplan, setAdaptiveReplan] = useState(true);
  const [agentPrompt, setAgentPrompt] = useState("");
  const [testEnvironment, setTestEnvironment] = useState(true);
  const [maxStepsOverride, setMaxStepsOverride] = useState<string>("");
  const [maxSecondsOverride, setMaxSecondsOverride] = useState<string>("");
  const [voices, setVoices] = useState<TtsVoiceInfo[]>(DEFAULT_TTS_VOICES);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const voiceConfigTouched = useRef(false);

  useEffect(() => {
    let cancelled = false;
    void listTtsVoices()
      .then((res) => {
        if (cancelled) return;
        if (res.voices?.length) setVoices(res.voices);
        if (!voiceConfigTouched.current) {
          if (res.default_model) setTtsModel(res.default_model);
          if (res.default_voice) setTtsVoice(res.default_voice);
          if (res.default_style) setTtsStyle(res.default_style);
        }
      })
      .catch(() => {
        // Keep built-in fallback list when backend is offline or stubbed
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const modelChoices = Array.from(
    new Set(["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts", ...(ttsModel ? [ttsModel] : [])])
  );

  const handleAddCred = () => {
    setCreds((prev) => [...prev, { key: "", value: "" }]);
  };

  const handleCredChange = (idx: number, field: "key" | "value", val: string) => {
    setCreds((prev) => prev.map((row, i) => (i === idx ? { ...row, [field]: val } : row)));
  };

  const handleRemoveCred = (idx: number) => {
    setCreds((prev) => prev.filter((_, i) => i !== idx));
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmitting(true);

    try {
      const credentials: Record<string, string> = {};
      for (const row of creds) {
        const k = row.key.trim();
        if (k && row.value) {
          credentials[k] = row.value;
        }
      }
      const parsedMaxSteps = Number.parseInt(maxStepsOverride, 10);
      const parsedMaxSeconds = Number.parseInt(maxSecondsOverride, 10);
      const options: Partial<RunOptions> = {
        fps,
        convert_mp4: convertMp4 || narrate || recordWholeApp,
        use_stub: useStub,
        decision_provider: provider,
        headless: true,
        narrate,
        tts_model: ttsModel,
        tts_voice: ttsVoice,
        tts_style: ttsStyle.trim() || null,
        record_whole_app: recordWholeApp,
        default_input_mode: defaultInputMode,
        adaptive_replan: adaptiveReplan,
        agent_prompt: agentPrompt.trim() || null,
        test_environment: testEnvironment,
        max_steps_per_run: Number.isFinite(parsedMaxSteps) && parsedMaxSteps > 0 ? parsedMaxSteps : null,
        max_run_seconds: Number.isFinite(parsedMaxSeconds) && parsedMaxSeconds >= 10 ? parsedMaxSeconds : null,
      };
      const run = await createRun({
        targetUrl: targetUrl.trim(),
        docFile,
        docText: docFile ? undefined : docText,
        credentials,
        options,
      });
      onCreated(run);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create run");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <form onSubmit={handleSubmit} className="space-y-6">
      <div className="mx-auto max-w-3xl space-y-3.5">
        <label htmlFor="target-url" className="sr-only">
          Target URL
        </label>
        <div className="flex flex-col items-stretch gap-1.5 border border-amber-600/70 bg-white p-1.5 shadow-xs sm:flex-row sm:gap-0 dark:border-[#9e7738]/70 dark:bg-[#050b12]">
          <input
            id="target-url"
            type="url"
            required
            value={targetUrl}
            onChange={(e) => setTargetUrl(e.target.value)}
            placeholder="Enter Target App URL (e.g. https://app.example.com)..."
            className="h-10 min-w-0 flex-1 bg-transparent px-3 font-mono text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none dark:text-slate-100 dark:placeholder:text-slate-500"
          />
          <button
            type="submit"
            disabled={submitting}
            className="inline-flex h-10 w-full shrink-0 items-center justify-center bg-[#eab354] px-5 font-mono text-xs font-bold uppercase tracking-wider text-[#081018] transition hover:bg-[#f2be66] disabled:opacity-60 sm:w-auto"
          >
            {submitting ? "Generating..." : "Parse & Generate Plan"}
          </button>
        </div>

        <div className="flex flex-wrap items-center justify-center gap-x-5 gap-y-2 font-serif text-xs text-slate-700 dark:text-slate-300">
          <label className="flex cursor-pointer items-center gap-1.5">
            <input
              type="radio"
              name="decision-provider-radio"
              value="jev"
              checked={provider === "jev"}
              onChange={() => {
                setProvider("jev");
                setUseStub(false);
              }}
              className="accent-blue-500"
            />
            <span>Jev (Base Model)</span>
          </label>
          <label className="flex cursor-pointer items-center gap-1.5">
            <input
              type="radio"
              name="decision-provider-radio"
              value="openai"
              checked={provider === "openai"}
              onChange={() => {
                setProvider("openai");
                setUseStub(false);
              }}
              className="accent-blue-500"
            />
            <span>OpenAI (gpt-6-luna)</span>
          </label>
          <label className="flex cursor-pointer items-center gap-1.5">
            <input
              type="radio"
              name="decision-provider-radio"
              value="stub"
              checked={provider === "stub"}
              onChange={() => setProvider("stub")}
              className="accent-blue-500"
            />
            <span>Stub (Offline)</span>
          </label>

          <span className="text-slate-300 dark:text-slate-700">|</span>

          <label className="flex cursor-pointer items-center gap-1.5">
            <input
              aria-label="Enable Manual Narration"
              type="checkbox"
              checked={narrate}
              onChange={(e) => {
                const checked = e.target.checked;
                setNarrate(checked);
                if (checked) setConvertMp4(true);
              }}
              className="accent-amber-600 dark:accent-[#eab354]"
            />
            <span>Manual Narration (Gemini 3.8 TTS)</span>
          </label>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="border border-rose-300 bg-rose-50 px-4 py-3 font-mono text-xs text-rose-700 dark:border-rose-500/40 dark:bg-rose-950/50 dark:text-rose-200"
        >
          {error}
        </div>
      )}

      <div className="space-y-5 border border-slate-200 bg-white p-4 sm:p-5 dark:border-[#122030] dark:bg-[#060d15]">
        <div className="grid items-start gap-5 md:grid-cols-2">
          <div className="space-y-1.5">
            <label htmlFor="doc-file" className="block font-serif text-xs font-medium text-slate-700 dark:text-slate-300">
              Instruction File (PDF, DOCX, MD, TXT)
            </label>
            <input
              id="doc-file"
              type="file"
              accept=".pdf,.docx,.md,.markdown,.txt"
              onChange={(e) => setDocFile(e.target.files?.[0] ?? null)}
              className="flex h-10 w-full items-center border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-700 file:mr-3 file:border-0 file:bg-[#eab354] file:px-3 file:py-1 file:font-mono file:text-[11px] file:font-bold file:uppercase file:text-[#081018] hover:file:bg-[#f2be66] dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-300"
            />
            {docFile && (
              <p className="font-mono text-xs text-emerald-700 dark:text-emerald-400">
                Selected: {docFile.name} ({Math.ceil(docFile.size / 1024)} KB)
              </p>
            )}
          </div>

          <div className="space-y-1.5">
            <label htmlFor="doc-text" className="block font-serif text-xs font-medium text-slate-700 dark:text-slate-300">
              Or Paste Markdown / Text Instructions
            </label>
            <textarea
              id="doc-text"
              rows={3}
              value={docText}
              disabled={Boolean(docFile)}
              onChange={(e) => setDocText(e.target.value)}
              className="w-full border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-900 placeholder:text-slate-400 focus:border-amber-600 focus:outline-none disabled:opacity-50 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-100 dark:focus:border-[#eab354]"
            />
          </div>
        </div>

        <div className="space-y-1.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <label htmlFor="agent-prompt" className="block font-serif text-xs font-medium text-slate-700 dark:text-slate-300">
              Agent Prompt (Optional &mdash; act from prompt or refine instructions)
            </label>
            <label className="flex cursor-pointer items-center gap-2 font-mono text-[11px] text-slate-600 dark:text-slate-400">
              <input
                aria-label="Test Environment"
                type="checkbox"
                checked={testEnvironment}
                onChange={(e) => setTestEnvironment(e.target.checked)}
                className="accent-amber-600 dark:accent-[#eab354]"
              />
              <span>Test environment (offer agent test data if fields omitted)</span>
            </label>
          </div>
          <textarea
            id="agent-prompt"
            rows={2}
            value={agentPrompt}
            onChange={(e) => setAgentPrompt(e.target.value)}
            placeholder="Describe what the agent should do (works standalone or alongside your uploaded document)..."
            className="w-full border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-900 placeholder:text-slate-400 focus:border-amber-600 focus:outline-none dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-100 dark:placeholder:text-slate-500 dark:focus:border-[#eab354]"
          />
        </div>

        <div className="space-y-3 border-t border-slate-200 pt-4 dark:border-[#122030]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="font-serif text-sm font-normal text-slate-900 dark:text-slate-100">
                Credentials Vault
              </h3>
              <p className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                Held in memory only as{" "}
                <code className="text-amber-700 dark:text-[#eab354]">{"{{secret:key}}"}</code>
              </p>
            </div>
            <button
              type="button"
              onClick={handleAddCred}
              className="inline-flex h-8 items-center border border-slate-300 bg-white px-3 font-mono text-[11px] font-medium uppercase tracking-wider text-slate-800 transition hover:border-amber-600 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-200 dark:hover:border-[#eab354]"
            >
              + Add Credential
            </button>
          </div>

          <div className="space-y-2">
            {creds.map((row, idx) => (
              <div key={idx} className="grid grid-cols-1 gap-2 sm:grid-cols-[1fr_1fr_92px]">
                <input
                  type="text"
                  placeholder="Key (e.g. password)"
                  value={row.key}
                  onChange={(e) => handleCredChange(idx, "key", e.target.value)}
                  className={INPUT_CLASS}
                />
                <input
                  type="password"
                  placeholder="Secret value"
                  value={row.value}
                  onChange={(e) => handleCredChange(idx, "value", e.target.value)}
                  className={INPUT_CLASS}
                />
                <button
                  type="button"
                  onClick={() => handleRemoveCred(idx)}
                  className="h-10 border border-slate-300 bg-white px-3 font-mono text-[11px] uppercase tracking-wider text-slate-600 transition hover:border-rose-400 hover:text-rose-600 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-400 dark:hover:border-rose-500/60 dark:hover:text-rose-300"
                >
                  Remove
                </button>
              </div>
            ))}
          </div>
        </div>

        <div className="grid items-end gap-4 border-t border-slate-200 pt-4 sm:grid-cols-2 lg:grid-cols-4 dark:border-[#122030]">
          <div className="space-y-1.5">
            <label htmlFor="opt-fps" className="block font-serif text-xs font-medium text-slate-700 dark:text-slate-300">
              Recording FPS
            </label>
            <select
              id="opt-fps"
              value={fps}
              onChange={(e) => setFps(Number(e.target.value) === 60 ? 60 : 30)}
              className={INPUT_CLASS}
            >
              <option value={30}>30 fps (1080p)</option>
              <option value={60}>60 fps (1080p)</option>
            </select>
          </div>

          <div className="space-y-1.5">
            <label htmlFor="opt-provider" className="block font-serif text-xs font-medium text-slate-700 dark:text-slate-300">
              Decision Provider
            </label>
            <select
              id="opt-provider"
              value={provider}
              onChange={(e) => {
                const val = e.target.value as "jev" | "openai" | "stub";
                setProvider(val);
                if (val !== "stub") setUseStub(false);
              }}
              className={INPUT_CLASS}
            >
              <option value="jev">Jev (Base Model)</option>
              <option value="openai">OpenAI Decisions (gpt-6-luna)</option>
              <option value="stub">Stub (Offline)</option>
            </select>
          </div>

          <label className="flex h-10 cursor-pointer items-center gap-2.5 border border-slate-300 bg-white px-3 font-mono text-xs text-slate-800 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-200">
            <input
              type="checkbox"
              checked={convertMp4}
              onChange={(e) => setConvertMp4(e.target.checked)}
              className="h-3.5 w-3.5 accent-amber-600 dark:accent-[#eab354]"
            />
            <span>Export MP4 (ffmpeg)</span>
          </label>

          <label className="flex h-10 cursor-pointer items-center gap-2.5 border border-slate-300 bg-white px-3 font-mono text-xs text-slate-800 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-200">
            <input
              type="checkbox"
              checked={useStub}
              onChange={(e) => setUseStub(e.target.checked)}
              className="h-3.5 w-3.5 accent-amber-600 dark:accent-[#eab354]"
            />
            <span>Use Offline Stubs</span>
          </label>
        </div>

        <div className="grid items-end gap-4 border-t border-slate-200 pt-4 sm:grid-cols-2 lg:grid-cols-5 dark:border-[#122030]">
          <label className="flex h-10 cursor-pointer items-center gap-2.5 border border-slate-300 bg-white px-3 font-mono text-xs text-slate-800 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-200">
            <input
              aria-label="Whole App Recording"
              type="checkbox"
              checked={recordWholeApp}
              onChange={(e) => {
                const checked = e.target.checked;
                setRecordWholeApp(checked);
                if (checked) setConvertMp4(true);
              }}
              className="h-3.5 w-3.5 accent-amber-600 dark:accent-[#eab354]"
            />
            <span>Whole App Mode</span>
          </label>

          <label className="flex h-10 cursor-pointer items-center gap-2.5 border border-slate-300 bg-white px-3 font-mono text-xs text-slate-800 dark:border-[#18293b] dark:bg-[#050b12] dark:text-slate-200">
            <input
              aria-label="Adaptive Re-planning"
              type="checkbox"
              checked={adaptiveReplan}
              onChange={(e) => setAdaptiveReplan(e.target.checked)}
              className="h-3.5 w-3.5 accent-amber-600 dark:accent-[#eab354]"
            />
            <span>Adaptive Re-plan</span>
          </label>

          <div className="space-y-1.5">
            <label htmlFor="opt-input-mode" className="block font-serif text-xs font-medium text-slate-700 dark:text-slate-300">
              Data Input Mode
            </label>
            <select
              id="opt-input-mode"
              value={defaultInputMode}
              onChange={(e) =>
                setDefaultInputMode(e.target.value === "fill_at_once" ? "fill_at_once" : "human_type")
              }
              className={INPUT_CLASS}
            >
              <option value="human_type">Human Typing (45ms/char)</option>
              <option value="fill_at_once">Add At Once (Instant Fill)</option>
            </select>
          </div>

          <div className="space-y-1.5">
            <label htmlFor="opt-max-steps" className="block font-serif text-xs font-medium text-slate-700 dark:text-slate-300">
              Max Steps (Optional)
            </label>
            <input
              id="opt-max-steps"
              type="number"
              min={1}
              max={1000}
              placeholder={recordWholeApp ? "200 (auto)" : "50 (default)"}
              value={maxStepsOverride}
              onChange={(e) => setMaxStepsOverride(e.target.value)}
              className={INPUT_CLASS}
            />
          </div>

          <div className="space-y-1.5">
            <label htmlFor="opt-max-seconds" className="block font-serif text-xs font-medium text-slate-700 dark:text-slate-300">
              Max Run Secs
            </label>
            <input
              id="opt-max-seconds"
              type="number"
              min={10}
              max={14400}
              placeholder={recordWholeApp ? "1800 (auto)" : "600 (default)"}
              value={maxSecondsOverride}
              onChange={(e) => setMaxSecondsOverride(e.target.value)}
              className={INPUT_CLASS}
            />
          </div>
        </div>

        <div className="space-y-3 border-t border-slate-200 pt-4 dark:border-[#122030]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="font-serif text-sm font-normal text-slate-900 dark:text-slate-100">
                Audio Generation &amp; Voice (Gemini 3.8 TTS)
              </h3>
              <p className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                {narrate
                  ? `Active Main Video Voice: ${ttsVoice} (applied over the entire video + separate MP3/timestamps).`
                  : "Pick an audio voice or check Manual Narration above to make it the main voiceover across the video."}
              </p>
            </div>
          </div>

          <div className="grid gap-4 md:grid-cols-3">
            <div className="space-y-1.5">
              <label htmlFor="opt-tts-model" className="block font-serif text-xs font-medium text-slate-700 dark:text-slate-300">
                TTS Model
              </label>
              <select
                id="opt-tts-model"
                value={ttsModel}
                onChange={(e) => {
                  voiceConfigTouched.current = true;
                  setTtsModel(e.target.value);
                }}
                className={INPUT_CLASS}
              >
                {modelChoices.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-1.5">
              <label htmlFor="opt-tts-voice" className="block font-serif text-xs font-medium text-slate-700 dark:text-slate-300">
                Audio Voice
              </label>
              <div className="flex items-stretch gap-1.5">
                <select
                  id="opt-tts-voice"
                  value={ttsVoice}
                  onChange={(e) => {
                    const nextVoice = e.target.value;
                    voiceConfigTouched.current = true;
                    setPreviewError(null);
                    setTtsVoice(nextVoice);
                    if (!narrate) {
                      setNarrate(true);
                      setConvertMp4(true);
                    }
                    void playVoicePreview(nextVoice, ttsModel, ttsStyle, setPreviewError);
                  }}
                  className={`${INPUT_CLASS} flex-1`}
                >
                  {voices.map((v) => (
                    <option key={v.name} value={v.name}>
                      {v.name}
                      {v.gender ? ` (${v.gender})` : ""}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  onClick={() => {
                    setPreviewError(null);
                    void playVoicePreview(ttsVoice, ttsModel, ttsStyle, setPreviewError);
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
              <label htmlFor="opt-tts-style" className="block font-serif text-xs font-medium text-slate-700 dark:text-slate-300">
                Delivery Style
              </label>
              <input
                id="opt-tts-style"
                type="text"
                value={ttsStyle}
                onChange={(e) => {
                  voiceConfigTouched.current = true;
                  setTtsStyle(e.target.value);
                }}
                className={INPUT_CLASS}
              />
            </div>
          </div>

          {previewError && (
            <div
              role="alert"
              className="border border-rose-300 bg-rose-50 px-3 py-2 font-mono text-xs text-rose-700 dark:border-rose-500/40 dark:bg-rose-950/50 dark:text-rose-200"
            >
              {previewError}
            </div>
          )}
        </div>
      </div>
    </form>
  );
}
