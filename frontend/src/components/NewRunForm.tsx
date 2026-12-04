import { useEffect, useState, type FormEvent } from "react";
import { createRun, listTtsVoices } from "../api/client";
import type { RunDetail, RunOptions, TtsVoiceInfo } from "../types";

const FALLBACK_VOICES: TtsVoiceInfo[] = [
  { name: "Kore", gender: "Female", language_codes: ["en-US"] },
  { name: "Puck", gender: "Male", language_codes: ["en-US"] },
  { name: "Charon", gender: "Male", language_codes: ["en-US"] },
  { name: "Aoede", gender: "Female", language_codes: ["en-US"] },
  { name: "Fenrir", gender: "Male", language_codes: ["en-US"] },
  { name: "Leda", gender: "Female", language_codes: ["en-US"] },
  { name: "Orus", gender: "Male", language_codes: ["en-US"] },
  { name: "Zephyr", gender: "Female", language_codes: ["en-US"] },
];

interface NewRunFormProps {
  onCreated: (run: RunDetail) => void;
}

interface CredentialRow {
  key: string;
  value: string;
}

export function NewRunForm({ onCreated }: NewRunFormProps) {
  const [targetUrl, setTargetUrl] = useState("http://127.0.0.1:8000");
  const [docFile, setDocFile] = useState<File | null>(null);
  const [docText, setDocText] = useState(
    "# Demo Walkthrough\n1. Fill \"Acme Studio\" into Display Name\n2. Click \"Save Settings\"\n"
  );
  const [creds, setCreds] = useState<CredentialRow[]>([{ key: "username", value: "" }, { key: "password", value: "" }]);
  const [fps, setFps] = useState<30 | 60>(30);
  const [convertMp4, setConvertMp4] = useState(true);
  const [useStub, setUseStub] = useState(true);
  const [provider, setProvider] = useState<"jev" | "openai" | "stub">("stub");
  const [narrate, setNarrate] = useState(false);
  const [ttsModel, setTtsModel] = useState("gemini-3.8-flash-tts");
  const [ttsVoice, setTtsVoice] = useState("Kore");
  const [ttsStyle, setTtsStyle] = useState("clear, calm, professional software walkthrough");
  const [voices, setVoices] = useState<TtsVoiceInfo[]>(FALLBACK_VOICES);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!narrate) return;
    let cancelled = false;
    void listTtsVoices()
      .then((res) => {
        if (cancelled) return;
        if (res.voices?.length) setVoices(res.voices);
      })
      .catch(() => {
        // Keep built-in fallback list when backend is offline or stubbed
      });
    return () => {
      cancelled = true;
    };
  }, [narrate]);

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
      const options: Partial<RunOptions> = {
        fps,
        convert_mp4: convertMp4 || narrate,
        use_stub: useStub,
        decision_provider: provider,
        headless: true,
        narrate,
        ...(narrate
          ? {
              tts_model: ttsModel,
              tts_voice: ttsVoice,
              tts_style: ttsStyle.trim() || null,
            }
          : {}),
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
    <form
      onSubmit={handleSubmit}
      className="space-y-6 rounded-2xl border border-slate-800 bg-slate-900/70 p-6 shadow-xl"
    >
      <div>
        <h2 className="text-xl font-semibold text-white">New Doc-to-Video Run</h2>
        <p className="mt-1 text-sm text-slate-400">
          Upload an instruction document (PDF, DOCX, MD, TXT), provide the target URL, and register
          any credentials needed for off-camera login or masked fill steps.
        </p>
      </div>

      {error && (
        <div role="alert" className="rounded-lg border border-rose-500/40 bg-rose-950/60 px-4 py-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      <div className="space-y-2">
        <label htmlFor="target-url" className="block text-sm font-medium text-slate-200">
          Target URL
        </label>
        <input
          id="target-url"
          type="url"
          required
          value={targetUrl}
          onChange={(e) => setTargetUrl(e.target.value)}
          placeholder="https://app.example.com"
          className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-blue-500 focus:outline-none"
        />
      </div>

      <div className="grid gap-4 md:grid-cols-2">
        <div className="space-y-2">
          <label htmlFor="doc-file" className="block text-sm font-medium text-slate-200">
            Instruction File (PDF, DOCX, MD, TXT)
          </label>
          <input
            id="doc-file"
            type="file"
            accept=".pdf,.docx,.md,.markdown,.txt"
            onChange={(e) => setDocFile(e.target.files?.[0] ?? null)}
            className="block w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-300 file:mr-3 file:rounded-md file:border-0 file:bg-blue-600 file:px-3 file:py-1 file:text-xs file:font-semibold file:text-white hover:file:bg-blue-500"
          />
          {docFile && (
            <p className="text-xs text-emerald-400">
              Selected: {docFile.name} ({Math.ceil(docFile.size / 1024)} KB)
            </p>
          )}
        </div>

        <div className="space-y-2">
          <label htmlFor="doc-text" className="block text-sm font-medium text-slate-200">
            Or Paste Markdown / Text Instructions
          </label>
          <textarea
            id="doc-text"
            rows={4}
            value={docText}
            disabled={Boolean(docFile)}
            onChange={(e) => setDocText(e.target.value)}
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-blue-500 focus:outline-none disabled:opacity-50"
          />
        </div>
      </div>

      <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-950/60 p-4">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="text-sm font-semibold text-slate-200">Credentials (Vaulted in Memory Only)</h3>
            <p className="text-xs text-slate-400">
              Stored only as <code className="text-blue-300">{"{{secret:key}}"}</code> in plans and storyboards.
            </p>
          </div>
          <button
            type="button"
            onClick={handleAddCred}
            className="rounded-md border border-slate-700 bg-slate-800 px-3 py-1 text-xs font-medium text-slate-200 hover:bg-slate-700"
          >
            + Add Credential
          </button>
        </div>

        <div className="space-y-2">
          {creds.map((row, idx) => (
            <div key={idx} className="grid grid-cols-[1fr_1fr_auto] gap-2">
              <input
                type="text"
                placeholder="Key (e.g. password)"
                value={row.key}
                onChange={(e) => handleCredChange(idx, "key", e.target.value)}
                className="rounded-md border border-slate-700 bg-slate-900 px-3 py-1.5 text-sm text-white"
              />
              <input
                type="password"
                placeholder="Secret value"
                value={row.value}
                onChange={(e) => handleCredChange(idx, "value", e.target.value)}
                className="rounded-md border border-slate-700 bg-slate-900 px-3 py-1.5 text-sm text-white"
              />
              <button
                type="button"
                onClick={() => handleRemoveCred(idx)}
                className="rounded-md border border-slate-700 px-2.5 py-1 text-xs text-slate-400 hover:text-rose-300"
              >
                Remove
              </button>
            </div>
          ))}
        </div>
      </div>

      <div className="grid gap-4 sm:grid-cols-4">
        <div>
          <label htmlFor="opt-fps" className="block text-xs font-medium text-slate-300">
            Recording FPS
          </label>
          <select
            id="opt-fps"
            value={fps}
            onChange={(e) => setFps(Number(e.target.value) === 60 ? 60 : 30)}
            className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
          >
            <option value={30}>30 fps (1080p)</option>
            <option value={60}>60 fps (1080p)</option>
          </select>
        </div>

        <div>
          <label htmlFor="opt-provider" className="block text-xs font-medium text-slate-300">
            Decision Provider
          </label>
          <select
            id="opt-provider"
            value={provider}
            onChange={(e) => setProvider(e.target.value as "jev" | "openai" | "stub")}
            className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
          >
            <option value="stub">Stub (Offline)</option>
            <option value="jev">Jev (jev-1.14.0)</option>
            <option value="openai">OpenAI Decisions (gpt-6-luna)</option>
          </select>
        </div>

        <label className="flex items-center gap-2 pt-5 text-sm text-slate-200">
          <input
            type="checkbox"
            checked={convertMp4}
            onChange={(e) => setConvertMp4(e.target.checked)}
            className="h-4 w-4 rounded border-slate-700 bg-slate-950 text-blue-600"
          />
          Export MP4 (ffmpeg)
        </label>

        <label className="flex items-center gap-2 pt-5 text-sm text-slate-200">
          <input
            type="checkbox"
            checked={useStub}
            onChange={(e) => setUseStub(e.target.checked)}
            className="h-4 w-4 rounded border-slate-700 bg-slate-950 text-blue-600"
          />
          Use Offline Stubs
        </label>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-950/50 p-4 space-y-3">
        <label className="flex items-center justify-between gap-3">
          <div>
            <span className="block text-sm font-medium text-slate-200">
              Manual Voice Narration (Gemini 3.8 TTS)
            </span>
            <span className="block text-xs text-slate-400">
              Syncs AI voiceover directly onto the MP4 video and exports separate MP3 + JSON/SRT timestamps.
            </span>
          </div>
          <input
            aria-label="Enable Manual Narration"
            type="checkbox"
            checked={narrate}
            onChange={(e) => {
              const checked = e.target.checked;
              setNarrate(checked);
              if (checked) setConvertMp4(true);
            }}
            className="h-4 w-4 rounded border-slate-700 bg-slate-950 text-blue-600"
          />
        </label>

        {narrate && (
          <div className="grid gap-3 pt-2 md:grid-cols-3">
            <div>
              <label htmlFor="opt-tts-model" className="block text-xs font-medium text-slate-300">
                TTS Model
              </label>
              <select
                id="opt-tts-model"
                value={ttsModel}
                onChange={(e) => setTtsModel(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white"
              >
                <option value="gemini-3.8-flash-tts">gemini-3.8-flash-tts (Studio)</option>
                <option value="gemini-3.8-flash-lite-tts">gemini-3.8-flash-lite-tts (Fast/Lite)</option>
              </select>
            </div>

            <div>
              <label htmlFor="opt-tts-voice" className="block text-xs font-medium text-slate-300">
                Voice
              </label>
              <select
                id="opt-tts-voice"
                value={ttsVoice}
                onChange={(e) => setTtsVoice(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white"
              >
                {voices.map((v) => (
                  <option key={v.name} value={v.name}>
                    {v.name}
                    {v.gender ? ` (${v.gender})` : ""}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label htmlFor="opt-tts-style" className="block text-xs font-medium text-slate-300">
                Delivery Style
              </label>
              <input
                id="opt-tts-style"
                type="text"
                value={ttsStyle}
                onChange={(e) => setTtsStyle(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white"
              />
            </div>
          </div>
        )}
      </div>

      <div className="flex justify-end">
        <button
          type="submit"
          disabled={submitting}
          className="rounded-xl bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white shadow-lg shadow-blue-600/20 hover:bg-blue-500 disabled:opacity-60"
        >
          {submitting ? "Generating Plan..." : "Parse & Generate Plan"}
        </button>
      </div>
    </form>
  );
}
