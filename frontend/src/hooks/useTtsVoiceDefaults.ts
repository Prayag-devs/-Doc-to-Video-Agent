import { useEffect, useRef, useState } from "react";
import { DEFAULT_TTS_VOICES, listTtsVoices } from "../api/client";
import type { TtsVoiceInfo } from "../types";

export const TTS_STYLE_PRESETS = [
  "clear, calm, professional software walkthrough",
  "warm, confident executive product presentation",
  "crisp, upbeat technical demo narration",
  "slow, instructional step-by-step training voice",
] as const;

export function useTtsVoiceDefaults() {
  const [ttsModel, setTtsModelState] = useState("gemini-3.8-flash-tts");
  const [ttsVoice, setTtsVoiceState] = useState("Kore");
  const [ttsStyle, setTtsStyleState] = useState("clear, calm, professional software walkthrough");
  const [voices, setVoices] = useState<TtsVoiceInfo[]>(DEFAULT_TTS_VOICES);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const touched = useRef(false);

  useEffect(() => {
    let cancelled = false;
    void listTtsVoices()
      .then((res) => {
        if (cancelled) return;
        if (res.voices?.length) setVoices(res.voices);
        if (!touched.current) {
          if (res.default_model) setTtsModelState(res.default_model);
          if (res.default_voice) setTtsVoiceState(res.default_voice);
          if (res.default_style) setTtsStyleState(res.default_style);
        }
      })
      .catch(() => {
        // Keep built-in fallback list when backend is offline or stubbed
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const setTtsModel = (val: string) => {
    touched.current = true;
    setTtsModelState(val);
  };
  const setTtsVoice = (val: string) => {
    touched.current = true;
    setTtsVoiceState(val);
  };
  const setTtsStyle = (val: string) => {
    touched.current = true;
    setTtsStyleState(val);
  };

  return {
    ttsModel,
    ttsVoice,
    ttsStyle,
    voices,
    previewError,
    setTtsModel,
    setTtsVoice,
    setTtsStyle,
    setPreviewError,
  };
}
