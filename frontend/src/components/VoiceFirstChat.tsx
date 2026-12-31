"use client";

import { useEffect, useRef, useCallback, useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import { fetchVoiceStatus } from "@/lib/api";
import { useVoiceStore, type VoiceMode } from "@/stores/voice-store";
import { useVoiceWebSocket } from "@/hooks/useVoiceWebSocket";
import { VoiceVisionMode } from "@/components/VoiceVisionMode";

const LANGUAGES = [
  { code: "en-ug", label: "English (UG)" },
  { code: "lg", label: "Luganda" },
  { code: "sw", label: "Swahili" },
] as const;

function WaveformCanvas({ waveformData, mode }: { waveformData: Float32Array; mode: VoiceMode }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const rafRef = useRef<number>(0);
  const phaseRef = useRef(0);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const draw = () => {
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      if (rect.width === 0 || rect.height === 0) {
        rafRef.current = requestAnimationFrame(draw);
        return;
      }
      const targetW = Math.round(rect.width * dpr);
      const targetH = Math.round(rect.height * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const w = rect.width;
      const h = rect.height;
      const centerY = h / 2;
      ctx.clearRect(0, 0, w, h);

      ctx.strokeStyle = mode === "speaking" ? "#0284c7" : mode === "processing" ? "#b45309" : "#0f766e";
      ctx.lineWidth = 2.5;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";

      const isActive = mode === "listening" || mode === "speaking";
      phaseRef.current += isActive ? 0.06 : 0.02;

      ctx.beginPath();
      const points = waveformData.length || 128;
      const sliceWidth = w / points;
      for (let i = 0; i < points; i++) {
        const x = i * sliceWidth;
        const amp =
          mode === "listening"
            ? (waveformData[i] ?? 0) * h * 1.8
            : mode === "speaking"
              ? Math.sin(phaseRef.current + (i / points) * Math.PI * 4) * h * 0.2
              : mode === "processing"
                ? Math.sin(phaseRef.current * 2 + (i / points) * Math.PI * 6) * h * 0.08
                : Math.sin(phaseRef.current + (i / points) * Math.PI * 2) * h * 0.04;
        const y = centerY + amp;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      rafRef.current = requestAnimationFrame(draw);
    };

    draw();
    return () => cancelAnimationFrame(rafRef.current);
  }, [waveformData, mode]);

  return <canvas ref={canvasRef} className="w-full h-20 sm:h-24" aria-hidden="true" />;
}

function VoiceChatPanel({ onOpenCamera }: { onOpenCamera: () => void }) {
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const voiceStatus = useQuery({
    queryKey: ["voice-status"],
    queryFn: fetchVoiceStatus,
    refetchInterval: 20_000,
  });

  const {
    mode,
    waveformData,
    messages,
    responseChunks,
    offlineQueue,
    settings,
    updateSettings,
    resetConversation,
  } = useVoiceStore();

  const {
    isConnected,
    isListening,
    isOffline,
    lastError,
    partialTranscript,
    startListening,
    stopListening,
  } = useVoiceWebSocket();

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, responseChunks.length]);

  const handleMicPress = useCallback(async () => {
    if (mode === "listening" || isListening) {
      stopListening();
    } else {
      await startListening();
    }
  }, [mode, isListening, startListening, stopListening]);

  const micButtonClass = useMemo(() => {
    if (mode === "listening") return "btn-tactile btn-tactile-primary rounded-full w-20 h-20";
    if (mode === "processing") return "btn-tactile btn-tactile-amber rounded-full w-20 h-20";
    if (mode === "speaking") return "btn-tactile btn-tactile-secondary rounded-full w-20 h-20 border-sky-600 text-sky-800";
    return "btn-tactile btn-tactile-secondary rounded-full w-20 h-20";
  }, [mode]);

  const vs = voiceStatus.data;
  const asrLabel = voiceStatus.isError ? "offline" : vs?.asr_backend ?? "loading";
  const ttsLabel = voiceStatus.isError ? "offline" : vs?.tts_backend ?? "loading";

  return (
    <div className="space-y-5 animate-fade-in">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-extrabold text-slate-900 tracking-tight">Local Voice Assistant</h1>
          <p className="text-sm text-slate-600 mt-0.5">
            On-device whisper.cpp speech recognition and Piper neural speech synthesis
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button type="button" onClick={onOpenCamera} className="btn-tactile btn-tactile-secondary text-xs">
            Camera Mode
          </button>
          <button type="button" onClick={resetConversation} className="btn-tactile btn-tactile-secondary text-xs">
            Clear Chat
          </button>
        </div>
      </div>

      <div className="card-tactile px-4 py-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <span
            className={`inline-flex items-center gap-1.5 text-xs font-bold px-3 py-1 rounded-full border ${
              isConnected
                ? "bg-emerald-50 text-emerald-900 border-emerald-300"
                : isOffline
                  ? "bg-amber-50 text-amber-900 border-amber-300"
                  : "bg-red-50 text-red-900 border-red-300"
            }`}
          >
            <span className={`w-2 h-2 rounded-full ${isConnected ? "bg-emerald-600" : isOffline ? "bg-amber-600" : "bg-red-600"}`} />
            {isConnected ? "Stream Connected" : isOffline ? `Offline (${offlineQueue.length} queued)` : "Reconnecting"}
          </span>
          <span
            className={`text-xs font-bold px-3 py-1 rounded-full border font-mono ${
              voiceStatus.isError
                ? "bg-red-50 text-red-900 border-red-300"
                : vs?.asr_loaded
                  ? "bg-teal-50 text-teal-900 border-teal-300"
                  : "bg-amber-50 text-amber-900 border-amber-300"
            }`}
          >
            ASR: {asrLabel}
          </span>
          <span
            className={`text-xs font-bold px-3 py-1 rounded-full border font-mono ${
              voiceStatus.isError
                ? "bg-red-50 text-red-900 border-red-300"
                : vs?.tts_loaded
                  ? "bg-sky-50 text-sky-900 border-sky-300"
                  : "bg-amber-50 text-amber-900 border-amber-300"
            }`}
          >
            TTS: {ttsLabel}
          </span>
        </div>

        <label className="flex items-center gap-2 text-xs font-bold text-slate-700">
          <span>Language</span>
          <select
            value={settings.language}
            onChange={(e) => updateSettings({ language: e.target.value })}
            className="min-h-[38px] rounded-xl border-2 border-slate-300 bg-white px-2.5 text-xs font-bold text-slate-900 focus:border-teal-700"
          >
            {LANGUAGES.map((lang) => (
              <option key={lang.code} value={lang.code}>
                {lang.label}
              </option>
            ))}
          </select>
        </label>
      </div>

      {lastError && (
        <div className="rounded-2xl border-2 border-red-300 bg-red-50 p-3.5 text-xs font-bold text-red-950 animate-shake-gentle" role="alert">
          {lastError}
        </div>
      )}

      <section className="card-tactile flex flex-col min-h-[420px]">
        <div
          className="flex-1 overflow-y-auto p-4 sm:p-5 space-y-3 max-h-[46dvh]"
          role="log"
          aria-label="Voice conversation log"
        >
          {messages.length === 0 && mode === "idle" && (
            <div className="py-12 text-center space-y-2">
              <p className="text-sm font-bold text-slate-800">Ready for local voice screening</p>
              <p className="text-xs text-slate-600 max-w-sm mx-auto">
                Tap the microphone button below to dictate patient symptoms using quantized whisper.cpp (GGML).
                Responses are read back locally using Piper neural TTS.
              </p>
            </div>
          )}

          {messages.map((msg) => (
            <div key={msg.id} className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}>
              <div
                className={`max-w-[85%] rounded-2xl px-4 py-2.5 text-sm leading-relaxed border-2 ${
                  msg.role === "user"
                    ? "bg-teal-700 text-white border-teal-800"
                    : "bg-slate-50 text-slate-900 border-slate-200"
                }`}
              >
                {msg.text}
              </div>
            </div>
          ))}

          {mode === "speaking" && responseChunks.length > 0 && (
            <div className="flex justify-start">
              <div className="max-w-[85%] rounded-2xl px-4 py-2.5 text-sm bg-sky-50 text-sky-950 border-2 border-sky-300">
                {responseChunks.join("")}
              </div>
            </div>
          )}

          {partialTranscript && mode === "listening" && (
            <div className="flex justify-end">
              <div className="max-w-[85%] rounded-2xl px-4 py-2 text-xs italic bg-teal-50 text-teal-900 border border-teal-300">
                {partialTranscript}
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        <div className="border-t-2 border-slate-200 bg-slate-50 p-4 flex flex-col items-center gap-3">
          <div className="w-full max-w-md">
            <WaveformCanvas waveformData={waveformData} mode={mode} />
          </div>
          <button
            type="button"
            onClick={handleMicPress}
            disabled={mode === "processing"}
            className={micButtonClass}
            aria-label={mode === "listening" ? "Stop listening" : "Start voice input"}
            aria-pressed={mode === "listening"}
          >
            {mode === "processing" ? (
              <svg className="w-7 h-7 animate-spin" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                <path className="opacity-90" fill="currentColor" d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z" />
              </svg>
            ) : (
              <svg className="w-7 h-7" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2.2} aria-hidden="true">
                <path strokeLinecap="round" strokeLinejoin="round" d="M12 1a3 3 0 00-3 3v8a3 3 0 006 0V4a3 3 0 00-3-3z" />
                <path strokeLinecap="round" strokeLinejoin="round" d="M19 10v2a7 7 0 01-14 0v-2M12 19v4m-4 0h8" />
              </svg>
            )}
          </button>
          <p className="text-xs font-bold text-slate-700" aria-live="polite">
            {mode === "listening"
              ? "Listening (16 kHz PCM16) — tap to finish"
              : mode === "processing"
                ? "Transcribing locally with whisper.cpp..."
                : mode === "speaking"
                  ? "Speaking locally with Piper TTS..."
                  : "Tap microphone to speak"}
          </p>
        </div>
      </section>
    </div>
  );
}

export function VoiceFirstChat() {
  const { voiceVisionState, toggleVoiceVision } = useVoiceStore();

  if (voiceVisionState === "voice-vision") {
    return (
      <div className="space-y-4">
        <div className="flex items-center justify-between gap-3">
          <h1 className="text-2xl font-extrabold text-slate-900 tracking-tight">Voice + Camera Screening</h1>
          <button type="button" onClick={toggleVoiceVision} className="btn-tactile btn-tactile-secondary text-xs">
            Back to Voice Chat
          </button>
        </div>
        <div className="card-tactile h-[70dvh]">
          <VoiceVisionMode />
        </div>
      </div>
    );
  }

  return <VoiceChatPanel onOpenCamera={toggleVoiceVision} />;
}
