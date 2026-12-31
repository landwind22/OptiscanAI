"use client";
import { useEffect, useRef, useState } from "react";
import { useAppStore } from "@/stores/app-store";
import { synthesizeVoiceSpeech } from "@/lib/api";
import { useToast } from "@/components/ui/toast-provider";

const PRIORITY_STYLES: Record<string, string> = {
  URGENT: "bg-red-50 text-red-900 border-red-300",
  EMERGENCY: "bg-red-100 text-red-950 border-red-500",
  ROUTINE: "bg-amber-50 text-amber-900 border-amber-300",
  FOLLOW_UP: "bg-emerald-50 text-emerald-900 border-emerald-300",
};

function ConfidenceBar({ value, threshold }: { value: number; threshold: number }) {
  const pct = Math.round(value * 100);
  const thresholdPct = Math.min(Math.max(Math.round(threshold * 100), 5), 95);
  const color = pct >= 80 ? "bg-red-600" : pct >= 50 ? "bg-amber-500" : "bg-teal-700";
  return (
    <div className="flex items-center gap-2">
      <div className="relative progress-track-tactile h-2.5 flex-1">
        <div className={`progress-fill-tactile ${color}`} style={{ width: `${pct}%` }} />
        <span
          className="absolute top-0 bottom-0 w-0.5 bg-slate-900/60"
          style={{ left: `${thresholdPct}%` }}
          title={`Threshold ${threshold.toFixed(2)}`}
          aria-hidden="true"
        />
      </div>
      <span className="text-xs font-bold font-mono w-10 text-right text-slate-800 tabular-nums">
        {pct}%
      </span>
    </div>
  );
}

export function ResultsPanel() {
  const { result } = useAppStore();
  const { notify } = useToast();
  const [speaking, setSpeaking] = useState(false);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const urlRef = useRef<string | null>(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      abortRef.current?.abort();
      audioRef.current?.pause();
      audioRef.current = null;
      if (urlRef.current) {
        URL.revokeObjectURL(urlRef.current);
        urlRef.current = null;
      }
      setSpeaking(false);
    };
  }, [result]);

  if (!result) return null;

  const { predictions, clinical, inference_ms, total_detected, threshold } = result;
  const fundusGate = result.fundus_gate;
  const oodWarning = result.ood_warning;
  const borderlineCount = predictions.filter((p) => Math.abs(p.probability - threshold) <= 0.1).length;

  const stopAudio = () => {
    abortRef.current?.abort();
    audioRef.current?.pause();
    audioRef.current = null;
    if (urlRef.current) {
      URL.revokeObjectURL(urlRef.current);
      urlRef.current = null;
    }
    setSpeaking(false);
  };

  const handleReadSummary = async () => {
    if (speaking) {
      stopAudio();
      return;
    }
    const topNames = predictions
      .slice(0, 3)
      .map((p) => `${p.name} at ${Math.round(p.probability * 100)} percent`)
      .join(", ");
    const summary = predictions.length
      ? `Screening found ${total_detected} condition${total_detected === 1 ? "" : "s"}. Top findings: ${topNames}. Referral priority: ${clinical.referral_priority}. Specialist confirmation required.`
      : `No retinal diseases detected above threshold. Referral priority: ${clinical.referral_priority}.`;
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    try {
      setSpeaking(true);
      const wavBlob = await synthesizeVoiceSpeech(summary, 1.0, "en-ug", ctrl.signal);
      if (abortRef.current !== ctrl || ctrl.signal.aborted || !mountedRef.current) {
        return;
      }
      const url = URL.createObjectURL(wavBlob);
      urlRef.current = url;
      const audio = new Audio(url);
      audioRef.current = audio;
      audio.onended = () => {
        if (audioRef.current === audio) stopAudio();
      };
      audio.onerror = () => {
        if (audioRef.current !== audio) return;
        stopAudio();
        notify("warning", "Audio playback failed", "Could not play synthesized speech.");
      };
      await audio.play();
    } catch (err) {
      if (abortRef.current !== ctrl) return;
      if ((err as Error).name !== "AbortError" && mountedRef.current) {
        notify("warning", "Local TTS unavailable", (err as Error).message);
      }
      stopAudio();
    }
  };

  return (
    <div className="space-y-3.5 animate-fade-in">
      {oodWarning?.flagged && (
        <div className="bg-red-50 border-2 border-red-300 rounded-2xl p-3.5 flex items-start gap-2.5" role="alert">
          <svg className="w-5 h-5 text-red-700 shrink-0 mt-0.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2.2}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-2.5L13.732 4c-.77-.833-1.964-.833-2.732 0L3.27 16.5c-.77.833.192 2.5 1.732 2.5z" />
          </svg>
          <div>
            <p className="text-sm font-bold text-red-950">Out-of-Distribution Warning</p>
            <p className="text-xs text-red-900 mt-0.5">{oodWarning.message}</p>
          </div>
        </div>
      )}

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
        <div className="card-tactile p-3 text-center tabular-nums">
          <div className="text-2xl font-extrabold text-teal-800">{total_detected}</div>
          <div className="text-xs text-slate-600 font-bold">Detected</div>
        </div>
        <div className="card-tactile p-3 text-center tabular-nums">
          <div className="text-2xl font-extrabold text-sky-800">
            {inference_ms}
            <span className="text-xs font-bold text-slate-600 ml-0.5">ms</span>
          </div>
          <div className="text-xs text-slate-600 font-bold">Inference</div>
        </div>
        <div className={`rounded-2xl border-2 p-3 text-center ${PRIORITY_STYLES[clinical.referral_priority] ?? "bg-slate-100 border-slate-300"}`}>
          <div className="text-base font-extrabold truncate">{clinical.referral_priority}</div>
          <div className="text-xs font-bold opacity-85">Priority</div>
        </div>
        {fundusGate && (
          <div
            className={`rounded-2xl border-2 p-3 text-center tabular-nums ${
              fundusGate.confidence >= 0.8
                ? "bg-emerald-50 border-emerald-300 text-emerald-950"
                : fundusGate.confidence >= 0.55
                  ? "bg-amber-50 border-amber-300 text-amber-950"
                  : "bg-red-50 border-red-300 text-red-950"
            }`}
          >
            <div className="text-2xl font-extrabold">{Math.round(fundusGate.confidence * 100)}%</div>
            <div className="text-xs font-bold opacity-85">Fundus Gate</div>
          </div>
        )}
      </div>

      <div className="flex flex-wrap gap-2">
        <button
          type="button"
          onClick={handleReadSummary}
          className={`btn-tactile text-xs min-h-[40px] py-1.5 px-3.5 ${speaking ? "btn-tactile-amber" : "btn-tactile-secondary"}`}
        >
          {speaking ? "Stop Summary Audio" : "Read Summary Aloud"}
        </button>
        <button
          type="button"
          onClick={() => document.getElementById("clinical-narrative-section")?.scrollIntoView({ behavior: "smooth" })}
          className="btn-tactile btn-tactile-secondary text-xs min-h-[40px] py-1.5 px-3.5"
        >
          AI Narrative
        </button>
        <button
          type="button"
          onClick={() => document.getElementById("explainability-section")?.scrollIntoView({ behavior: "smooth" })}
          className="btn-tactile btn-tactile-secondary text-xs min-h-[40px] py-1.5 px-3.5"
        >
          Explainability
        </button>
      </div>

      {borderlineCount > 0 && (
        <div className="rounded-2xl border-2 border-amber-300 bg-amber-50 px-3.5 py-2.5 text-xs font-medium text-amber-950 flex items-center gap-2">
          <svg className="w-4 h-4 text-amber-700 shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2.2}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
          </svg>
          <span>
            <strong>Uncertainty cue:</strong> {borderlineCount} finding(s) fall within ±10% of the{" "}
            <span className="font-mono tabular-nums">{threshold.toFixed(2)}</span> threshold — inspect heatmaps closely before deciding.
          </span>
        </div>
      )}

      <div className="card-tactile">
        <div className="px-4 py-3 bg-slate-50 border-b-2 border-slate-200 flex items-center justify-between">
          <h3 className="font-bold text-sm text-slate-900">Top Predictions</h3>
          <span className="text-xs text-slate-600 font-mono tabular-nums">threshold: {threshold.toFixed(2)}</span>
        </div>
        {predictions.length > 0 ? (
          <div className="divide-y divide-slate-200">
            {predictions.map((p, i) => {
              const isBorderline = Math.abs(p.probability - threshold) <= 0.1;
              return (
                <div key={p.code} className="px-4 py-3 flex items-center gap-3">
                  <span className="w-6 h-6 rounded-full bg-teal-100 text-teal-900 border border-teal-300 text-xs flex items-center justify-center font-bold shrink-0 tabular-nums">
                    {i + 1}
                  </span>
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-1.5 min-w-0">
                      <span className="font-bold text-sm text-slate-900 truncate">{p.name}</span>
                      {isBorderline && (
                        <span className="text-xs font-bold px-2 py-0.5 rounded-full bg-amber-100 text-amber-900 border border-amber-300 shrink-0">
                          Borderline
                        </span>
                      )}
                    </div>
                    <div className="text-xs text-slate-600 font-mono">{p.code}</div>
                  </div>
                  <div className="w-24 sm:w-32 shrink-0">
                    <ConfidenceBar value={p.probability} threshold={threshold} />
                  </div>
                  <span
                    className={`hidden sm:inline-block text-xs px-2.5 py-0.5 rounded-full font-bold border shrink-0 ${
                      p.confidence === "high"
                        ? "bg-red-50 text-red-900 border-red-300"
                        : p.confidence === "medium"
                          ? "bg-amber-50 text-amber-900 border-amber-300"
                          : "bg-emerald-50 text-emerald-900 border-emerald-300"
                    }`}
                  >
                    {p.confidence}
                  </span>
                </div>
              );
            })}
          </div>
        ) : (
          <div className="px-4 py-8 text-center text-slate-600 text-sm font-medium">
            No diseases detected above threshold
          </div>
        )}
      </div>

      <div className="bg-amber-50 border-2 border-amber-300 rounded-2xl p-3 flex items-start gap-2.5">
        <svg className="w-4 h-4 text-amber-700 shrink-0 mt-0.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2.2}>
          <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-2.5L13.732 4c-.77-.833-1.964-.833-2.732 0L3.27 16.5c-.77.833.192 2.5 1.732 2.5z" />
        </svg>
        <p className="text-xs text-amber-950 leading-relaxed">
          AI-assisted screening result. All findings require confirmation by a qualified ophthalmologist.
          Triage priority: <strong>{clinical.referral_priority}</strong>.
        </p>
      </div>
    </div>
  );
}
