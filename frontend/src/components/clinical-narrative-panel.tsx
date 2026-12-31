"use client";
import { useEffect, useRef, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import {
  agenticScreenImage,
  searchOfflineGuidelines,
  synthesizeVoiceSpeech,
  transcribeVoiceAudio,
  type AgenticScreenResponse,
  type OfflineSearchResponse,
} from "@/lib/api";
import { useAppStore } from "@/stores/app-store";
import { useToast } from "@/components/ui/toast-provider";
import { playCue } from "@/lib/sound-cues";

interface ClinicalNarrativePanelProps {
  onNarrativeReady?: (report: AgenticScreenResponse) => void;
}

function encodeWav16k(chunks: Float32Array[], srcRate: number): Blob {
  const totalLen = chunks.reduce((acc, c) => acc + c.length, 0);
  const merged = new Float32Array(totalLen);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.length;
  }
  const targetRate = 16000;
  let samples = merged;
  if (srcRate !== targetRate && merged.length > 0) {
    const ratio = srcRate / targetRate;
    const outLen = Math.max(1, Math.round(merged.length / ratio));
    const resampled = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const idx = i * ratio;
      const i0 = Math.floor(idx);
      const i1 = Math.min(i0 + 1, merged.length - 1);
      resampled[i] = merged[i0] * (1 - (idx - i0)) + merged[i1] * (idx - i0);
    }
    samples = resampled;
  }
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buf);
  const writeStr = (pos: number, str: string) => {
    for (let i = 0; i < str.length; i++) view.setUint8(pos + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, targetRate, true);
  view.setUint32(28, targetRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buf], { type: "audio/wav" });
}

export function ClinicalNarrativePanel({ onNarrativeReady }: ClinicalNarrativePanelProps) {
  const { imageFile, result, threshold } = useAppStore();
  const { notify } = useToast();
  const [transcript, setTranscript] = useState("");
  const [isRecording, setIsRecording] = useState(false);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [reportState, setReportState] = useState<{
    resultRef: unknown;
    data: AgenticScreenResponse;
  } | null>(null);
  const [guidelineInput, setGuidelineInput] = useState<{
    resultRef: unknown;
    value: string;
  } | null>(null);
  const [ragState, setRagState] = useState<{
    resultRef: unknown;
    data: OfflineSearchResponse;
  } | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const audioAbortRef = useRef<AbortController | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const audioUrlRef = useRef<string | null>(null);
  const recCtxRef = useRef<AudioContext | null>(null);
  const recProcRef = useRef<ScriptProcessorNode | null>(null);
  const recStreamRef = useRef<MediaStream | null>(null);
  const recChunksRef = useRef<Float32Array[]>([]);
  const recStartingRef = useRef(false);
  const recTimerRef = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const mountedRef = useRef(true);

  const report = reportState && reportState.resultRef === result ? reportState.data : null;
  const ragResult = ragState && ragState.resultRef === result ? ragState.data : null;
  const defaultQuery = result?.predictions?.[0]?.name
    ? `${result.predictions[0].name} referral management`
    : "";
  const guidelineQuery =
    guidelineInput && guidelineInput.resultRef === result ? guidelineInput.value : defaultQuery;

  const stopAudio = () => {
    audioAbortRef.current?.abort();
    audioRef.current?.pause();
    audioRef.current = null;
    if (audioUrlRef.current) {
      URL.revokeObjectURL(audioUrlRef.current);
      audioUrlRef.current = null;
    }
    setIsSpeaking(false);
  };

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      clearTimeout(recTimerRef.current);
      abortRef.current?.abort();
      audioAbortRef.current?.abort();
      audioRef.current?.pause();
      if (audioUrlRef.current) URL.revokeObjectURL(audioUrlRef.current);
      recProcRef.current?.disconnect();
      recStreamRef.current?.getTracks().forEach((t) => t.stop());
      recCtxRef.current?.close().catch(() => {});
    };
  }, []);

  useEffect(() => {
    return () => {
      audioAbortRef.current?.abort();
      audioRef.current?.pause();
      audioRef.current = null;
      if (audioUrlRef.current) {
        URL.revokeObjectURL(audioUrlRef.current);
        audioUrlRef.current = null;
      }
      setIsSpeaking(false);
    };
  }, [result]);

  const narrativeMutation = useMutation({
    mutationFn: async () => {
      if (!imageFile || !result) throw new Error("Upload a fundus image first.");
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      const targetResult = result;
      const data = await agenticScreenImage(imageFile, threshold, transcript, ctrl.signal);
      return { targetResult, data };
    },
    onSuccess: ({ targetResult, data }) => {
      if (useAppStore.getState().result !== targetResult) return;
      setReportState({ resultRef: targetResult, data });
      onNarrativeReady?.(data);
      const priority = data.report.referral_priority;
      if (priority !== "EMERGENCY" && priority !== "URGENT") {
        playCue("complete");
      }
      notify(
        "success",
        "AI clinical report ready",
        `Generated via ${data.report.narrative_source}${data.report.llm_model ? ` (${data.report.llm_model})` : ""}.`,
      );
    },
    onError: (err: Error) => {
      if (err.name === "AbortError") return;
      playCue("attention");
      notify("error", "Report generation failed", err.message);
    },
  });

  const ragMutation = useMutation({
    mutationFn: async (query: string) => {
      const targetResult = result;
      const data = await searchOfflineGuidelines(query, 3, 0.25);
      return { targetResult, data };
    },
    onSuccess: ({ targetResult, data }) => {
      if (useAppStore.getState().result !== targetResult) return;
      setRagState({ resultRef: targetResult, data });
      if (data.result_count === 0) {
        notify("info", "No guideline matches", "Try broader clinical terminology.");
      }
    },
    onError: (err: Error) => {
      notify("warning", "Offline guideline lookup unavailable", err.message);
    },
  });

  if (!result || !imageFile) return null;

  const rep = report?.report;

  const stopAndTranscribeDictation = async () => {
    clearTimeout(recTimerRef.current);
    recTimerRef.current = undefined;
    if (!recCtxRef.current && !recStreamRef.current) return;
    recProcRef.current?.disconnect();
    recProcRef.current = null;
    const srcRate = recCtxRef.current?.sampleRate ?? 16000;
    recStreamRef.current?.getTracks().forEach((t) => t.stop());
    recStreamRef.current = null;
    await recCtxRef.current?.close().catch(() => {});
    recCtxRef.current = null;
    if (mountedRef.current) setIsRecording(false);
    const wavBlob = encodeWav16k(recChunksRef.current, srcRate);
    recChunksRef.current = [];
    if (!mountedRef.current) return;
    try {
      setIsTranscribing(true);
      const res = await transcribeVoiceAudio(wavBlob, "en");
      if (!mountedRef.current) return;
      if (res.text.trim()) {
        setTranscript((prev) => (prev.trim() ? `${prev.trim()} ${res.text.trim()}` : res.text.trim()));
        playCue("step");
        notify("success", "Dictation transcribed", `Transcribed locally via ${res.backend}.`);
      } else {
        notify("info", "No speech detected", "Try speaking closer to the microphone.");
      }
    } catch (err) {
      if (mountedRef.current) {
        notify("warning", "Local transcription failed", (err as Error).message);
      }
    } finally {
      if (mountedRef.current) setIsTranscribing(false);
    }
  };

  const handleToggleDictation = async () => {
    if (isRecording) {
      await stopAndTranscribeDictation();
      return;
    }
    if (recStartingRef.current) return;
    recStartingRef.current = true;

    let stream: MediaStream | null = null;
    let ctx: AudioContext | null = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } });
      if (!mountedRef.current) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      ctx = new AudioContext();
      const src = ctx.createMediaStreamSource(stream);
      const proc = ctx.createScriptProcessor(4096, 1, 1);
      recChunksRef.current = [];
      proc.onaudioprocess = (ev) => {
        recChunksRef.current.push(new Float32Array(ev.inputBuffer.getChannelData(0)));
      };
      src.connect(proc);
      proc.connect(ctx.destination);
      recStreamRef.current = stream;
      recCtxRef.current = ctx;
      recProcRef.current = proc;
      setIsRecording(true);
      recTimerRef.current = setTimeout(() => {
        notify("info", "Dictation capped at 30 seconds", "Transcribing captured audio.");
        void stopAndTranscribeDictation();
      }, 30_000);
    } catch {
      stream?.getTracks().forEach((t) => t.stop());
      ctx?.close().catch(() => {});
      if (mountedRef.current) {
        notify("error", "Microphone unavailable", "Grant microphone permission to dictate patient history.");
      }
    } finally {
      recStartingRef.current = false;
    }
  };

  const handleReadReport = async () => {
    if (!rep) return;
    if (isSpeaking) {
      stopAudio();
      return;
    }
    try {
      setIsSpeaking(true);
      const ctrl = new AbortController();
      audioAbortRef.current = ctrl;
      const wavBlob = await synthesizeVoiceSpeech(rep.clinical_narrative.slice(0, 1100), 1.0, "en-ug", ctrl.signal);
      const url = URL.createObjectURL(wavBlob);
      audioUrlRef.current = url;
      const audio = new Audio(url);
      audioRef.current = audio;
      audio.onended = stopAudio;
      audio.onerror = () => {
        stopAudio();
        notify("warning", "Audio playback failed", "Could not play synthesized speech.");
      };
      await audio.play();
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        notify("warning", "Local TTS unavailable", (err as Error).message);
      }
      stopAudio();
    }
  };

  const handleCopy = async () => {
    if (!rep) return;
    try {
      await navigator.clipboard.writeText(rep.clinical_narrative);
      notify("success", "Copied report", "Clinical narrative copied to clipboard.");
    } catch {
      notify("error", "Copy failed", "Select the text manually to copy.");
    }
  };

  return (
    <div id="clinical-narrative-section" className="grid grid-cols-1 lg:grid-cols-2 gap-4 sm:gap-6">
      <section className="card-tactile flex flex-col">
        <div className="px-4 sm:px-5 py-3.5 bg-slate-50 border-b-2 border-slate-200 flex items-center justify-between gap-2">
          <h3 className="font-bold text-sm text-slate-900">AI Clinical Narrative</h3>
          <span className="text-xs font-bold px-2.5 py-1 rounded-full bg-teal-100 text-teal-900 border border-teal-300">
            EU AI Act Art. 50
          </span>
        </div>

        <div className="p-4 sm:p-5 space-y-4 flex-1 flex flex-col">
          <div>
            <div className="flex items-center justify-between gap-2 mb-1.5">
              <label htmlFor="patient-history-input" className="block text-xs font-bold text-slate-700">
                Optional patient symptoms or history
              </label>
              <button
                type="button"
                onClick={handleToggleDictation}
                disabled={isTranscribing}
                className={`btn-tactile text-xs min-h-[34px] py-1 px-2.5 ${
                  isRecording ? "btn-tactile-danger" : "btn-tactile-secondary"
                }`}
              >
                {isTranscribing ? "Transcribing..." : isRecording ? "Stop Dictation" : "Dictate History"}
              </button>
            </div>
            <textarea
              id="patient-history-input"
              rows={2}
              value={transcript}
              onChange={(e) => setTranscript(e.target.value)}
              placeholder="e.g., Diabetes for 10 years, blurry vision in right eye"
              className="w-full rounded-xl border-2 border-slate-300 px-3 py-2 text-sm text-slate-900 placeholder:text-slate-500 focus:border-teal-700 focus:outline-none"
            />
          </div>

          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => narrativeMutation.mutate()}
              disabled={narrativeMutation.isPending}
              className="btn-tactile btn-tactile-primary flex-1 sm:flex-none"
            >
              {narrativeMutation.isPending ? (
                <>
                  <svg className="w-4 h-4 animate-spin" fill="none" viewBox="0 0 24 24" aria-hidden="true">
                    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                    <path className="opacity-90" fill="currentColor" d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z" />
                  </svg>
                  Generating Report...
                </>
              ) : (
                <>
                  <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2.2}>
                    <path strokeLinecap="round" strokeLinejoin="round" d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
                  </svg>
                  {rep ? "Regenerate Report" : "Generate Clinical Report"}
                </>
              )}
            </button>
            {narrativeMutation.isPending && (
              <button
                type="button"
                onClick={() => abortRef.current?.abort()}
                className="btn-tactile btn-tactile-secondary"
              >
                Cancel
              </button>
            )}
          </div>

          {narrativeMutation.isPending && (
            <div className="space-y-2 rounded-xl bg-slate-50 border border-slate-200 p-3.5" aria-live="polite">
              <div className="skeleton h-3.5 w-3/4" />
              <div className="skeleton h-3.5 w-full" />
              <div className="skeleton h-3.5 w-5/6" />
              <p className="text-xs font-medium text-slate-600 pt-1">
                Synthesizing clinical narrative...
              </p>
            </div>
          )}

          {narrativeMutation.isError && narrativeMutation.error.name !== "AbortError" && (
            <div className="rounded-xl border-2 border-red-300 bg-red-50 p-3 text-xs font-medium text-red-900">
              {narrativeMutation.error.message}
            </div>
          )}

          {rep && (
            <div className="space-y-3 animate-fade-in">
              <div className="flex flex-wrap gap-1.5">
                <span className="text-xs font-bold px-2.5 py-1 rounded-full bg-slate-100 text-slate-800 border border-slate-300">
                  Source: {rep.narrative_source}
                </span>
                {rep.llm_model && (
                  <span className="text-xs font-bold px-2.5 py-1 rounded-full bg-teal-50 text-teal-900 border border-teal-300 font-mono">
                    {rep.llm_model}
                  </span>
                )}
                <span
                  className={`text-xs font-bold px-2.5 py-1 rounded-full border ${
                    rep.guardrail_violations.length === 0
                      ? "bg-emerald-50 text-emerald-900 border-emerald-300"
                      : "bg-amber-50 text-amber-900 border-amber-300"
                  }`}
                >
                  Guardrails: {rep.guardrail_violations.length === 0 ? "Clean" : `${rep.guardrail_violations.length} sanitized`}
                </span>
              </div>

              <div className="rounded-xl bg-slate-50 border border-slate-200 p-3.5 text-sm text-slate-900 leading-relaxed whitespace-pre-line">
                {rep.clinical_narrative}
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                <span className="text-xs font-medium text-slate-600">
                  AI-assisted screening summary — specialist confirmation required.
                </span>
                <div className="flex gap-2">
                  <button
                    type="button"
                    onClick={handleReadReport}
                    className={`btn-tactile text-xs min-h-[38px] py-1.5 px-3 ${isSpeaking ? "btn-tactile-amber" : "btn-tactile-secondary"}`}
                  >
                    {isSpeaking ? "Stop Audio" : "Read Aloud"}
                  </button>
                  <button type="button" onClick={handleCopy} className="btn-tactile btn-tactile-secondary text-xs min-h-[38px] py-1.5 px-3">
                    Copy Report
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>
      </section>

      <section className="card-tactile flex flex-col">
        <div className="px-4 sm:px-5 py-3.5 bg-slate-50 border-b-2 border-slate-200 flex items-center justify-between gap-2">
          <h3 className="font-bold text-sm text-slate-900">Offline Clinical Guidelines</h3>
          <span className="text-xs font-bold px-2.5 py-1 rounded-full bg-sky-100 text-sky-900 border border-sky-300 font-mono">
            bge-m3-q8_0
          </span>
        </div>

        <div className="p-4 sm:p-5 space-y-4 flex-1 flex flex-col">
          <form
            className="flex flex-col sm:flex-row gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              if (guidelineQuery.trim()) ragMutation.mutate(guidelineQuery.trim());
            }}
          >
            <input
              type="text"
              value={guidelineQuery}
              onChange={(e) => setGuidelineInput({ resultRef: result, value: e.target.value })}
              placeholder="Search Uganda MOH protocols, disease staging..."
              aria-label="Search offline clinical guidelines"
              className="flex-1 min-h-[44px] rounded-xl border-2 border-slate-300 px-3 text-sm text-slate-900 placeholder:text-slate-500 focus:border-teal-700 focus:outline-none"
            />
            <button
              type="submit"
              disabled={ragMutation.isPending || !guidelineQuery.trim()}
              className="btn-tactile btn-tactile-secondary shrink-0"
            >
              {ragMutation.isPending ? "Searching..." : "Search"}
            </button>
          </form>

          {ragMutation.isPending && (
            <div className="space-y-2.5">
              <div className="skeleton h-16 w-full" />
              <div className="skeleton h-16 w-full" />
            </div>
          )}

          {ragResult && !ragMutation.isPending && (
            <div className="space-y-2.5 animate-fade-in">
              <div className="flex items-center justify-between text-xs font-medium text-slate-600">
                <span>{ragResult.result_count} matching reference(s)</span>
                <span className="font-mono">embedder: {ragResult.embedder_type}</span>
              </div>
              {ragResult.results.length > 0 ? (
                <div className="divide-y divide-slate-200 rounded-xl bg-slate-50 border border-slate-200 overflow-hidden">
                  {ragResult.results.map((item) => (
                    <article key={item.passage_id} className="p-3 space-y-1">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-bold text-slate-900 font-mono truncate">
                          {item.passage_id}
                        </span>
                        <span className="text-xs font-bold text-teal-800 tabular-nums shrink-0">
                          {(item.score * 100).toFixed(0)}% match
                        </span>
                      </div>
                      <p className="text-xs text-slate-700 leading-relaxed">{item.text}</p>
                    </article>
                  ))}
                </div>
              ) : (
                <p className="text-xs text-slate-600 py-4 text-center">
                  No matching clinical passages found above the similarity threshold.
                </p>
              )}
            </div>
          )}

          {!ragResult && !ragMutation.isPending && (
            <div className="rounded-xl bg-slate-50 border border-slate-200 p-4 text-xs text-slate-600 leading-relaxed">
              Query the local vectorized knowledge base of 45 retinal diseases, Uganda prevalence
              weights, comorbidity links, and referral triage protocols.
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
