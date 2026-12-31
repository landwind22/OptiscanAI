"use client";
import { useEffect, useRef, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import {
  agenticScreenImage,
  searchOfflineGuidelines,
  type AgenticScreenResponse,
  type OfflineSearchResponse,
} from "@/lib/api";
import { useAppStore } from "@/stores/app-store";
import { useToast } from "@/components/ui/toast-provider";

interface ClinicalNarrativePanelProps {
  onNarrativeReady?: (report: AgenticScreenResponse) => void;
}

export function ClinicalNarrativePanel({ onNarrativeReady }: ClinicalNarrativePanelProps) {
  const { imageFile, result, threshold } = useAppStore();
  const { notify } = useToast();
  const [transcript, setTranscript] = useState("");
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

  const report = reportState && reportState.resultRef === result ? reportState.data : null;
  const ragResult = ragState && ragState.resultRef === result ? ragState.data : null;
  const defaultQuery = result?.predictions?.[0]?.name
    ? `${result.predictions[0].name} referral management`
    : "";
  const guidelineQuery =
    guidelineInput && guidelineInput.resultRef === result ? guidelineInput.value : defaultQuery;

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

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
      notify(
        "success",
        "AI clinical report ready",
        `Generated via ${data.report.narrative_source}${data.report.llm_model ? ` (${data.report.llm_model})` : ""}.`,
      );
    },
    onError: (err: Error) => {
      if (err.name === "AbortError") return;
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
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 sm:gap-6">
      <section className="card-tactile flex flex-col">
        <div className="px-4 sm:px-5 py-3.5 bg-slate-50 border-b-2 border-slate-200 flex items-center justify-between gap-2">
          <h3 className="font-bold text-sm text-slate-900">AI Clinical Narrative</h3>
          <span className="text-xs font-bold px-2.5 py-1 rounded-full bg-teal-100 text-teal-900 border border-teal-300">
            EU AI Act Art. 50
          </span>
        </div>

        <div className="p-4 sm:p-5 space-y-4 flex-1 flex flex-col">
          <div>
            <label htmlFor="patient-history-input" className="block text-xs font-bold text-slate-700 mb-1.5">
              Optional patient symptoms or history (incorporated into report)
            </label>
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
                Synthesizing findings with the configured clinical LLM chain (local CPU models may take up to ~60s).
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

              <div className="flex items-center justify-between gap-2 pt-1">
                <span className="text-xs font-medium text-slate-600">
                  AI-assisted screening summary — specialist confirmation required.
                </span>
                <button type="button" onClick={handleCopy} className="btn-tactile btn-tactile-secondary text-xs min-h-[38px] py-1.5 px-3">
                  Copy Report
                </button>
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
              weights, comorbidity links, and referral triage protocols — runs offline with zero
              external API calls.
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
