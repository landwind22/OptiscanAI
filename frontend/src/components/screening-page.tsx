"use client";
import { useState } from "react";
import { useAppStore } from "@/stores/app-store";
import { ImageUpload } from "@/components/image-upload";
import { ResultsPanel } from "@/components/results-panel";
import { ClinicalReasoning } from "@/components/clinical-reasoning";
import { ProbabilityChart } from "@/components/probability-chart";
import { ExplainabilityPanel } from "@/components/explainability-panel";
import { KnowledgeGraphPanel } from "@/components/knowledge-graph-panel";
import { ScreeningStepper } from "@/components/screening-stepper";
import { ClinicalNarrativePanel } from "@/components/clinical-narrative-panel";

function ScreeningSettings() {
  const { threshold, setThreshold, topK, setTopK } = useAppStore();

  return (
    <div className="card-tactile p-4 space-y-3">
      <h2 className="text-sm font-bold text-slate-900">Screening Parameters</h2>
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        <div>
          <label className="text-xs font-bold text-slate-700 flex justify-between mb-1.5">
            <span>Detection Threshold</span>
            <span className="text-teal-800 font-mono tabular-nums">{threshold.toFixed(2)}</span>
          </label>
          <input
            type="range"
            min={0.1}
            max={0.9}
            step={0.05}
            value={threshold}
            onChange={(e) => setThreshold(parseFloat(e.target.value))}
            className="w-full accent-teal-700 h-2"
            aria-label={`Detection threshold: ${threshold.toFixed(2)}`}
          />
          <div className="flex justify-between text-xs text-slate-600 font-medium mt-1">
            <span>More Sensitive</span>
            <span>More Specific</span>
          </div>
        </div>
        <div>
          <label className="text-xs font-bold text-slate-700 flex justify-between mb-1.5">
            <span>Top K Predictions</span>
            <span className="text-teal-800 font-mono tabular-nums">{topK}</span>
          </label>
          <input
            type="range"
            min={3}
            max={15}
            step={1}
            value={topK}
            onChange={(e) => setTopK(parseInt(e.target.value, 10))}
            className="w-full accent-teal-700 h-2"
            aria-label={`Top K predictions: ${topK}`}
          />
        </div>
      </div>
    </div>
  );
}

export function ScreeningPage() {
  const { imageFile, result } = useAppStore();
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [gateFailed, setGateFailed] = useState(false);
  const [narrativeResultRef, setNarrativeResultRef] = useState<unknown>(null);
  const hasNarrative = Boolean(result && narrativeResultRef === result);

  return (
    <div className="space-y-5 sm:space-y-6 animate-fade-in">
      <div>
        <h1 className="text-2xl font-extrabold text-slate-900 tracking-tight">Retinal Screening</h1>
        <p className="text-sm text-slate-600 mt-0.5">
          Guided fundus screening with Quality Gate v2, 45-disease ViGNN, XAI heatmaps, and local AI narration
        </p>
      </div>

      <ScreeningStepper
        hasImage={Boolean(imageFile)}
        isAnalyzing={isAnalyzing}
        gateFailed={gateFailed}
        hasResult={Boolean(result)}
        hasNarrative={hasNarrative}
      />

      <ScreeningSettings />

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 sm:gap-6">
        <div className="space-y-2.5">
          <h2 className="text-sm font-bold text-slate-900">Fundus Image</h2>
          <ImageUpload
            onStatusChange={({ isPending, isError }) => {
              setIsAnalyzing(isPending);
              setGateFailed(isError);
              if (isPending || isError) setNarrativeResultRef(null);
            }}
          />
        </div>
        <div className="space-y-2.5">
          <h2 className="text-sm font-bold text-slate-900">Detection Results</h2>
          <ResultsPanel />
          {!result && (
            <div className="card-tactile p-8 text-center space-y-2">
              <p className="text-sm font-bold text-slate-800">No analysis run yet</p>
              <p className="text-xs text-slate-600 max-w-sm mx-auto">
                Upload a retinal fundus photo on the left and click Analyze Fundus Image to see
                disease probabilities, triage priority, and explainability heatmaps.
              </p>
            </div>
          )}
        </div>
      </div>

      {result && (
        <>
          <ClinicalNarrativePanel onNarrativeReady={() => setNarrativeResultRef(result)} />

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 sm:gap-6">
            <div className="space-y-2.5">
              <h2 className="text-sm font-bold text-slate-900">Clinical Reasoning & Treatment</h2>
              <ClinicalReasoning />
            </div>
            <div className="space-y-2.5">
              <h2 className="text-sm font-bold text-slate-900">Disease Probability Distribution</h2>
              <ProbabilityChart />
            </div>
          </div>

          <div className="space-y-2.5">
            <h2 className="text-sm font-bold text-slate-900">Model Explainability</h2>
            <ExplainabilityPanel />
          </div>

          <div className="space-y-2.5">
            <h2 className="text-sm font-bold text-slate-900">Clinical Knowledge Graph</h2>
            <KnowledgeGraphPanel />
          </div>
        </>
      )}
    </div>
  );
}
