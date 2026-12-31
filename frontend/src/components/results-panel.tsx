"use client";
import { useAppStore } from "@/stores/app-store";

const PRIORITY_STYLES: Record<string, string> = {
  URGENT: "bg-red-50 text-red-900 border-red-300",
  EMERGENCY: "bg-red-100 text-red-950 border-red-500",
  ROUTINE: "bg-amber-50 text-amber-900 border-amber-300",
  FOLLOW_UP: "bg-emerald-50 text-emerald-900 border-emerald-300",
};

function ConfidenceBar({ value }: { value: number }) {
  const pct = Math.round(value * 100);
  const color = pct >= 80 ? "bg-red-600" : pct >= 50 ? "bg-amber-500" : "bg-teal-700";
  return (
    <div className="flex items-center gap-2">
      <div className="progress-track-tactile h-2.5 flex-1">
        <div className={`progress-fill-tactile ${color}`} style={{ width: `${pct}%` }} />
      </div>
      <span className="text-xs font-bold font-mono w-10 text-right text-slate-800 tabular-nums">
        {pct}%
      </span>
    </div>
  );
}

export function ResultsPanel() {
  const { result } = useAppStore();
  if (!result) return null;

  const { predictions, clinical, inference_ms, total_detected, threshold } = result;
  const fundusGate = result.fundus_gate;
  const oodWarning = result.ood_warning;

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

      {/* Summary metrics */}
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

      {/* Predictions table */}
      <div className="card-tactile">
        <div className="px-4 py-3 bg-slate-50 border-b-2 border-slate-200 flex items-center justify-between">
          <h3 className="font-bold text-sm text-slate-900">Top Predictions</h3>
          <span className="text-xs text-slate-600 font-mono tabular-nums">threshold: {threshold}</span>
        </div>
        {predictions.length > 0 ? (
          <div className="divide-y divide-slate-200">
            {predictions.map((p, i) => (
              <div key={p.code} className="px-4 py-3 flex items-center gap-3">
                <span className="w-6 h-6 rounded-full bg-teal-100 text-teal-900 border border-teal-300 text-xs flex items-center justify-center font-bold shrink-0 tabular-nums">
                  {i + 1}
                </span>
                <div className="flex-1 min-w-0">
                  <div className="font-bold text-sm text-slate-900 truncate">{p.name}</div>
                  <div className="text-xs text-slate-600 font-mono">{p.code}</div>
                </div>
                <div className="w-24 sm:w-32 shrink-0">
                  <ConfidenceBar value={p.probability} />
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
            ))}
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
