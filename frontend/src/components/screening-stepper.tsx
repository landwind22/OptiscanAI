"use client";

interface ScreeningStepperProps {
  hasImage: boolean;
  isAnalyzing: boolean;
  gateFailed: boolean;
  hasResult: boolean;
  hasNarrative: boolean;
}

const STEPS = [
  { id: "upload", label: "Upload Fundus" },
  { id: "gate", label: "Quality Gate v2" },
  { id: "ai", label: "45-Disease AI & XAI" },
  { id: "review", label: "Narrative & Review" },
] as const;

export function ScreeningStepper({
  hasImage,
  isAnalyzing,
  gateFailed,
  hasResult,
  hasNarrative,
}: ScreeningStepperProps) {
  const completedCount = hasNarrative
    ? 4
    : hasResult
      ? 3
      : isAnalyzing
        ? 1
        : hasImage && !gateFailed
          ? 1
          : 0;

  const progressPct = gateFailed ? 35 : Math.max(8, (completedCount / 4) * 100);
  const barColor = gateFailed
    ? "bg-red-600"
    : hasNarrative
      ? "bg-emerald-600"
      : "bg-teal-700";

  return (
    <div className="card-tactile p-4 space-y-3" aria-label="Screening progress">
      <div className="flex items-center justify-between gap-3">
        <span className="text-xs font-bold text-slate-700">
          {gateFailed
            ? "Image quality check needs a recapture"
            : isAnalyzing
              ? "Running Fundus Gate v2 and ViGNN analysis..."
              : hasNarrative
                ? "Screening workflow complete — ready for ophthalmologist sign-off"
                : hasResult
                  ? "Step 3 complete — generate AI clinical narrative or inspect XAI"
                  : hasImage
                    ? "Fundus image ready — click Analyze Fundus Image"
                    : "Start by uploading a clear retinal fundus photograph"}
        </span>
        <span className="text-xs font-bold text-slate-700 tabular-nums shrink-0">
          {gateFailed ? "Action needed" : `${completedCount}/4`}
        </span>
      </div>

      <div className="progress-track-tactile" role="progressbar" aria-valuenow={completedCount} aria-valuemin={0} aria-valuemax={4}>
        <div className={`progress-fill-tactile ${barColor}`} style={{ width: `${progressPct}%` }} />
      </div>

      <ol className="grid grid-cols-2 sm:grid-cols-4 gap-2">
        {STEPS.map((step, idx) => {
          const isGateError = idx === 1 && gateFailed;
          const isDone = idx < completedCount && !isGateError;
          const isActive = idx === completedCount && !isGateError;
          return (
            <li
              key={step.id}
              className={`flex items-center gap-2 rounded-xl px-2.5 py-2 text-xs font-bold border-2 transition-colors ${
                isGateError
                  ? "bg-red-50 border-red-300 text-red-900"
                  : isDone
                    ? "bg-emerald-50 border-emerald-300 text-emerald-900"
                    : isActive
                      ? "bg-teal-50 border-teal-400 text-teal-900"
                      : "bg-slate-50 border-slate-200 text-slate-600"
              }`}
            >
              <span
                className={`w-5 h-5 rounded-full flex items-center justify-center shrink-0 text-[11px] font-bold ${
                  isGateError
                    ? "bg-red-600 text-white"
                    : isDone
                      ? "bg-emerald-600 text-white animate-pop-in"
                      : isActive
                        ? "bg-teal-700 text-white"
                        : "bg-slate-300 text-slate-700"
                }`}
                aria-hidden="true"
              >
                {isGateError ? (
                  <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={3}>
                    <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
                  </svg>
                ) : isDone ? (
                  <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={3}>
                    <path strokeLinecap="round" strokeLinejoin="round" d="M5 13l4 4L19 7" />
                  </svg>
                ) : (
                  idx + 1
                )}
              </span>
              <span className="truncate">{step.label}</span>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
