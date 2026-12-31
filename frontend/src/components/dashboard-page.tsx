"use client";
import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import { fetchHealth, fetchModelHealth, fetchAnalytics, fetchSystemInfo } from "@/lib/api";
import { useAppStore } from "@/stores/app-store";

function StatCard({
  label,
  value,
  unit,
  color = "teal",
}: {
  label: string;
  value: string | number;
  unit?: string;
  color?: string;
}) {
  const colors: Record<string, string> = {
    teal: "border-teal-300 bg-teal-50 text-teal-950",
    blue: "border-sky-300 bg-sky-50 text-sky-950",
    amber: "border-amber-300 bg-amber-50 text-amber-950",
    emerald: "border-emerald-300 bg-emerald-50 text-emerald-950",
  };
  return (
    <div className={`rounded-2xl border-2 p-4 ${colors[color] ?? colors.teal}`}>
      <div className="text-xs font-bold opacity-80 mb-1">{label}</div>
      <div className="flex items-baseline gap-1.5 tabular-nums">
        <span className="text-2xl font-extrabold">{value}</span>
        {unit && <span className="text-xs font-bold opacity-75">{unit}</span>}
      </div>
    </div>
  );
}

function SkeletonCard() {
  return (
    <div className="card-tactile p-4 space-y-2">
      <div className="skeleton h-3.5 w-20" />
      <div className="skeleton h-7 w-16" />
    </div>
  );
}

function ComplianceRow({ label, status }: { label: string; status: string | boolean }) {
  const isReady = status === "conformity_ready" || status === "true" || status === true;
  const text =
    typeof status === "boolean"
      ? status
        ? "Active"
        : "Inactive"
      : status.replace(/_/g, " ");
  return (
    <div className="flex items-center gap-2.5 py-2 border-b border-slate-100 last:border-0">
      <span
        className={`w-5 h-5 rounded-full shrink-0 flex items-center justify-center ${
          isReady ? "bg-emerald-600 text-white" : "bg-amber-600 text-white"
        }`}
        aria-hidden="true"
      >
        <svg className="w-3 h-3" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={3}>
          <path
            strokeLinecap="round"
            strokeLinejoin="round"
            d={isReady ? "M5 13l4 4L19 7" : "M12 8v4m0 4h.01"}
          />
        </svg>
      </span>
      <span className="text-sm text-slate-700 font-medium flex-1">{label}</span>
      <span
        className={`text-xs font-bold px-2.5 py-0.5 rounded-full border ${
          isReady
            ? "bg-emerald-50 text-emerald-900 border-emerald-300"
            : "bg-amber-50 text-amber-900 border-amber-300"
        }`}
      >
        {text}
      </span>
    </div>
  );
}

export function DashboardPage() {
  const { scanHistory } = useAppStore();
  const health = useQuery({ queryKey: ["health"], queryFn: fetchHealth, refetchInterval: 10_000 });
  const modelHealth = useQuery({
    queryKey: ["model-health"],
    queryFn: fetchModelHealth,
    refetchInterval: 15_000,
  });
  const analytics = useQuery({
    queryKey: ["analytics"],
    queryFn: fetchAnalytics,
    refetchInterval: 30_000,
  });
  const sysInfo = useQuery({
    queryKey: ["system-info"],
    queryFn: fetchSystemInfo,
    staleTime: 60_000,
  });

  const slaTarget = modelHealth.data?.sla_target_p99_ms ?? sysInfo.data?.infrastructure.sla_target_p99_ms ?? 500;
  const localReady = sysInfo.data?.local_llm?.reachable;
  const ragReady = sysInfo.data?.offline_rag?.loaded;
  const asrLoaded = Boolean(sysInfo.data?.voice?.asr_loaded);
  const ttsLoaded = Boolean(sysInfo.data?.voice?.tts_loaded);
  const voiceFullReady = asrLoaded && ttsLoaded;
  const voicePartial = !voiceFullReady && (asrLoaded || ttsLoaded);

  return (
    <div className="space-y-5 sm:space-y-6 animate-fade-in">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-extrabold text-slate-900 tracking-tight">Dashboard</h1>
          <p className="text-sm text-slate-600 mt-0.5">
            Clinical screening platform overview and live model status
          </p>
        </div>
        <Link href="/app/screening" className="btn-tactile btn-tactile-primary w-full sm:w-auto">
          <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2.5}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M12 4v16m8-8H4" />
          </svg>
          New Screening
        </Link>
      </div>

      {/* Key Metrics */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 sm:gap-4">
        {analytics.isLoading ? (
          <>
            <SkeletonCard />
            <SkeletonCard />
            <SkeletonCard />
            <SkeletonCard />
          </>
        ) : (
          <>
            <StatCard label="Total Scans" value={analytics.data?.total_scans ?? 0} color="teal" />
            <StatCard label="Today" value={analytics.data?.today_scans ?? 0} unit="scans" color="blue" />
            <StatCard
              label="Avg Inference"
              value={analytics.data?.avg_inference_ms?.toFixed(1) ?? "0"}
              unit="ms"
              color="emerald"
            />
            <StatCard label="Diseases" value={health.data?.diseases_count ?? 45} color="amber" />
          </>
        )}
      </div>

      {sysInfo.data && (
        <div className="card-tactile px-4 sm:px-5 py-3.5 flex flex-wrap items-center gap-3 justify-between">
          <div className="flex flex-wrap items-center gap-2.5">
            <span
              className={`inline-flex items-center gap-1.5 text-xs font-bold px-3 py-1 rounded-full border ${
                localReady
                  ? "bg-emerald-50 text-emerald-900 border-emerald-300"
                  : "bg-amber-50 text-amber-900 border-amber-300"
              }`}
            >
              <span
                className={`w-2 h-2 rounded-full ${
                  localReady ? "bg-emerald-600" : "bg-amber-600"
                }`}
              />
              LLM:{" "}
              {localReady
                ? `Local GGUF: ${sysInfo.data.local_llm?.active_model ?? "ready"}`
                : "Fallback Rules"}
            </span>
            <span
              className={`inline-flex items-center gap-1.5 text-xs font-bold px-3 py-1 rounded-full border ${
                ragReady
                  ? "bg-sky-50 text-sky-900 border-sky-300"
                  : sysInfo.data.offline_rag?.enabled
                    ? "bg-amber-50 text-amber-900 border-amber-300"
                    : "bg-slate-100 text-slate-700 border-slate-300"
              }`}
            >
              <span
                className={`w-2 h-2 rounded-full ${
                  ragReady
                    ? "bg-sky-600"
                    : sysInfo.data.offline_rag?.enabled
                      ? "bg-amber-600"
                      : "bg-slate-500"
                }`}
              />
              Offline RAG:{" "}
              {ragReady
                ? `${sysInfo.data.offline_rag?.num_passages ?? 0} passages`
                : sysInfo.data.offline_rag?.enabled
                  ? "Not Loaded"
                  : "Disabled"}
            </span>
            <span
              className={`inline-flex items-center gap-1.5 text-xs font-bold px-3 py-1 rounded-full border ${
                voiceFullReady
                  ? "bg-teal-50 text-teal-900 border-teal-300"
                  : sysInfo.data.voice?.enabled
                    ? "bg-amber-50 text-amber-900 border-amber-300"
                    : "bg-slate-100 text-slate-700 border-slate-300"
              }`}
            >
              <span
                className={`w-2 h-2 rounded-full ${
                  voiceFullReady
                    ? "bg-teal-700"
                    : sysInfo.data.voice?.enabled
                      ? "bg-amber-600"
                      : "bg-slate-500"
                }`}
              />
              Voice:{" "}
              {voiceFullReady
                ? `${sysInfo.data.voice?.asr_backend ?? "ASR"} · ${sysInfo.data.voice?.tts_backend ?? "TTS"}`
                : voicePartial
                  ? `Partial (${asrLoaded ? sysInfo.data.voice?.asr_backend : sysInfo.data.voice?.tts_backend})`
                  : sysInfo.data.voice?.enabled
                    ? "Stub Mode"
                    : "Disabled"}
            </span>
          </div>
          <Link href="/app/system" className="text-xs font-bold text-teal-800 hover:underline">
            Inspect Runtime
          </Link>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 sm:gap-6">
        {/* Model Performance */}
        <section className="lg:col-span-2 card-tactile">
          <div className="px-5 py-4 border-b-2 border-slate-200 flex items-center justify-between gap-2 bg-slate-50">
            <h2 className="font-bold text-base text-slate-900">Model Performance</h2>
            {modelHealth.data && (
              <span
                className={`text-xs px-3 py-1 rounded-full font-bold border tabular-nums ${
                  modelHealth.data.sla_compliant
                    ? "bg-emerald-50 text-emerald-900 border-emerald-300"
                    : "bg-red-50 text-red-900 border-red-300"
                }`}
              >
                SLA {modelHealth.data.sla_compliant ? "OK" : "Alert"} · p99 ≤ {Math.round(slaTarget)}ms
              </span>
            )}
          </div>
          <div className="p-5">
            {modelHealth.isLoading ? (
              <div className="grid grid-cols-2 md:grid-cols-4 gap-5">
                {[1, 2, 3, 4].map((i) => (
                  <div key={i} className="text-center space-y-2">
                    <div className="skeleton h-8 w-20 mx-auto" />
                    <div className="skeleton h-3.5 w-16 mx-auto" />
                  </div>
                ))}
              </div>
            ) : modelHealth.data ? (
              <div className="grid grid-cols-2 md:grid-cols-4 gap-5">
                <div className="text-center tabular-nums">
                  <div className="text-2xl font-extrabold text-slate-900">
                    {modelHealth.data.latency_p50_ms.toFixed(1)}
                    <span className="text-xs font-bold text-slate-600 ml-0.5">ms</span>
                  </div>
                  <div className="text-xs text-slate-600 mt-1 font-bold">Latency P50</div>
                </div>
                <div className="text-center tabular-nums">
                  <div className="text-2xl font-extrabold text-slate-900">
                    {modelHealth.data.latency_p95_ms.toFixed(1)}
                    <span className="text-xs font-bold text-slate-600 ml-0.5">ms</span>
                  </div>
                  <div className="text-xs text-slate-600 mt-1 font-bold">Latency P95</div>
                </div>
                <div className="text-center tabular-nums">
                  <div className="text-2xl font-extrabold text-slate-900">
                    {modelHealth.data.throughput_rps.toFixed(2)}
                    <span className="text-xs font-bold text-slate-600 ml-0.5">rps</span>
                  </div>
                  <div className="text-xs text-slate-600 mt-1 font-bold">Throughput</div>
                </div>
                <div className="text-center tabular-nums">
                  <div
                    className={`text-2xl font-extrabold ${
                      modelHealth.data.error_rate > 0.01 ? "text-red-700" : "text-emerald-700"
                    }`}
                  >
                    {(modelHealth.data.error_rate * 100).toFixed(2)}%
                  </div>
                  <div className="text-xs text-slate-600 mt-1 font-bold">Error Rate</div>
                </div>
              </div>
            ) : (
              <div className="text-sm text-slate-600 font-medium text-center py-6">
                Metrics unavailable
              </div>
            )}

            {analytics.data?.referral_distribution &&
              Object.keys(analytics.data.referral_distribution).length > 0 && (
                <div className="mt-6 pt-5 border-t-2 border-slate-100">
                  <h3 className="text-xs font-bold text-slate-700 uppercase tracking-wide mb-3">
                    Referral Distribution
                  </h3>
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
                    {Object.entries(analytics.data.referral_distribution).map(([priority, count]) => {
                      const total = Object.values(analytics.data!.referral_distribution).reduce(
                        (a, b) => a + b,
                        0,
                      );
                      const pct = total > 0 ? Math.round((count / total) * 100) : 0;
                      const colors: Record<string, string> = {
                        URGENT: "bg-red-600",
                        ROUTINE: "bg-amber-500",
                        FOLLOW_UP: "bg-emerald-600",
                        EMERGENCY: "bg-red-800",
                      };
                      return (
                        <div key={priority} className="space-y-1.5">
                          <div className="flex items-center justify-between text-xs font-bold">
                            <span className="text-slate-800">{priority}</span>
                            <span className="font-mono text-slate-700 tabular-nums">{pct}%</span>
                          </div>
                          <div className="progress-track-tactile h-2.5">
                            <div
                              className={`progress-fill-tactile ${colors[priority] ?? "bg-slate-500"}`}
                              style={{ width: `${pct}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
          </div>
        </section>

        {/* Compliance & Capabilities */}
        <section className="card-tactile">
          <div className="px-5 py-4 border-b-2 border-slate-200 bg-slate-50">
            <h2 className="font-bold text-base text-slate-900">Compliance Status</h2>
          </div>
          <div className="px-5 py-2">
            {sysInfo.isLoading ? (
              <div className="space-y-3 py-3">
                {[1, 2, 3, 4].map((i) => (
                  <div key={i} className="skeleton h-6 w-full" />
                ))}
              </div>
            ) : sysInfo.data ? (
              <>
                <ComplianceRow label="EU AI Act (2024/1689 · 2026/1744)" status={sysInfo.data.compliance.eu_ai_act} />
                <ComplianceRow label="FDA SaMD" status={sysInfo.data.compliance.fda_samd} />
                <ComplianceRow label="Data Governance" status={sysInfo.data.compliance.data_governance} />
                <ComplianceRow label="Model Cards" status={sysInfo.data.compliance.model_cards} />
                <ComplianceRow label="Fairness Eval" status={sysInfo.data.compliance.fairness_evaluation} />
                <ComplianceRow label="Prediction Logging" status={sysInfo.data.compliance.prediction_logging} />
              </>
            ) : (
              <div className="text-sm text-slate-600 font-medium py-4 text-center">Loading...</div>
            )}
          </div>

          {sysInfo.data && (
            <div className="px-5 pb-5 pt-3 border-t-2 border-slate-100">
              <h3 className="text-xs font-bold text-slate-700 uppercase tracking-wide mb-2">
                Explainability Suite
              </h3>
              <div className="flex flex-wrap gap-1.5">
                {sysInfo.data.capabilities.explainability_methods.map((m) => (
                  <span
                    key={m}
                    className="text-xs bg-slate-100 text-slate-800 border border-slate-200 font-bold px-2.5 py-0.5 rounded-full"
                  >
                    {m}
                  </span>
                ))}
              </div>
            </div>
          )}
        </section>
      </div>

      {/* Recent Scans */}
      <section className="card-tactile">
        <div className="px-5 py-4 border-b-2 border-slate-200 bg-slate-50 flex items-center justify-between">
          <h2 className="font-bold text-base text-slate-900">Recent Session Scans</h2>
          <span className="text-xs text-slate-700 font-bold tabular-nums">{scanHistory.length} in session</span>
        </div>
        {scanHistory.length > 0 ? (
          <div className="divide-y divide-slate-200">
            {scanHistory.slice(0, 5).map((scan) => (
              <div key={scan.id} className="px-5 py-3 flex items-center gap-4">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={scan.imagePreview}
                  alt={`Scan at ${new Date(scan.timestamp).toLocaleTimeString()}`}
                  width={44}
                  height={44}
                  className="w-11 h-11 rounded-xl object-cover border-2 border-slate-200 shrink-0"
                />
                <div className="flex-1 min-w-0">
                  <div className="text-sm font-bold text-slate-900 truncate">
                    {scan.result.total_detected} disease{scan.result.total_detected !== 1 ? "s" : ""} detected
                  </div>
                  <div className="text-xs text-slate-600 truncate tabular-nums">
                    {new Date(scan.timestamp).toLocaleTimeString()} · {scan.result.inference_ms}ms
                  </div>
                </div>
                <span
                  className={`text-xs px-3 py-1 rounded-full font-bold border shrink-0 ${
                    scan.result.clinical.referral_priority === "URGENT" ||
                    scan.result.clinical.referral_priority === "EMERGENCY"
                      ? "bg-red-50 text-red-900 border-red-300"
                      : scan.result.clinical.referral_priority === "ROUTINE"
                        ? "bg-amber-50 text-amber-900 border-amber-300"
                        : "bg-emerald-50 text-emerald-900 border-emerald-300"
                  }`}
                >
                  {scan.result.clinical.referral_priority}
                </span>
              </div>
            ))}
          </div>
        ) : (
          <div className="px-5 py-10 text-center space-y-3">
            <p className="text-sm font-bold text-slate-800">Ready for your first retinal screening</p>
            <p className="text-xs text-slate-600 max-w-md mx-auto">
              Upload a JPEG or PNG fundus photograph to run Fundus Gate v2 quality checks, 45-disease
              ViGNN analysis, explainability heatmaps, and local AI clinical narration.
            </p>
            <Link href="/app/screening" className="btn-tactile btn-tactile-secondary mt-1">
              Start a Screening
            </Link>
          </div>
        )}
      </section>

      <div className="bg-amber-50 border-2 border-amber-300 rounded-2xl p-4 flex items-start gap-3">
        <svg className="w-5 h-5 text-amber-700 shrink-0 mt-0.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2.2}>
          <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-2.5L13.732 4c-.77-.833-1.964-.833-2.732 0L3.27 16.5c-.77.833.192 2.5 1.732 2.5z" />
        </svg>
        <div>
          <p className="text-sm font-bold text-amber-950">Clinical Decision Support Tool</p>
          <p className="text-xs text-amber-900 mt-0.5 leading-relaxed">
            Designed as a screening aid for qualified ophthalmologists. All AI findings require
            specialist confirmation prior to clinical action. Not approved for standalone diagnosis.
          </p>
        </div>
      </div>
    </div>
  );
}
