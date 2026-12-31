"use client";
import { useQuery } from "@tanstack/react-query";
import { fetchModelHealth } from "@/lib/api";
import { useAppStore } from "@/stores/app-store";

function LatencyChart({ slaLine }: { slaLine: number }) {
  const { scanHistory } = useAppStore();
  const recent = scanHistory.slice(0, 20).reverse();

  if (recent.length < 2) return null;

  const maxMs = Math.max(...recent.map((s) => s.result.inference_ms), 1);
  const slaPct = Math.min((slaLine / maxMs) * 100, 100);

  return (
    <div className="mt-4 pt-4 border-t-2 border-slate-100">
      <div className="flex items-center justify-between mb-2">
        <h4 className="text-xs font-bold text-slate-700">Session Latency History</h4>
        <span className="text-xs text-slate-600 tabular-nums">{recent.length} scans</span>
      </div>
      <div className="relative h-24 sm:h-28 flex items-end gap-1">
        {maxMs > slaLine && (
          <div
            className="absolute left-0 right-0 border-t-2 border-dashed border-red-400 z-10"
            style={{ bottom: `${slaPct}%` }}
          >
            <span className="absolute -top-5 right-0 text-xs font-bold text-red-700 font-mono tabular-nums">
              SLA {Math.round(slaLine)}ms
            </span>
          </div>
        )}
        {recent.map((scan) => {
          const pct = Math.max((scan.result.inference_ms / maxMs) * 100, 4);
          const overSla = scan.result.inference_ms > slaLine;
          return (
            <div
              key={scan.id}
              className="flex-1 min-w-0 group relative"
              title={`${scan.result.inference_ms}ms | ${scan.result.total_detected} diseases`}
            >
              <div
                className={`w-full rounded-t-md transition-opacity ${overSla ? "bg-red-600" : "bg-teal-700"} hover:opacity-80`}
                style={{ height: `${pct}%` }}
              />
            </div>
          );
        })}
      </div>
      <div className="flex justify-between mt-1.5 text-xs text-slate-600 font-mono">
        <span>oldest</span>
        <span>latest</span>
      </div>
    </div>
  );
}

export function BenchmarkPanel() {
  const { data, isLoading, isError } = useQuery({
    queryKey: ["model-health"],
    queryFn: fetchModelHealth,
    refetchInterval: 15_000,
  });

  if (isLoading) {
    return (
      <div className="card-tactile p-5 space-y-3">
        <div className="skeleton h-4 w-40" />
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          {[1, 2, 3, 4].map((i) => (
            <div key={i} className="text-center space-y-2">
              <div className="skeleton h-6 w-16 mx-auto" />
              <div className="skeleton h-3.5 w-12 mx-auto" />
            </div>
          ))}
        </div>
      </div>
    );
  }
  if (isError || !data) return null;

  const uptime_h = (data.uptime_seconds / 3600).toFixed(1);
  const slaLine = data.sla_target_p99_ms ?? 500;

  return (
    <section className="card-tactile">
      <div className="px-5 py-4 bg-slate-50 border-b-2 border-slate-200 flex justify-between items-center gap-2">
        <h3 className="font-bold text-sm text-slate-900">Live Performance Metrics</h3>
        <span
          className={`text-xs px-3 py-1 rounded-full font-bold border tabular-nums ${
            data.sla_compliant
              ? "bg-emerald-50 text-emerald-900 border-emerald-300"
              : "bg-red-50 text-red-900 border-red-300"
          }`}
        >
          SLA {data.sla_compliant ? "OK" : "Alert"} · p99 ≤ {Math.round(slaLine)}ms
        </span>
      </div>
      <div className="p-5">
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 tabular-nums">
          <div className="text-center">
            <div className="text-xl font-extrabold text-slate-900">
              {data.latency_p50_ms.toFixed(1)}
              <span className="text-xs font-bold text-slate-600 ml-0.5">ms</span>
            </div>
            <div className="text-xs text-slate-600 font-bold mt-1">P50 Latency</div>
          </div>
          <div className="text-center">
            <div className="text-xl font-extrabold text-slate-900">
              {data.latency_p95_ms.toFixed(1)}
              <span className="text-xs font-bold text-slate-600 ml-0.5">ms</span>
            </div>
            <div className="text-xs text-slate-600 font-bold mt-1">P95 Latency</div>
          </div>
          <div className="text-center">
            <div className="text-xl font-extrabold text-slate-900">
              {data.throughput_rps.toFixed(2)}
              <span className="text-xs font-bold text-slate-600 ml-0.5">rps</span>
            </div>
            <div className="text-xs text-slate-600 font-bold mt-1">Throughput</div>
          </div>
          <div className="text-center">
            <div
              className={`text-xl font-extrabold ${
                data.error_rate > 0.01 ? "text-red-700" : "text-emerald-700"
              }`}
            >
              {(data.error_rate * 100).toFixed(2)}%
            </div>
            <div className="text-xs text-slate-600 font-bold mt-1">Error Rate</div>
          </div>
        </div>

        <LatencyChart slaLine={slaLine} />
      </div>
      <div className="px-5 pb-4 flex justify-between text-xs font-medium text-slate-600 tabular-nums">
        <span>Total: {data.total_predictions}</span>
        <span>Uptime: {uptime_h}h</span>
      </div>
    </section>
  );
}
