"use client";
import { useQuery } from "@tanstack/react-query";
import { useAppStore } from "@/stores/app-store";
import { fetchAnalytics } from "@/lib/api";

function VolumeBar({ date, scans, maxScans }: { date: string; scans: number; maxScans: number }) {
  const pct = maxScans > 0 ? Math.max((scans / maxScans) * 100, 2) : 2;
  const label = date.slice(5);
  return (
    <div className="flex flex-col items-center gap-1 min-w-[2.25rem] flex-1">
      <span className="text-xs font-mono font-bold text-slate-600 tabular-nums">{scans}</span>
      <div className="w-full h-16 sm:h-24 bg-slate-100 rounded-t-md relative flex items-end">
        <div
          className="w-full bg-teal-600 rounded-t-md transition-all"
          style={{ height: `${pct}%` }}
        />
      </div>
      <span className="text-xs text-slate-600 tabular-nums">{label}</span>
    </div>
  );
}

export function ReportsPage() {
  const { scanHistory } = useAppStore();
  const analytics = useQuery({ queryKey: ["analytics"], queryFn: fetchAnalytics, staleTime: 30_000 });

  const urgentCount = scanHistory.filter(
    (s) => s.result.clinical.referral_priority === "URGENT" || s.result.clinical.referral_priority === "EMERGENCY"
  ).length;
  const avgDetected = scanHistory.length > 0
    ? (scanHistory.reduce((a, s) => a + s.result.total_detected, 0) / scanHistory.length).toFixed(1)
    : "0";

  return (
    <div className="space-y-4 sm:space-y-6 animate-fade-in">
      <div>
        <h1 className="text-2xl font-extrabold text-slate-900 tracking-tight">Reports &amp; Analytics</h1>
        <p className="text-sm text-slate-600 mt-0.5">Screening volume, disease trends, and operational metrics</p>
      </div>

      {/* Summary Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 sm:gap-4 tabular-nums">
        <div className="card-tactile p-4">
          <div className="text-xs font-bold text-slate-600 mb-1">Session Scans</div>
          <div className="text-2xl font-extrabold text-slate-900">{scanHistory.length}</div>
        </div>
        <div className="card-tactile p-4">
          <div className="text-xs font-bold text-slate-600 mb-1">Urgent Referrals</div>
          <div className="text-2xl font-extrabold text-red-700">{urgentCount}</div>
        </div>
        <div className="card-tactile p-4">
          <div className="text-xs font-bold text-slate-600 mb-1">Avg Diseases/Scan</div>
          <div className="text-2xl font-extrabold text-slate-900">{avgDetected}</div>
        </div>
        <div className="card-tactile p-4">
          <div className="text-xs font-bold text-slate-600 mb-1">Total (All Time)</div>
          <div className="text-2xl font-extrabold text-teal-800">{analytics.data?.total_scans ?? 0}</div>
        </div>
      </div>

      {/* Daily Volume Chart */}
      {analytics.data?.daily_volumes && analytics.data.daily_volumes.length > 0 && (
        <section className="card-tactile">
          <div className="px-5 py-4 border-b-2 border-slate-200 bg-slate-50">
            <h2 className="font-bold text-base text-slate-900">Daily Scan Volume (Last 14 Days)</h2>
          </div>
          <div className="p-4 sm:p-5 overflow-x-auto">
            <div className="flex gap-1.5 min-w-[20rem]">
              {analytics.data.daily_volumes.map((d) => (
                <VolumeBar
                  key={d.date}
                  date={d.date}
                  scans={d.scans}
                  maxScans={Math.max(...analytics.data!.daily_volumes.map((v) => v.scans))}
                />
              ))}
            </div>
          </div>
        </section>
      )}

      {/* Top Detected Diseases */}
      {analytics.data?.top_detected_diseases && analytics.data.top_detected_diseases.length > 0 && (
        <section className="card-tactile">
          <div className="px-5 py-4 border-b-2 border-slate-200 bg-slate-50">
            <h2 className="font-bold text-base text-slate-900">Most Detected Diseases</h2>
          </div>
          <div className="p-4 sm:p-5 space-y-2.5">
            {analytics.data.top_detected_diseases.map((d) => {
              const maxCount = analytics.data!.top_detected_diseases[0].count;
              const pct = maxCount > 0 ? (d.count / maxCount) * 100 : 0;
              return (
                <div key={d.code} className="flex items-center gap-3">
                  <span className="text-xs font-mono font-bold w-12 text-slate-700 shrink-0">{d.code}</span>
                  <div className="flex-1 progress-track-tactile h-3">
                    <div className="progress-fill-tactile bg-teal-600" style={{ width: `${pct}%` }} />
                  </div>
                  <span className="text-xs font-mono font-bold w-10 text-right text-slate-700 tabular-nums">{d.count}</span>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* Session Scan History */}
      <section className="card-tactile">
        <div className="px-5 py-4 border-b-2 border-slate-200 bg-slate-50">
          <h2 className="font-bold text-base text-slate-900">Session Scan Log</h2>
        </div>
        {scanHistory.length > 0 ? (
          <>
            {/* Mobile card view */}
            <div className="sm:hidden divide-y divide-slate-200">
              {scanHistory.map((scan) => (
                <div key={scan.id} className="px-4 py-3 space-y-2">
                  <div className="flex items-center gap-3">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={scan.imagePreview}
                      alt={`Thumbnail for scan ${scan.id}`}
                      width={40}
                      height={40}
                      className="w-10 h-10 rounded-lg border-2 border-slate-200 object-cover shrink-0"
                    />
                    <div className="flex-1 min-w-0">
                      <div className="text-xs font-bold text-slate-900">
                        {scan.result.total_detected} disease{scan.result.total_detected !== 1 ? "s" : ""}
                      </div>
                      <div className="text-xs text-slate-600 tabular-nums">
                        {new Date(scan.timestamp).toLocaleTimeString()} · {scan.result.inference_ms}ms
                      </div>
                    </div>
                    <span className={`text-xs px-2.5 py-0.5 rounded-full font-bold border shrink-0 ${
                      scan.result.clinical.referral_priority === "URGENT" || scan.result.clinical.referral_priority === "EMERGENCY"
                        ? "bg-red-50 text-red-900 border-red-300"
                        : scan.result.clinical.referral_priority === "ROUTINE"
                          ? "bg-amber-50 text-amber-900 border-amber-300"
                          : "bg-emerald-50 text-emerald-900 border-emerald-300"
                    }`}>
                      {scan.result.clinical.referral_priority}
                    </span>
                  </div>
                  <div className="flex gap-1.5 flex-wrap">
                    {scan.result.predictions.slice(0, 3).map((p) => (
                      <span key={p.code} className="text-xs font-mono font-bold bg-slate-100 text-slate-700 border border-slate-200 px-2 py-0.5 rounded-md">
                        {p.code}
                      </span>
                    ))}
                  </div>
                </div>
              ))}
            </div>

            {/* Desktop table view */}
            <div className="hidden sm:block overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="bg-slate-50 text-left border-b border-slate-200">
                    <th className="px-5 py-2.5 text-xs font-bold text-slate-600">Time</th>
                    <th className="px-5 py-2.5 text-xs font-bold text-slate-600">Image</th>
                    <th className="px-5 py-2.5 text-xs font-bold text-slate-600">Detected</th>
                    <th className="px-5 py-2.5 text-xs font-bold text-slate-600">Referral</th>
                    <th className="px-5 py-2.5 text-xs font-bold text-slate-600">Inference</th>
                    <th className="px-5 py-2.5 text-xs font-bold text-slate-600">Top Diseases</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {scanHistory.map((scan) => (
                    <tr key={scan.id} className="hover:bg-slate-50/70">
                      <td className="px-5 py-2.5 text-xs text-slate-700 font-mono whitespace-nowrap tabular-nums">
                        {new Date(scan.timestamp).toLocaleTimeString()}
                      </td>
                      <td className="px-5 py-2.5">
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img
                          src={scan.imagePreview}
                          alt={`Thumbnail for scan ${scan.id}`}
                          width={32}
                          height={32}
                          className="w-8 h-8 rounded border border-slate-200 object-cover"
                        />
                      </td>
                      <td className="px-5 py-2.5 tabular-nums">
                        <span className="font-bold text-slate-900">{scan.result.total_detected}</span>
                      </td>
                      <td className="px-5 py-2.5">
                        <span className={`text-xs px-2.5 py-0.5 rounded-full font-bold border ${
                          scan.result.clinical.referral_priority === "URGENT" || scan.result.clinical.referral_priority === "EMERGENCY"
                            ? "bg-red-50 text-red-900 border-red-300"
                            : scan.result.clinical.referral_priority === "ROUTINE"
                              ? "bg-amber-50 text-amber-900 border-amber-300"
                              : "bg-emerald-50 text-emerald-900 border-emerald-300"
                        }`}>
                          {scan.result.clinical.referral_priority}
                        </span>
                      </td>
                      <td className="px-5 py-2.5 text-xs font-mono text-slate-700 tabular-nums">
                        {scan.result.inference_ms}ms
                      </td>
                      <td className="px-5 py-2.5">
                        <div className="flex gap-1.5">
                          {scan.result.predictions.slice(0, 3).map((p) => (
                            <span key={p.code} className="text-xs font-mono font-bold bg-slate-100 text-slate-700 border border-slate-200 px-2 py-0.5 rounded-md">
                              {p.code}
                            </span>
                          ))}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        ) : (
          <div className="px-5 py-10 text-center text-slate-600 font-medium text-sm">
            No scans recorded in this session yet.
          </div>
        )}
      </section>
    </div>
  );
}
