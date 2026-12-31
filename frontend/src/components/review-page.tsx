"use client";
import { useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { fetchPendingReviews, fetchReviewStats, resolveReview } from "@/lib/api";
import { useAuthStore } from "@/stores/auth-store";
import { useToast } from "@/components/ui/toast-provider";

const PRIORITY_STYLES: Record<string, string> = {
  urgent: "bg-red-50 text-red-900 border-red-300",
  high: "bg-orange-50 text-orange-900 border-orange-300",
  medium: "bg-amber-50 text-amber-900 border-amber-300",
  low: "bg-emerald-50 text-emerald-900 border-emerald-300",
};

type Decision = "confirmed" | "modified" | "rejected";

function formatSummary(summary: Record<string, unknown>): string {
  const parts: string[] = [];
  const priority = summary.referral ?? summary.referral_priority;
  if (priority) parts.push(`Priority: ${String(priority)}`);
  const detected = summary.num_detected ?? summary.diseases_detected;
  if (typeof detected === "number") {
    parts.push(`${detected} finding(s)`);
  }
  const preds = summary.top_predictions ?? summary.predictions;
  if (Array.isArray(preds) && preds.length > 0) {
    const names = preds
      .slice(0, 4)
      .map((item) => {
        if (item && typeof item === "object") {
          const rec = item as Record<string, unknown>;
          const code = String(rec.code ?? rec.name ?? "");
          const prob = typeof rec.probability === "number" ? ` ${Math.round(rec.probability * 100)}%` : "";
          return `${code}${prob}`;
        }
        return String(item);
      })
      .filter(Boolean);
    if (names.length) parts.push(`Top: ${names.join(", ")}`);
  }
  return parts.join(" · ");
}

export function ReviewPage() {
  const [filterPriority, setFilterPriority] = useState<string | undefined>(undefined);
  const [notesById, setNotesById] = useState<Record<string, string>>({});
  const [confirmedById, setConfirmedById] = useState<Record<string, boolean>>({});
  const [rationaleErrorId, setRationaleErrorId] = useState<string | null>(null);
  const [confirmErrorId, setConfirmErrorId] = useState<string | null>(null);
  const reviewer = useAuthStore((s) => s.user?.email ?? s.user?.full_name ?? "clinical_user");
  const queryClient = useQueryClient();
  const { notify } = useToast();

  const stats = useQuery({ queryKey: ["review-stats"], queryFn: fetchReviewStats, refetchInterval: 15_000 });
  const pending = useQuery({
    queryKey: ["pending-reviews", filterPriority],
    queryFn: () => fetchPendingReviews(filterPriority),
    refetchInterval: 10_000,
  });

  const resolve = useMutation({
    mutationFn: ({ id, decision, notes }: { id: string; decision: Decision; notes: string }) =>
      resolveReview(id, decision, reviewer, notes),
    onSuccess: (res) => {
      setRationaleErrorId(null);
      setConfirmErrorId(null);
      setNotesById((prev) => {
        const next = { ...prev };
        delete next[res.request_id];
        return next;
      });
      setConfirmedById((prev) => {
        const next = { ...prev };
        delete next[res.request_id];
        return next;
      });
      queryClient.invalidateQueries({ queryKey: ["pending-reviews"] });
      queryClient.invalidateQueries({ queryKey: ["review-stats"] });
      notify("success", "Review recorded", `Case ${res.request_id.slice(0, 8)} marked ${res.decision}.`);
    },
    onError: (err: Error) => {
      notify("error", "Could not resolve review", err.message);
    },
  });

  const handleDecision = (requestId: string, decision: Decision, priority: string) => {
    const notes = (notesById[requestId] ?? "").trim();
    if ((decision === "rejected" || decision === "modified") && !notes) {
      setRationaleErrorId(requestId);
      notify("warning", "Clinical rationale required", "Add brief notes before modifying or rejecting an AI finding.");
      return;
    }
    const isHighRisk = priority === "urgent" || priority === "high";
    if (decision === "confirmed" && isHighRisk && !confirmedById[requestId]) {
      setConfirmErrorId(requestId);
      notify("warning", "Active inspection required", "Confirm you independently inspected the image and attribution map.");
      return;
    }
    resolve.mutate({ id: requestId, decision, notes });
  };

  const statsUnavailable = stats.isLoading || stats.isError || stats.data === undefined;
  const totalCount = stats.data?.total ?? 0;
  const resolvedCount = stats.data?.resolved ?? 0;
  const pendingCount = stats.data?.pending ?? 0;
  const completionPct = statsUnavailable
    ? 0
    : totalCount > 0
      ? Math.round((resolvedCount / totalCount) * 100)
      : 100;
  const queueCleared = !statsUnavailable && pendingCount === 0;

  return (
    <div className="space-y-5 sm:space-y-6 animate-fade-in">
      <div>
        <h1 className="text-2xl font-extrabold text-slate-900 tracking-tight">Review Queue</h1>
        <p className="text-sm text-slate-600 mt-0.5">
          Human-in-the-loop oversight aligned with EU AI Act Art. 14 & Reg. (EU) 2026/1744
        </p>
      </div>

      <div className="card-tactile p-4 space-y-2.5">
        <div className="flex items-center justify-between gap-2 text-xs font-bold text-slate-800">
          <span>
            {stats.isLoading
              ? "Loading review queue status..."
              : stats.isError
                ? "Unable to load review queue status"
                : queueCleared
                  ? "Queue cleared — all assigned cases reviewed"
                  : `${resolvedCount} of ${totalCount} reviews resolved`}
          </span>
          <span className={`tabular-nums ${stats.isError ? "text-red-700" : "text-teal-800"}`}>
            {statsUnavailable ? "—" : `${completionPct}%`}
          </span>
        </div>
        <div
          className="progress-track-tactile"
          role="progressbar"
          aria-valuenow={statsUnavailable ? undefined : completionPct}
          aria-valuemin={0}
          aria-valuemax={100}
        >
          <div
            className={`progress-fill-tactile ${
              stats.isError
                ? "bg-red-500"
                : stats.isLoading
                  ? "bg-slate-300"
                  : queueCleared
                    ? "bg-emerald-600"
                    : "bg-teal-700"
            }`}
            style={{ width: statsUnavailable ? "0%" : `${Math.max(4, completionPct)}%` }}
          />
        </div>
      </div>

      {/* Stats Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 sm:gap-4">
        <div className="card-tactile p-4 tabular-nums">
          <div className="text-xs font-bold text-slate-600 mb-1">Total Reviews</div>
          <div className="text-2xl font-extrabold text-slate-900">{stats.data?.total ?? 0}</div>
        </div>
        <div className="rounded-2xl border-2 border-amber-300 bg-amber-50 p-4 tabular-nums">
          <div className="text-xs font-bold text-amber-900 mb-1">Pending</div>
          <div className="text-2xl font-extrabold text-amber-950">{stats.data?.pending ?? 0}</div>
        </div>
        <div className="rounded-2xl border-2 border-emerald-300 bg-emerald-50 p-4 tabular-nums">
          <div className="text-xs font-bold text-emerald-900 mb-1">Resolved</div>
          <div className="text-2xl font-extrabold text-emerald-950">{stats.data?.resolved ?? 0}</div>
        </div>
        <div className="rounded-2xl border-2 border-red-300 bg-red-50 p-4 tabular-nums">
          <div className="text-xs font-bold text-red-900 mb-1">Urgent</div>
          <div className="text-2xl font-extrabold text-red-950">{stats.data?.by_priority?.urgent ?? 0}</div>
        </div>
      </div>

      {/* Priority Filter */}
      <div className="flex gap-2 overflow-x-auto pb-1">
        {[undefined, "urgent", "high", "medium", "low"].map((p) => (
          <button
            key={p ?? "all"}
            type="button"
            onClick={() => setFilterPriority(p)}
            className={`btn-tactile text-xs min-h-[40px] py-1.5 px-3.5 whitespace-nowrap shrink-0 ${
              filterPriority === p ? "btn-tactile-primary" : "btn-tactile-secondary"
            }`}
          >
            {p ? p.charAt(0).toUpperCase() + p.slice(1) : "All"}
          </button>
        ))}
      </div>

      {/* Pending Reviews List */}
      <section className="card-tactile">
        <div className="px-5 py-4 border-b-2 border-slate-200 bg-slate-50 flex items-center justify-between">
          <h2 className="font-bold text-base text-slate-900 tabular-nums">
            Pending Reviews ({pending.data?.total_pending ?? 0})
          </h2>
        </div>
        {pending.data?.reviews && pending.data.reviews.length > 0 ? (
          <div className="divide-y divide-slate-200">
            {pending.data.reviews.map((review) => {
              const summaryLine = formatSummary(review.summary || {});
              const noteVal = notesById[review.request_id] ?? "";
              const needsNoteError = rationaleErrorId === review.request_id && !noteVal.trim();
              return (
                <div key={review.request_id} className="p-4 sm:p-5 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-bold text-slate-900 font-mono">
                        Case {review.request_id.slice(0, 8)}
                      </span>
                      <span
                        className={`text-xs px-2.5 py-0.5 rounded-full font-bold border ${
                          PRIORITY_STYLES[review.priority] ?? "bg-slate-100 text-slate-700 border-slate-300"
                        }`}
                      >
                        {review.priority}
                      </span>
                    </div>
                    <span className="text-xs text-slate-600 tabular-nums">
                      {new Date(review.created_at).toLocaleString()}
                    </span>
                  </div>

                  <p className="text-sm text-slate-800">{review.reason}</p>
                  {summaryLine && (
                    <div className="rounded-xl bg-slate-50 border border-slate-200 px-3 py-2 text-xs font-medium text-slate-700 font-mono">
                      {summaryLine}
                    </div>
                  )}

                  <div>
                    <label
                      htmlFor={`review-note-${review.request_id}`}
                      className="block text-xs font-bold text-slate-700 mb-1"
                    >
                      Clinical justification / notes (required to Modify or Reject)
                    </label>
                    <textarea
                      id={`review-note-${review.request_id}`}
                      rows={2}
                      value={noteVal}
                      aria-invalid={needsNoteError}
                      aria-describedby={needsNoteError ? `review-note-err-${review.request_id}` : undefined}
                      onChange={(e) => {
                        setNotesById((prev) => ({ ...prev, [review.request_id]: e.target.value }));
                        if (rationaleErrorId === review.request_id && e.target.value.trim()) {
                          setRationaleErrorId(null);
                        }
                      }}
                      placeholder="Document your independent fundus assessment or correction rationale..."
                      className={`w-full rounded-xl border-2 px-3 py-2 text-sm text-slate-900 placeholder:text-slate-500 focus:outline-none ${
                        needsNoteError
                          ? "border-red-500 bg-red-50 animate-shake-gentle"
                          : "border-slate-300 focus:border-teal-700"
                      }`}
                    />
                    {needsNoteError && (
                      <p
                        id={`review-note-err-${review.request_id}`}
                        role="alert"
                        className="text-xs font-bold text-red-700 mt-1"
                      >
                        Enter clinical rationale before modifying or rejecting this AI prediction.
                      </p>
                    )}
                  </div>

                  {(review.priority === "urgent" || review.priority === "high") && (
                    <div>
                      <label
                        className={`flex items-start gap-2.5 rounded-xl border-2 px-3 py-2.5 text-xs font-bold cursor-pointer ${
                          confirmErrorId === review.request_id && !confirmedById[review.request_id]
                            ? "border-red-500 bg-red-50 text-red-950 animate-shake-gentle"
                            : "border-slate-200 bg-slate-50 text-slate-800"
                        }`}
                      >
                        <input
                          type="checkbox"
                          checked={Boolean(confirmedById[review.request_id])}
                          aria-invalid={confirmErrorId === review.request_id && !confirmedById[review.request_id]}
                          aria-describedby={
                            confirmErrorId === review.request_id && !confirmedById[review.request_id]
                              ? `review-confirm-err-${review.request_id}`
                              : undefined
                          }
                          onChange={(e) => {
                            setConfirmedById((prev) => ({ ...prev, [review.request_id]: e.target.checked }));
                            if (e.target.checked && confirmErrorId === review.request_id) setConfirmErrorId(null);
                          }}
                          className="mt-0.5 h-4 w-4 accent-teal-700 shrink-0"
                        />
                        <span>
                          I independently inspected the fundus image and attribution map before confirming this {review.priority} finding.
                        </span>
                      </label>
                      {confirmErrorId === review.request_id && !confirmedById[review.request_id] && (
                        <p
                          id={`review-confirm-err-${review.request_id}`}
                          role="alert"
                          className="text-xs font-bold text-red-700 mt-1"
                        >
                          Check this box to attest independent inspection before confirming a {review.priority} finding.
                        </p>
                      )}
                    </div>
                  )}

                  <div className="flex flex-wrap gap-2">
                    <button
                      type="button"
                      onClick={() => handleDecision(review.request_id, "confirmed", review.priority)}
                      disabled={resolve.isPending}
                      className="btn-tactile btn-tactile-success text-xs"
                    >
                      Confirm Finding
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDecision(review.request_id, "modified", review.priority)}
                      disabled={resolve.isPending}
                      className="btn-tactile btn-tactile-amber text-xs"
                    >
                      Modify
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDecision(review.request_id, "rejected", review.priority)}
                      disabled={resolve.isPending}
                      className="btn-tactile btn-tactile-danger text-xs"
                    >
                      Reject
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        ) : (
          <div className="px-5 py-12 text-center space-y-1.5">
            <p className="text-sm font-bold text-slate-800">All caught up — no pending reviews</p>
            <p className="text-xs text-slate-600">
              Low-confidence, complex co-occurrence, and urgent screenings will queue here automatically.
            </p>
          </div>
        )}
      </section>

      <div className="bg-sky-50 border-2 border-sky-300 rounded-2xl p-4 flex items-start gap-3">
        <svg className="w-5 h-5 text-sky-700 shrink-0 mt-0.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2.2}>
          <path strokeLinecap="round" strokeLinejoin="round" d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
        </svg>
        <div>
          <p className="text-sm font-bold text-sky-950">Anti-Rubber-Stamping Oversight</p>
          <p className="text-xs text-sky-900 mt-0.5 leading-relaxed">
            Every override or rejection requires written clinical rationale logged to the tamper-evident
            SHA-256 audit chain, supporting EU AI Act Article 14 human oversight and active learning.
          </p>
        </div>
      </div>
    </div>
  );
}
