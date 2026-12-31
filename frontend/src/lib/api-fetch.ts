"use client";
import { useBillingStore, type FeatureLockedPayload, type QuotaPayload } from "@/stores/billing-store";
import { useAuthStore } from "@/stores/auth-store";

export interface ApiFetchOptions extends RequestInit {
  /** When true, do not auto-trigger the paywall/upsell (used for benign GETs that may 402). */
  silent?: boolean;
}

export class ApiError extends Error {
  status: number;
  body: unknown;
  constructor(status: number, message: string, body: unknown) {
    super(message);
    this.status = status;
    this.body = body;
  }
}

let refreshInFlight: Promise<boolean> | null = null;
let unauthorizedRedirectHandler: ((destination: string) => void) | null = null;
let pendingUnauthorizedRedirect: string | null = null;

function hasControlChar(value: string): boolean {
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code <= 0x1f || code === 0x7f) return true;
  }
  return false;
}

export function registerUnauthorizedRedirect(
  handler: ((destination: string) => void) | null,
): void {
  unauthorizedRedirectHandler = handler;
  if (handler && pendingUnauthorizedRedirect) {
    const destination = pendingUnauthorizedRedirect;
    pendingUnauthorizedRedirect = null;
    handler(destination);
  }
}

export function safeNextPath(
  raw: string | null | undefined,
  fallback = "/app/dashboard",
): string {
  if (!raw) return fallback;
  const trimmed = raw.trim();
  if (
    !trimmed.startsWith("/") ||
    trimmed.startsWith("//") ||
    trimmed.includes("\\") ||
    hasControlChar(trimmed)
  ) {
    return fallback;
  }
  try {
    const parsed = new URL(trimmed, "https://local.invalid");
    const normalized = `${parsed.pathname}${parsed.search}${parsed.hash}`;
    if (!normalized.startsWith("/") || normalized.startsWith("//")) {
      return fallback;
    }
    return normalized;
  } catch {
    return fallback;
  }
}

async function callRefresh(): Promise<boolean> {
  if (refreshInFlight) return refreshInFlight;
  refreshInFlight = (async () => {
    try {
      const r = await fetch("/api/v1/auth/refresh", {
        method: "POST",
        credentials: "include",
      });
      return r.ok;
    } catch {
      return false;
    } finally {
      refreshInFlight = null;
    }
  })();
  return refreshInFlight;
}

export async function apiFetch(input: RequestInfo | URL, init?: ApiFetchOptions): Promise<Response> {
  const { silent, ...rest } = init ?? {};
  const opts: RequestInit = {
    credentials: "include",
    ...rest,
  };
  let res = await fetch(input, opts);

  if (res.status === 401) {
    const refreshed = await callRefresh();
    if (refreshed) {
      res = await fetch(input, opts);
    } else if (!silent) {
      useAuthStore.getState().signOut();
      if (typeof window !== "undefined") {
        const { pathname, search } = window.location;
        const onSignIn = pathname === "/sign-in" || pathname.startsWith("/sign-in/");
        if (!onSignIn) {
          const next = encodeURIComponent(safeNextPath(pathname + search));
          const destination = `/sign-in?next=${next}`;
          if (unauthorizedRedirectHandler) {
            unauthorizedRedirectHandler(destination);
          } else {
            pendingUnauthorizedRedirect = destination;
          }
        }
      }
    }
  }

  if (res.status === 402) {
    const body = await res.clone().json().catch(() => null) as { detail?: QuotaPayload } | null;
    const payload = body?.detail;
    if (!silent && payload?.error === "quota_exceeded") {
      useBillingStore.getState().openPaywall(payload);
    }
  }

  if (res.status === 403) {
    const body = await res.clone().json().catch(() => null) as { detail?: FeatureLockedPayload } | null;
    const payload = body?.detail;
    if (!silent && payload?.error === "feature_locked") {
      useBillingStore.getState().openUpsell(payload);
    }
  }

  return res;
}

export async function apiJson<T>(input: RequestInfo | URL, init?: ApiFetchOptions): Promise<T> {
  const res = await apiFetch(input, init);
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }));
    const detail = body?.detail;
    const message = typeof detail === "string" ? detail : body?.message ?? res.statusText;
    throw new ApiError(res.status, message, body);
  }
  return (await res.json()) as T;
}
