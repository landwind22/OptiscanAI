"use client";
import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";

export type ToastTone = "success" | "warning" | "error" | "info";

interface ToastItem {
  id: string;
  tone: ToastTone;
  title: string;
  message?: string;
}

interface ToastContextValue {
  notify: (tone: ToastTone, title: string, message?: string) => void;
}

const ToastContext = createContext<ToastContextValue>({ notify: () => {} });

export function useToast() {
  return useContext(ToastContext);
}

const TONE_STYLES: Record<ToastTone, { box: string; iconBg: string; path: string }> = {
  success: {
    box: "border-emerald-600 bg-emerald-50 text-emerald-950",
    iconBg: "bg-emerald-600 text-white",
    path: "M5 13l4 4L19 7",
  },
  warning: {
    box: "border-amber-600 bg-amber-50 text-amber-950",
    iconBg: "bg-amber-600 text-white",
    path: "M12 9v4m0 4h.01M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z",
  },
  error: {
    box: "border-red-600 bg-red-50 text-red-950",
    iconBg: "bg-red-600 text-white",
    path: "M6 18L18 6M6 6l12 12",
  },
  info: {
    box: "border-sky-600 bg-sky-50 text-sky-950",
    iconBg: "bg-sky-600 text-white",
    path: "M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z",
  },
};

export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<ToastItem[]>([]);
  const itemsRef = useRef<ToastItem[]>([]);
  const timersRef = useRef<Map<string, number>>(new Map());

  const dismiss = useCallback((id: string) => {
    const timer = timersRef.current.get(id);
    if (timer !== undefined) {
      window.clearTimeout(timer);
      timersRef.current.delete(id);
    }
    const next = itemsRef.current.filter((item) => item.id !== id);
    itemsRef.current = next;
    setItems(next);
  }, []);

  const notify = useCallback(
    (tone: ToastTone, title: string, message?: string) => {
      const id = crypto.randomUUID();
      const prev = itemsRef.current;
      const evicted = prev.length > 3 ? prev.slice(0, prev.length - 3) : [];
      for (const item of evicted) {
        const t = timersRef.current.get(item.id);
        if (t !== undefined) {
          window.clearTimeout(t);
          timersRef.current.delete(item.id);
        }
      }
      const next = [...prev.slice(-3), { id, tone, title, message }];
      itemsRef.current = next;
      setItems(next);
      const timer = window.setTimeout(() => dismiss(id), tone === "error" ? 6500 : 4500);
      timersRef.current.set(id, timer);
    },
    [dismiss],
  );

  useEffect(() => {
    const timers = timersRef.current;
    return () => {
      timers.forEach((timer) => window.clearTimeout(timer));
      timers.clear();
    };
  }, []);

  return (
    <ToastContext.Provider value={{ notify }}>
      {children}
      <div
        className="fixed bottom-20 lg:bottom-5 right-4 z-[60] flex flex-col gap-2.5 w-[min(92vw,360px)] pointer-events-none"
        aria-relevant="additions"
      >
        {items.map((item) => {
          const style = TONE_STYLES[item.tone];
          const urgent = item.tone === "error" || item.tone === "warning";
          return (
            <div
              key={item.id}
              role={urgent ? "alert" : "status"}
              aria-live={urgent ? "assertive" : "polite"}
              className={`pointer-events-auto rounded-2xl border-2 p-3.5 shadow-lg flex items-start gap-3 animate-pop-in ${style.box}`}
            >
              <span
                className={`w-7 h-7 rounded-full shrink-0 flex items-center justify-center ${style.iconBg}`}
                aria-hidden="true"
              >
                <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2.5}>
                  <path strokeLinecap="round" strokeLinejoin="round" d={style.path} />
                </svg>
              </span>
              <div className="flex-1 min-w-0">
                <p className="text-sm font-bold leading-snug">{item.title}</p>
                {item.message && <p className="text-xs opacity-90 mt-0.5 leading-snug">{item.message}</p>}
              </div>
              <button
                type="button"
                onClick={() => dismiss(item.id)}
                className="min-w-[32px] min-h-[32px] flex items-center justify-center rounded-lg hover:bg-black/5 shrink-0"
                aria-label="Dismiss notification"
              >
                <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
                </svg>
              </button>
            </div>
          );
        })}
      </div>
    </ToastContext.Provider>
  );
}
