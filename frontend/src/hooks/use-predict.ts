"use client";
import { useRef } from "react";
import { useMutation } from "@tanstack/react-query";
import {
  predictImage,
  explainGradCAM,
  explainLIME,
  explainSHAP,
  explainIG,
  explainELI5,
  fetchAvailableMethods,
} from "@/lib/api";
import { useAppStore } from "@/stores/app-store";
import { useToast } from "@/components/ui/toast-provider";

export function usePredict() {
  const {
    setResult,
    threshold,
    addScanToHistory,
    setGradcamResult,
    setLimeResult,
    setShapResult,
    setIgResult,
    setEli5Result,
    setActiveXaiMethod,
  } = useAppStore();
  const { notify } = useToast();
  const activeRunRef = useRef<AbortController | null>(null);

  return useMutation({
    mutationFn: (file: File) => {
      activeRunRef.current?.abort();
      const ctrl = new AbortController();
      activeRunRef.current = ctrl;
      return predictImage(file, threshold, ctrl.signal);
    },
    onSuccess: async (data, file) => {
      setResult(data);
      notify(
        data.clinical.referral_priority === "URGENT" || data.clinical.referral_priority === "EMERGENCY"
          ? "warning"
          : "success",
        "Analysis complete",
        `${data.total_detected} finding${data.total_detected === 1 ? "" : "s"} · ${data.clinical.referral_priority} · ${data.inference_ms}ms`,
      );

      const preview = useAppStore.getState().imagePreview;
      if (preview) {
        addScanToHistory(crypto.randomUUID(), data, preview);
      }

      if (data.predictions.length > 0) {
        const topK = Math.min(data.predictions.length, 3);
        setActiveXaiMethod("gradcam");
        const signal = activeRunRef.current?.signal;

        let available: Record<string, boolean> = {
          gradcam: true,
          lime: true,
          shap: true,
          ig: true,
          eli5: true,
        };
        try {
          const methods = await fetchAvailableMethods();
          available = {
            gradcam: methods?.methods?.gradcam?.available ?? true,
            lime: methods?.methods?.lime?.available ?? true,
            shap: methods?.methods?.shap?.available ?? false,
            ig: methods?.methods?.integrated_gradients?.available ?? true,
            eli5: methods?.methods?.eli5?.available ?? false,
          };
        } catch {
          // Fall back to defaults
        }

        if (signal?.aborted) return;

        const tasks: Promise<void>[] = [];
        const isCurrent = () => !signal?.aborted && useAppStore.getState().imageFile === file;

        if (available.gradcam) {
          tasks.push(
            explainGradCAM(file, topK)
              .then((res) => {
                if (isCurrent()) setGradcamResult(res);
              })
              .catch(() => {}),
          );
        }
        if (available.lime) {
          tasks.push(
            explainLIME(file, topK)
              .then((res) => {
                if (isCurrent()) setLimeResult(res);
              })
              .catch(() => {}),
          );
        }
        if (available.shap) {
          tasks.push(
            explainSHAP(file, topK)
              .then((res) => {
                if (isCurrent()) setShapResult(res);
              })
              .catch(() => {}),
          );
        }
        if (available.ig) {
          tasks.push(
            explainIG(file)
              .then((res) => {
                if (isCurrent()) setIgResult(res);
              })
              .catch(() => {}),
          );
        }
        if (available.eli5) {
          tasks.push(
            explainELI5(file, topK)
              .then((res) => {
                if (isCurrent()) setEli5Result(res);
              })
              .catch(() => {}),
          );
        }

        await Promise.allSettled(tasks);
      }
    },
    onError: (err: Error) => {
      if (err.name === "AbortError") return;
      notify("error", "Screening check failed", err.message);
    },
  });
}
