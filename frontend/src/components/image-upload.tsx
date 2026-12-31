"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import { useAppStore } from "@/stores/app-store";
import { usePredict } from "@/hooks/use-predict";

interface ImageUploadProps {
  onStatusChange?: (state: { isPending: boolean; isError: boolean }) => void;
}

export function ImageUpload({ onStatusChange }: ImageUploadProps) {
  const { imageFile, imagePreview, setImage, clearImage } = useAppStore();
  const predict = usePredict();
  const [isDragging, setIsDragging] = useState(false);
  const predictMutateRef = useRef(predict.mutate);
  const predictResetRef = useRef(predict.reset);
  const predictPendingRef = useRef(predict.isPending);
  const imageFileRef = useRef(imageFile);

  useEffect(() => {
    predictMutateRef.current = predict.mutate;
    predictResetRef.current = predict.reset;
    predictPendingRef.current = predict.isPending;
    imageFileRef.current = imageFile;
  }, [predict.mutate, predict.reset, predict.isPending, imageFile]);

  useEffect(() => {
    onStatusChange?.({ isPending: predict.isPending, isError: predict.isError });
  }, [predict.isPending, predict.isError, onStatusChange]);

  useEffect(() => {
    const isEditable = (target: EventTarget | null) => {
      if (!(target instanceof HTMLElement)) return false;
      return ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName) || target.isContentEditable;
    };
    const onPaste = (e: ClipboardEvent) => {
      if (isEditable(e.target)) return;
      const items = e.clipboardData?.items;
      if (!items) return;
      for (let i = 0; i < items.length; i++) {
        if (items[i].type === "image/jpeg" || items[i].type === "image/png") {
          const file = items[i].getAsFile();
          if (file) {
            predictResetRef.current();
            setImage(file);
            break;
          }
        }
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.repeat || isEditable(e.target)) return;
      if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && imageFileRef.current && !predictPendingRef.current) {
        e.preventDefault();
        predictMutateRef.current(imageFileRef.current);
      }
    };
    window.addEventListener("paste", onPaste);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("paste", onPaste);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [setImage]);

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setIsDragging(false);
      const file = e.dataTransfer.files[0];
      if (file?.type.startsWith("image/")) {
        predict.reset();
        setImage(file);
      }
    },
    [setImage, predict],
  );

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      predict.reset();
      setImage(file);
    }
  };

  return (
    <div className="space-y-3.5">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        className={`rounded-2xl border-2 border-dashed p-5 sm:p-6 text-center transition-colors cursor-pointer ${
          isDragging
            ? "border-teal-700 bg-teal-50"
            : imagePreview
              ? "border-slate-300 bg-white"
              : "border-slate-300 bg-slate-50 hover:border-teal-600 hover:bg-teal-50/60"
        }`}
      >
        <label className="cursor-pointer block">
          <input
            type="file"
            accept="image/jpeg,image/png"
            onChange={handleChange}
            className="hidden"
            aria-label="Upload retinal fundus image"
          />
          {imagePreview ? (
            <div className="space-y-2.5">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={imagePreview}
                alt="Retinal fundus preview"
                className="mx-auto max-h-56 w-auto rounded-xl border-2 border-slate-200 object-contain"
              />
              <div className="text-xs font-medium text-slate-600 truncate px-2 tabular-nums">
                {imageFile?.name} ({((imageFile?.size ?? 0) / 1024).toFixed(0)} KB)
              </div>
            </div>
          ) : (
            <div className="space-y-3 py-4">
              <div className="mx-auto w-14 h-14 rounded-2xl bg-teal-100 border-2 border-teal-300 flex items-center justify-center">
                <svg className="h-7 w-7 text-teal-800" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M12 16v-8m0 0l-3 3m3-3l3 3M6.75 19.25h10.5A2.25 2.25 0 0019.5 17V7A2.25 2.25 0 0017.25 4.75H6.75A2.25 2.25 0 004.5 7v10a2.25 2.25 0 002.25 2.25z" />
                </svg>
              </div>
              <div>
                <p className="text-sm font-bold text-slate-900">
                  Drop retinal fundus image here
                </p>
                <p className="text-xs text-slate-600 mt-1">
                  or tap to browse, paste from clipboard (Ctrl+V) — JPEG or PNG, max 10 MB
                </p>
              </div>
            </div>
          )}
        </label>
      </div>

      {imageFile && (
        <div className="flex gap-3">
          <button
            type="button"
            onClick={() => predict.mutate(imageFile)}
            disabled={predict.isPending}
            className="btn-tactile btn-tactile-primary flex-1"
          >
            {predict.isPending ? (
              <>
                <svg className="w-4 h-4 animate-spin" fill="none" viewBox="0 0 24 24" aria-hidden="true">
                  <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                  <path className="opacity-90" fill="currentColor" d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z" />
                </svg>
                Analyzing...
              </>
            ) : (
              <>
                <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2.3}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
                </svg>
                Analyze Fundus Image
              </>
            )}
          </button>
          <button
            type="button"
            onClick={() => {
              predict.reset();
              clearImage();
            }}
            className="btn-tactile btn-tactile-secondary"
            aria-label="Clear uploaded image"
          >
            Clear
          </button>
        </div>
      )}

      {predict.isError && (
        <div className="bg-red-50 border-2 border-red-300 text-red-950 rounded-2xl p-4 text-sm flex items-start gap-3 animate-shake-gentle" role="alert">
          <span className="w-7 h-7 rounded-full bg-red-600 text-white shrink-0 flex items-center justify-center" aria-hidden="true">
            <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2.5}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
            </svg>
          </span>
          <div className="space-y-1.5 flex-1">
            <p className="font-bold">Fundus check did not pass</p>
            <p className="text-xs leading-relaxed">{predict.error.message}</p>
            <p className="text-xs text-red-900">
              Capture tip: center the circular retina inside the frame with even illumination and avoid glare or non-retinal photos.
            </p>
            <button
              type="button"
              onClick={() => imageFile && predict.mutate(imageFile)}
              className="btn-tactile btn-tactile-danger text-xs min-h-[38px] py-1.5 px-3 mt-1"
            >
              Retry Analysis
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
