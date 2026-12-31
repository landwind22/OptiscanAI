"use client";

export type SoundCue = "step" | "complete" | "attention";

const STORAGE_KEY = "optiscan-sound-cues";
const listeners = new Set<() => void>();
let memoryEnabled: boolean | null = null;

export function subscribeSoundCues(cb: () => void): () => void {
  listeners.add(cb);
  const onStorage = (e: StorageEvent) => {
    if (e.key === STORAGE_KEY || e.key === null) {
      memoryEnabled = null;
      cb();
    }
  };
  if (typeof window !== "undefined") {
    window.addEventListener("storage", onStorage);
  }
  return () => {
    listeners.delete(cb);
    if (typeof window !== "undefined") {
      window.removeEventListener("storage", onStorage);
    }
  };
}

export function isSoundCuesEnabled(): boolean {
  if (memoryEnabled !== null) return memoryEnabled;
  if (typeof window === "undefined") return false;
  try {
    return window.localStorage.getItem(STORAGE_KEY) === "1";
  } catch {
    return false;
  }
}

export function setSoundCuesEnabled(enabled: boolean): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(STORAGE_KEY, enabled ? "1" : "0");
    memoryEnabled = null;
  } catch {
    memoryEnabled = enabled;
  }
  listeners.forEach((cb) => cb());
}

let audioCtx: AudioContext | null = null;

function getCtx(): AudioContext | null {
  if (typeof window === "undefined") return null;
  if (!audioCtx || audioCtx.state === "closed") {
    const Ctor = window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!Ctor) return null;
    try {
      audioCtx = new Ctor();
    } catch {
      return null;
    }
  }
  return audioCtx;
}

export function playCue(cue: SoundCue): void {
  if (!isSoundCuesEnabled()) return;
  const ctx = getCtx();
  if (!ctx) return;
  if (ctx.state === "suspended") {
    void ctx.resume().catch(() => {});
  }
  const now = ctx.currentTime;
  const notes: Record<SoundCue, Array<[number, number, number]>> = {
    step: [[523.25, 0, 0.08]],
    complete: [
      [523.25, 0, 0.09],
      [659.25, 0.09, 0.14],
    ],
    attention: [
      [392.0, 0, 0.1],
      [329.63, 0.11, 0.14],
    ],
  };

  for (const [freq, offset, dur] of notes[cue]) {
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(freq, now + offset);
    gain.gain.setValueAtTime(0.0001, now + offset);
    gain.gain.exponentialRampToValueAtTime(0.06, now + offset + 0.015);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + offset + dur);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now + offset);
    osc.stop(now + offset + dur + 0.02);
  }
}
