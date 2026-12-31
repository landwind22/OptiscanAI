"use client";

import { useEffect, useRef, useCallback, useState } from "react";
import { useVoiceStore } from "@/stores/voice-store";
import { downsampleToPcm16, TARGET_SAMPLE_RATE } from "@/lib/audio-pcm";

const RECONNECT_BASE_MS = 1000;
const RECONNECT_MAX_MS = 30000;

interface VoiceEvent {
  type:
    | "transcription"
    | "partial_transcription"
    | "response_start"
    | "response_chunk"
    | "response_end"
    | "error"
    | "vad_speech_start"
    | "vad_speech_end";
  data?: string;
  error?: string;
  sample_rate?: number;
  timestamp?: number;
}

function buildWsUrl(): string {
  const wsEnv = process.env.NEXT_PUBLIC_WS_URL?.trim();
  if (wsEnv) {
    return `${wsEnv.replace(/\/$/, "")}/v1/voice/stream`;
  }
  const apiBase = process.env.NEXT_PUBLIC_API_URL?.trim();
  if (apiBase) {
    const url = new URL(apiBase);
    const protocol = url.protocol === "https:" ? "wss:" : "ws:";
    return `${protocol}//${url.host}/v1/voice/stream`;
  }
  if (typeof window !== "undefined") {
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${protocol}//${window.location.host}/v1/voice/stream`;
  }
  return "ws://localhost:8088/v1/voice/stream";
}

export interface UseVoiceWebSocketReturn {
  isConnected: boolean;
  isListening: boolean;
  isOffline: boolean;
  lastError: string | null;
  transcript: string;
  partialTranscript: string;
  response: string;
  startListening: () => Promise<void>;
  stopListening: () => void;
  sendImageWithTranscript: (imageDataUrl: string, transcript: string) => void;
}

export function useVoiceWebSocket(): UseVoiceWebSocketReturn {
  const wsRef = useRef<WebSocket | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const playbackCtxRef = useRef<AudioContext | null>(null);
  const playbackCursorRef = useRef(0);
  const activeSourcesRef = useRef<Set<AudioBufferSourceNode>>(new Set());
  const ttsRateRef = useRef(22050);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const reconnectAttemptRef = useRef(0);
  const reconnectTimerRef = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const isUnmountedRef = useRef(false);
  const isStartingRef = useRef(false);
  const bargeInEnabledRef = useRef(true);

  const [isConnected, setIsConnected] = useState(false);
  const [isListening, setIsListening] = useState(false);
  const [lastError, setLastError] = useState<string | null>(null);

  const {
    transcript,
    partialTranscript,
    response,
    isOffline,
    settings,
    setMode,
    setTranscript,
    setPartialTranscript,
    setResponse,
    appendResponseChunk,
    clearResponseChunks,
    setWaveformData,
    setOfflineMode,
    addMessage,
  } = useVoiceStore();

  const stopPlayback = useCallback(() => {
    activeSourcesRef.current.forEach((src) => {
      try {
        src.stop();
      } catch (err) {
        if (!(err instanceof DOMException && err.name === "InvalidStateError")) {
          throw err;
        }
      }
    });
    activeSourcesRef.current.clear();
    playbackCursorRef.current = 0;
  }, []);

  const playPcm16Chunk = useCallback((buffer: ArrayBuffer) => {
    const sampleCount = Math.floor(buffer.byteLength / 2);
    if (sampleCount === 0) return;
    const Ctor = window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!Ctor) return;
    if (!playbackCtxRef.current || playbackCtxRef.current.state === "closed") {
      playbackCtxRef.current = new Ctor();
    }
    const ctx = playbackCtxRef.current;
    if (ctx.state === "suspended") {
      void ctx.resume().catch(() => {});
    }
    const pcm = new Int16Array(buffer, 0, sampleCount);
    const floatBuf = new Float32Array(sampleCount);
    for (let i = 0; i < sampleCount; i++) {
      floatBuf[i] = pcm[i] / 32768;
    }
    const audioBuf = ctx.createBuffer(1, sampleCount, ttsRateRef.current || 22050);
    audioBuf.copyToChannel(floatBuf, 0);
    const source = ctx.createBufferSource();
    source.buffer = audioBuf;
    source.connect(ctx.destination);
    const startAt = Math.max(ctx.currentTime, playbackCursorRef.current);
    playbackCursorRef.current = startAt + audioBuf.duration;
    activeSourcesRef.current.add(source);
    source.onended = () => activeSourcesRef.current.delete(source);
    source.start(startAt);
  }, []);

  useEffect(() => {
    const handleOnline = () => setOfflineMode(false);
    const handleOffline = () => setOfflineMode(true);
    setOfflineMode(!navigator.onLine);
    window.addEventListener("online", handleOnline);
    window.addEventListener("offline", handleOffline);
    return () => {
      window.removeEventListener("online", handleOnline);
      window.removeEventListener("offline", handleOffline);
    };
  }, [setOfflineMode]);

  const handleMessage = useCallback(
    (event: MessageEvent) => {
      if (event.data instanceof ArrayBuffer) {
        playPcm16Chunk(event.data);
        return;
      }

      let parsed: VoiceEvent;
      try {
        parsed = JSON.parse(event.data as string) as VoiceEvent;
      } catch {
        return;
      }

      switch (parsed.type) {
        case "partial_transcription":
          if (parsed.data) setPartialTranscript(parsed.data);
          break;

        case "transcription":
          if (parsed.data) {
            setLastError(null);
            setTranscript(parsed.data);
            addMessage({
              id: crypto.randomUUID(),
              role: "user",
              text: parsed.data,
              timestamp: Date.now(),
            });
          }
          setMode("processing");
          break;

        case "response_start":
          if (typeof parsed.sample_rate === "number" && parsed.sample_rate > 0) {
            ttsRateRef.current = parsed.sample_rate;
          }
          setMode("speaking");
          clearResponseChunks();
          break;

        case "response_chunk":
          if (parsed.data) {
            appendResponseChunk(parsed.data);
            const chunks = useVoiceStore.getState().responseChunks;
            setResponse(chunks.join(""));
          }
          break;

        case "response_end": {
          if (parsed.data === "barge_in") {
            stopPlayback();
            setMode("listening");
            break;
          }
          const fullResponse = useVoiceStore.getState().responseChunks.join("");
          if (fullResponse) {
            setResponse(fullResponse);
            addMessage({
              id: crypto.randomUUID(),
              role: "assistant",
              text: fullResponse,
              timestamp: Date.now(),
            });
          }
          setMode("idle");
          break;
        }

        case "vad_speech_start":
          if (bargeInEnabledRef.current) {
            stopPlayback();
            setMode("listening");
            clearResponseChunks();
          }
          break;

        case "vad_speech_end":
          break;

        case "error":
          setLastError(parsed.error ?? "Voice server error");
          setMode("idle");
          break;
      }
    },
    [
      setMode,
      setTranscript,
      setPartialTranscript,
      setResponse,
      appendResponseChunk,
      clearResponseChunks,
      addMessage,
      playPcm16Chunk,
      stopPlayback,
    ],
  );

  const connectRef = useRef<() => void>(() => {});
  const waveformCleanupRef = useRef<(() => void) | null | undefined>(null);
  const languageRef = useRef(settings.language);
  useEffect(() => {
    bargeInEnabledRef.current = settings.bargeInEnabled;
  }, [settings.bargeInEnabled]);
  useEffect(() => {
    languageRef.current = settings.language;
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "config", language: settings.language }));
    }
  }, [settings.language]);

  const connect = useCallback(() => {
    if (isUnmountedRef.current || isOffline) return;
    if (
      wsRef.current?.readyState === WebSocket.OPEN ||
      wsRef.current?.readyState === WebSocket.CONNECTING
    ) {
      return;
    }

    const url = buildWsUrl();
    const ws = new WebSocket(url);
    ws.binaryType = "arraybuffer";
    wsRef.current = ws;

    ws.onopen = () => {
      if (wsRef.current !== ws) return;
      setIsConnected(true);
      setLastError(null);
      reconnectAttemptRef.current = 0;
      ws.send(JSON.stringify({ type: "config", language: languageRef.current }));
    };

    ws.onmessage = (event) => {
      if (wsRef.current !== ws) return;
      handleMessage(event);
    };

    ws.onerror = () => {
      if (wsRef.current !== ws) return;
      setIsConnected(false);
    };

    ws.onclose = (event) => {
      if (wsRef.current !== ws) return;
      setIsConnected(false);
      wsRef.current = null;
      if (isUnmountedRef.current) return;
      if (event.code === 1008) {
        setLastError("Voice stream closed: authentication or policy rejected.");
        return;
      }
      const attempt = reconnectAttemptRef.current;
      const delay = Math.min(RECONNECT_BASE_MS * Math.pow(2, attempt), RECONNECT_MAX_MS);
      reconnectAttemptRef.current = attempt + 1;
      reconnectTimerRef.current = setTimeout(() => connectRef.current(), delay);
    };
  }, [isOffline, handleMessage]);

  useEffect(() => {
    connectRef.current = connect;
  }, [connect]);

  useEffect(() => {
    isUnmountedRef.current = false;
    if (!isOffline) connect();

    return () => {
      isUnmountedRef.current = true;
      isStartingRef.current = false;
      clearTimeout(reconnectTimerRef.current);
      waveformCleanupRef.current?.();
      waveformCleanupRef.current = null;
      processorRef.current?.disconnect();
      processorRef.current = null;
      streamRef.current?.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
      audioContextRef.current?.close().catch(() => {});
      audioContextRef.current = null;
      stopPlayback();
      playbackCtxRef.current?.close().catch(() => {});
      playbackCtxRef.current = null;
      analyserRef.current = null;
      setIsListening(false);
      wsRef.current?.close();
      wsRef.current = null;
    };
  }, [connect, isOffline, stopPlayback]);

  const startWaveformLoop = useCallback(() => {
    if (!analyserRef.current) return;
    const analyser = analyserRef.current;
    const bufferLength = analyser.fftSize;
    const dataArray = new Float32Array(bufferLength);
    let rafId: number;
    const loop = () => {
      if (isUnmountedRef.current) return;
      analyser.getFloatTimeDomainData(dataArray);
      const downsampled = new Float32Array(128);
      const step = bufferLength / 128;
      for (let i = 0; i < 128; i++) {
        downsampled[i] = dataArray[Math.floor(i * step)];
      }
      setWaveformData(downsampled);
      rafId = requestAnimationFrame(loop);
    };
    loop();
    return () => cancelAnimationFrame(rafId);
  }, [setWaveformData]);

  const startListening = useCallback(async () => {
    if (isListening || isStartingRef.current) return;
    isStartingRef.current = true;
    stopPlayback();

    let stream: MediaStream | null = null;
    let audioCtx: AudioContext | null = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          channelCount: 1,
        },
      });
      if (isUnmountedRef.current) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }

      audioCtx = new AudioContext();
      if (audioCtx.state === "suspended") {
        await audioCtx.resume();
      }
      const source = audioCtx.createMediaStreamSource(stream);
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 2048;
      source.connect(analyser);

      const processor = audioCtx.createScriptProcessor(4096, 1, 1);
      processor.onaudioprocess = (event) => {
        if (wsRef.current?.readyState !== WebSocket.OPEN) return;
        const input = event.inputBuffer.getChannelData(0);
        const pcm16 = downsampleToPcm16(input, audioCtx!.sampleRate, TARGET_SAMPLE_RATE);
        wsRef.current.send(pcm16);
      };
      source.connect(processor);
      processor.connect(audioCtx.destination);

      streamRef.current = stream;
      audioContextRef.current = audioCtx;
      analyserRef.current = analyser;
      processorRef.current = processor;
      waveformCleanupRef.current = startWaveformLoop();

      setLastError(null);
      setIsListening(true);
      setMode("listening");
    } catch (err) {
      stream?.getTracks().forEach((t) => t.stop());
      audioCtx?.close().catch(() => {});
      const isDenied =
        err instanceof DOMException &&
        (err.name === "NotAllowedError" || err.name === "PermissionDeniedError");
      setLastError(
        isDenied
          ? "Microphone permission denied."
          : err instanceof Error && err.message
            ? `Microphone initialization failed: ${err.message}`
            : "Microphone unavailable.",
      );
      setMode("idle");
    } finally {
      isStartingRef.current = false;
    }
  }, [isListening, setMode, startWaveformLoop, stopPlayback]);

  const stopListening = useCallback(() => {
    processorRef.current?.disconnect();
    processorRef.current = null;
    waveformCleanupRef.current?.();
    waveformCleanupRef.current = null;
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    audioContextRef.current?.close().catch(() => {});
    audioContextRef.current = null;
    analyserRef.current = null;
    setIsListening(false);
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "audio_end" }));
      setMode("processing");
    } else {
      setMode("idle");
    }
  }, [setMode]);

  const sendImageWithTranscript = useCallback(
    (imageDataUrl: string, currentTranscript: string) => {
      if (wsRef.current?.readyState === WebSocket.OPEN) {
        wsRef.current.send(
          JSON.stringify({
            type: "image_with_transcript",
            image: imageDataUrl,
            transcript: currentTranscript,
          }),
        );
        setMode("processing");
      } else if (isOffline) {
        const { enqueueOfflineCapture } = useVoiceStore.getState();
        enqueueOfflineCapture({
          id: crypto.randomUUID(),
          transcript: currentTranscript,
          imageDataUrl,
          createdAt: Date.now(),
        });
      }
    },
    [isOffline, setMode],
  );

  return {
    isConnected,
    isListening,
    isOffline,
    lastError,
    transcript,
    partialTranscript,
    response,
    startListening,
    stopListening,
    sendImageWithTranscript,
  };
}
