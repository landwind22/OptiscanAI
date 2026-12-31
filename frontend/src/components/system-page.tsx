"use client";
import { useSyncExternalStore } from "react";
import { useQuery } from "@tanstack/react-query";
import { fetchSystemInfo, fetchKnowledgeGraph, fetchAgentStatus, fetchAgentEvents } from "@/lib/api";
import { BenchmarkPanel } from "@/components/benchmark-panel";
import {
  isSoundCuesEnabled,
  playCue,
  setSoundCuesEnabled,
  subscribeSoundCues,
} from "@/lib/sound-cues";

function InfoRow({ label, value, badge }: { label: string; value: string | number | null; badge?: "green" | "amber" | "red" }) {
  const badgeColors = {
    green: "bg-emerald-50 text-emerald-900 border-emerald-300",
    amber: "bg-amber-50 text-amber-900 border-amber-300",
    red: "bg-red-50 text-red-900 border-red-300",
  };
  return (
    <div className="flex items-center justify-between py-2.5 border-b border-slate-100 last:border-0 gap-3">
      <span className="text-sm text-slate-600 font-medium">{label}</span>
      {badge ? (
        <span className={`text-xs font-bold px-2.5 py-0.5 rounded-full border ${badgeColors[badge]}`}>
          {String(value)}
        </span>
      ) : (
        <span className="text-sm font-bold text-slate-900 font-mono tabular-nums text-right">{String(value ?? "N/A")}</span>
      )}
    </div>
  );
}

export function SystemPage() {
  const sysInfo = useQuery({ queryKey: ["system-info"], queryFn: fetchSystemInfo, staleTime: 60_000 });
  const kg = useQuery({ queryKey: ["knowledge-graph"], queryFn: fetchKnowledgeGraph, staleTime: 300_000 });
  const agentStatus = useQuery({ queryKey: ["agent-status"], queryFn: fetchAgentStatus, refetchInterval: 10_000 });
  const agentEvents = useQuery({ queryKey: ["agent-events"], queryFn: () => fetchAgentEvents(15), refetchInterval: 10_000 });

  const sys = sysInfo.data;
  const soundEnabled = useSyncExternalStore(subscribeSoundCues, isSoundCuesEnabled, () => false);

  return (
    <div className="space-y-4 sm:space-y-6 animate-fade-in">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-extrabold text-slate-900 tracking-tight">System Status</h1>
          <p className="text-sm text-slate-600 mt-0.5">Infrastructure, local AI models, voice stack, and compliance</p>
        </div>
        <button
          type="button"
          onClick={() => {
            const next = !soundEnabled;
            setSoundCuesEnabled(next);
            if (next) playCue("step");
          }}
          className={`btn-tactile text-xs ${soundEnabled ? "btn-tactile-primary" : "btn-tactile-secondary"}`}
          aria-pressed={soundEnabled}
        >
          Sound Cues: {soundEnabled ? "On" : "Off"}
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 sm:gap-6">
        <section className="card-tactile">
          <div className="px-5 py-4 border-b-2 border-slate-200 bg-slate-50">
            <h2 className="font-bold text-base text-slate-900">Platform</h2>
          </div>
          <div className="px-4 sm:px-5 py-3">
            {sys ? (
              <>
                <InfoRow label="Name" value={sys.platform.name} />
                <InfoRow label="Version" value={sys.platform.version} />
                <InfoRow label="Environment" value={sys.platform.environment}
                         badge={sys.platform.environment === "production" ? "green" : "amber"} />
                <InfoRow label="Regulatory Mode" value={sys.platform.regulatory_mode}
                         badge={sys.platform.regulatory_mode === "research" ? "amber" : "green"} />
              </>
            ) : (
              <div className="py-4 text-sm text-slate-600 font-medium text-center">Loading...</div>
            )}
          </div>
        </section>

        <section className="card-tactile">
          <div className="px-5 py-4 border-b-2 border-slate-200 bg-slate-50">
            <h2 className="font-bold text-base text-slate-900">Infrastructure</h2>
          </div>
          <div className="px-4 sm:px-5 py-3">
            {sys ? (
              <>
                <InfoRow label="Python" value={sys.infrastructure.python_version} />
                <InfoRow label="PyTorch" value={sys.infrastructure.pytorch_version} />
                <InfoRow label="CUDA" value={sys.infrastructure.cuda_available ? sys.infrastructure.cuda_version : "CPU Only"}
                         badge={sys.infrastructure.cuda_available ? "green" : "amber"} />
                <InfoRow label="GPU" value={sys.infrastructure.gpu ?? "None"} />
                <InfoRow label="GPU Memory" value={sys.infrastructure.gpu_memory ?? "N/A"} />
                <InfoRow label="Device" value={sys.infrastructure.device} />
              </>
            ) : (
              <div className="py-4 text-sm text-slate-600 font-medium text-center">Loading...</div>
            )}
          </div>
        </section>

        <section className="card-tactile">
          <div className="px-5 py-4 border-b-2 border-slate-200 bg-slate-50">
            <h2 className="font-bold text-base text-slate-900">Model</h2>
          </div>
          <div className="px-4 sm:px-5 py-3">
            {sys ? (
              <>
                <InfoRow label="Architecture" value={sys.model.name.toUpperCase()} />
                <InfoRow label="Status" value={sys.model.loaded ? "Loaded" : "Demo Mode"}
                         badge={sys.model.loaded ? "green" : "amber"} />
                <InfoRow label="Disease Classes" value={sys.model.diseases_covered} />
                <InfoRow label="KG Relationships" value={sys.model.knowledge_graph_edges} />
                <InfoRow label="Threshold Mode" value={sys.model.threshold_source} />
              </>
            ) : (
              <div className="py-4 text-sm text-slate-600 font-medium text-center">Loading...</div>
            )}
          </div>
        </section>

        <section className="card-tactile">
          <div className="px-5 py-4 border-b-2 border-slate-200 bg-slate-50">
            <h2 className="font-bold text-base text-slate-900">Regulatory Compliance</h2>
          </div>
          <div className="px-5 py-3">
            {sys ? (
              <>
                <InfoRow label="EU AI Act (2024/1689 · 2026/1744)" value={sys.compliance.eu_ai_act.replace(/_/g, " ")}
                         badge={sys.compliance.eu_ai_act === "conformity_ready" ? "green" : "amber"} />
                <InfoRow label="FDA SaMD" value={sys.compliance.fda_samd.replace(/_/g, " ")}
                         badge="amber" />
                <InfoRow label="Data Governance" value={sys.compliance.data_governance ? "Active" : "Inactive"}
                         badge={sys.compliance.data_governance ? "green" : "red"} />
                <InfoRow label="Model Cards" value={sys.compliance.model_cards ? "Active" : "Inactive"}
                         badge={sys.compliance.model_cards ? "green" : "red"} />
                <InfoRow label="Fairness Evaluation" value={sys.compliance.fairness_evaluation ? "Active" : "Inactive"}
                         badge={sys.compliance.fairness_evaluation ? "green" : "red"} />
                <InfoRow label="Audit Trail" value={sys.compliance.prediction_logging ? "Active" : "Inactive"}
                         badge={sys.compliance.prediction_logging ? "green" : "red"} />
              </>
            ) : (
              <div className="py-4 text-sm text-slate-600 font-medium text-center">Loading...</div>
            )}
          </div>
        </section>
      </div>

      {sys?.voice && (
        <section className="card-tactile">
          <div className="px-5 py-4 border-b-2 border-slate-200 bg-slate-50 flex items-center justify-between gap-2">
            <h2 className="font-bold text-base text-slate-900">Local Voice &amp; Speech (GGML / ONNX)</h2>
            <span
              className={`text-xs font-bold px-2.5 py-0.5 rounded-full border ${
                sys.voice.asr_loaded && sys.voice.tts_loaded
                  ? "bg-emerald-50 text-emerald-900 border-emerald-300"
                  : "bg-amber-50 text-amber-900 border-amber-300"
              }`}
            >
              {sys.voice.asr_loaded && sys.voice.tts_loaded ? "Ready" : sys.voice.enabled ? "Partial / Stub" : "Disabled"}
            </span>
          </div>
          <div className="px-5 py-2 grid grid-cols-1 md:grid-cols-2 md:gap-x-8">
            <InfoRow label="ASR Backend" value={sys.voice.asr_backend} badge={sys.voice.asr_loaded ? "green" : "amber"} />
            <InfoRow label="TTS Backend" value={sys.voice.tts_backend} badge={sys.voice.tts_loaded ? "green" : "amber"} />
            <InfoRow label="ASR Model" value={sys.voice.asr_model} />
            <InfoRow label="TTS Model" value={sys.voice.tts_model} />
            <InfoRow label="TTS Sample Rate" value={`${sys.voice.tts_sample_rate} Hz`} />
            <InfoRow label="VAD Ready" value={sys.voice.vad_ready ? "Yes" : "No"} badge={sys.voice.vad_ready ? "green" : "amber"} />
          </div>
        </section>
      )}

      {/* Autonomous Agents */}
      {agentStatus.data && (
        <section className="card-tactile">
          <div className="px-5 py-4 border-b-2 border-slate-200 bg-slate-50 flex items-center justify-between">
            <h2 className="font-bold text-base text-slate-900">Autonomous Agents</h2>
            <span className="text-xs font-bold text-slate-600 font-mono tabular-nums">
              {agentStatus.data.event_bus.total_events} events
            </span>
          </div>
          <div className="p-4 sm:p-5 space-y-3">
            {Object.entries(agentStatus.data.agents).map(([key, agent]) => {
              const statusColor = agent.status === "running" ? "bg-emerald-500" : agent.status === "error" ? "bg-red-500" : "bg-slate-400";
              return (
                <div key={key} className="flex items-start gap-3 p-3.5 bg-slate-50 rounded-xl border border-slate-200">
                  <span className={`w-2.5 h-2.5 rounded-full mt-1.5 shrink-0 ${statusColor} ${agent.status === "running" ? "animate-pulse-dot" : ""}`} />
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-sm font-bold text-slate-800">{agent.name}</span>
                      <span className={`text-xs px-2.5 py-0.5 rounded-full font-bold border ${
                        agent.status === "running" ? "bg-emerald-50 text-emerald-900 border-emerald-300" :
                        agent.status === "error" ? "bg-red-50 text-red-900 border-red-300" :
                        "bg-slate-100 text-slate-700 border-slate-300"
                      }`}>{agent.status}</span>
                    </div>
                    <div className="flex flex-wrap gap-x-4 gap-y-1 mt-1 text-xs text-slate-600 tabular-nums">
                      <span>Actions: <strong className="text-slate-900">{agent.actions_taken}</strong></span>
                      <span>Errors: <strong className={agent.errors > 0 ? "text-red-700" : "text-slate-900"}>{agent.errors}</strong></span>
                      {agent.last_action && <span>Last: {agent.last_action}</span>}
                    </div>
                    <div className="flex flex-wrap gap-1.5 mt-2">
                      {agent.tools.map((tool) => (
                        <span key={tool} className="text-xs bg-white border border-slate-200 text-slate-700 font-medium px-2 py-0.5 rounded-md">
                          {tool}
                        </span>
                      ))}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* Agent Event Stream */}
      {agentEvents.data && agentEvents.data.events.length > 0 && (
        <section className="card-tactile">
          <div className="px-5 py-4 border-b-2 border-slate-200 bg-slate-50">
            <h2 className="font-bold text-base text-slate-900">Agent Event Stream</h2>
          </div>
          <div className="max-h-64 overflow-y-auto divide-y divide-slate-100">
            {agentEvents.data.events.map((evt) => (
              <div key={evt.event_id} className="px-5 py-2.5 flex items-center gap-3 text-xs">
                <span className="font-mono text-slate-600 w-20 shrink-0 tabular-nums">
                  {new Date(evt.timestamp).toLocaleTimeString()}
                </span>
                <span className="font-mono font-bold text-teal-800 w-36 shrink-0 truncate">{evt.type}</span>
                <span className="text-slate-600 truncate">{evt.source}</span>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Knowledge Graph Summary */}
      {kg.data && (
        <section className="card-tactile">
          <div className="px-5 py-4 border-b-2 border-slate-200 bg-slate-50">
            <h2 className="font-bold text-base text-slate-900">Clinical Knowledge Graph</h2>
          </div>
          <div className="p-4 sm:p-5">
            <div className="grid grid-cols-3 gap-4 sm:gap-6 mb-4 tabular-nums">
              <div className="text-center">
                <div className="text-2xl font-extrabold text-teal-800">{kg.data.diseases}</div>
                <div className="text-xs font-bold text-slate-600">Diseases</div>
              </div>
              <div className="text-center">
                <div className="text-2xl font-extrabold text-teal-800">{kg.data.edges}</div>
                <div className="text-xs font-bold text-slate-600">Relationships</div>
              </div>
              <div className="text-center">
                <div className="text-2xl font-extrabold text-teal-800">{Object.keys(kg.data.categories).length}</div>
                <div className="text-xs font-bold text-slate-600">Categories</div>
              </div>
            </div>
            <div className="flex flex-wrap gap-2">
              {Object.entries(kg.data.categories).map(([cat, diseases]) => (
                <span key={cat} className="text-xs font-bold bg-slate-100 text-slate-700 border border-slate-200 px-2.5 py-1 rounded-full">
                  {cat.replace(/_/g, " ")} ({(diseases as string[]).length})
                </span>
              ))}
            </div>
          </div>
        </section>
      )}

      {sys && (sys.local_llm || sys.offline_rag) && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 sm:gap-6">
          {sys.local_llm && (
            <section className="card-tactile">
              <div className="px-5 py-4 border-b-2 border-slate-200 bg-slate-50 flex items-center justify-between">
                <h2 className="font-bold text-base text-slate-900">Local Quantized GGUF Runtime</h2>
                <span
                  className={`text-xs font-bold px-2.5 py-0.5 rounded-full border ${
                    sys.local_llm.reachable
                      ? "bg-emerald-50 text-emerald-900 border-emerald-300"
                      : "bg-amber-50 text-amber-900 border-amber-300"
                  }`}
                >
                  {sys.local_llm.reachable ? "Reachable" : "Unavailable"}
                </span>
              </div>
              <div className="px-5 py-2">
                <InfoRow label="Active Provider" value={sys.local_llm.active_provider} />
                <InfoRow label="Chat Model" value={sys.local_llm.active_model} />
                <InfoRow
                  label="Embedding Server"
                  value={sys.local_llm.embedding_reachable ? sys.local_llm.embedding_model : "Offline"}
                  badge={sys.local_llm.embedding_reachable ? "green" : "amber"}
                />
                <InfoRow
                  label="Fallback Chain"
                  value={sys.local_llm.fallback_chain.join(" → ")}
                />
                <InfoRow
                  label="Response Cache"
                  value={`${sys.local_llm.cache.entries}/${sys.local_llm.cache.max_entries} (hits: ${sys.local_llm.cache.hits})`}
                />
                {Object.entries(sys.local_llm.circuit_breakers).map(([name, cb]) => (
                  <InfoRow
                    key={name}
                    label={`Breaker: ${name}`}
                    value={cb.state.toUpperCase()}
                    badge={cb.state === "closed" ? "green" : cb.state === "half_open" ? "amber" : "red"}
                  />
                ))}
              </div>
            </section>
          )}

          {sys.offline_rag && (
            <section className="card-tactile">
              <div className="px-5 py-4 border-b-2 border-slate-200 bg-slate-50 flex items-center justify-between">
                <h2 className="font-bold text-base text-slate-900">Offline Clinical RAG</h2>
                <span
                  className={`text-xs font-bold px-2.5 py-0.5 rounded-full border ${
                    sys.offline_rag.loaded
                      ? "bg-emerald-50 text-emerald-900 border-emerald-300"
                      : "bg-slate-100 text-slate-700 border-slate-300"
                  }`}
                >
                  {sys.offline_rag.loaded
                    ? "Index Loaded"
                    : sys.offline_rag.enabled
                      ? "Not Loaded"
                      : "Disabled"}
                </span>
              </div>
              <div className="px-5 py-2">
                <InfoRow label="Enabled" value={sys.offline_rag.enabled ? "Yes" : "No"} badge={sys.offline_rag.enabled ? "green" : "amber"} />
                <InfoRow label="Passages Indexed" value={sys.offline_rag.num_passages ?? 0} />
                <InfoRow label="Embedder" value={sys.offline_rag.embedder_type ?? "none"} />
                <InfoRow label="Vector Backend" value={sys.offline_rag.index_backend ?? "none"} />
                <InfoRow label="Embedding Dim" value={sys.offline_rag.embed_dim ?? 0} />
                <InfoRow label="SLA p99 Target" value={`${sys.infrastructure.sla_target_p99_ms ?? 500} ms`} />
              </div>
            </section>
          )}
        </div>
      )}

      {/* Performance Benchmarks */}
      <div className="space-y-2.5">
        <h2 className="text-sm font-bold text-slate-900">
          Live Performance Metrics
        </h2>
        <BenchmarkPanel />
      </div>
    </div>
  );
}
