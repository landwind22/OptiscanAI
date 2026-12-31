#!/usr/bin/env python3
"""Reads LOCAL_LLM__EMBEDDING_URL/MODEL and OFFLINE_RAG__* settings to write
passages.json, embeddings.npy, optional index.faiss, and a versioned bundle tarball."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import httpx
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import settings
from backend.app.core.model_service import DISEASE_NAMES
from backend.app.offline_bundle import OfflineBundleManager
from backend.app.routers.clinical import DISEASE_INFO
from src.data.datamodule import DISEASE_COLUMNS
from src.models.vignn import ClinicalKnowledgeGraph


def build_passages() -> list[dict]:
    kg = ClinicalKnowledgeGraph(disease_names=DISEASE_COLUMNS)
    passages: list[dict] = []

    for code in DISEASE_COLUMNS:
        name = DISEASE_NAMES.get(code, code)
        info = DISEASE_INFO.get(code, {})
        ctx = kg.get_systemic_context(code)
        cooccur = kg.cooccurrence.get(code, [])
        prevalence = kg.uganda_prevalence.get(code)
        parts = [f"{name} ({code})."]
        if info.get("description"):
            parts.append(info["description"])
        if info.get("category"):
            parts.append(
                f"Category: {info['category']}. Severity level: {info.get('severity', 0)}/3."
            )
        if info.get("risk_factors"):
            parts.append("Risk factors: " + ", ".join(info["risk_factors"]) + ".")
        if info.get("treatment"):
            parts.append(
                "Management and treatment considerations: " + ", ".join(info["treatment"]) + "."
            )
        if info.get("urgency"):
            parts.append(f"Referral urgency: {info['urgency']}.")
        if cooccur:
            co_names = [f"{DISEASE_NAMES.get(c, c)} ({c})" for c in cooccur]
            parts.append("Common co-occurring pathologies: " + ", ".join(co_names) + ".")
        if ctx.get("visual_features"):
            parts.append("Fundus visual features: " + ", ".join(ctx["visual_features"]) + ".")
        if prevalence is not None:
            parts.append(f"Uganda clinical prevalence weight: {prevalence:.2f}.")
        if ctx.get("literature"):
            parts.append("References: " + "; ".join(ctx["literature"]) + ".")

        passages.append(
            {
                "id": f"disease_{code.lower()}",
                "text": " ".join(parts),
                "metadata": {
                    "type": "disease_profile",
                    "code": code,
                    "name": name,
                    "category": info.get("category", "OTHER"),
                    "severity": info.get("severity", kg.get_disease_severity(code)),
                },
            }
        )

    protocols = [
        (
            "protocol_referral_triage",
            "RetinalAI Referral Triage Protocol (Uganda & East Africa). "
            "EMERGENCY: CRAO, AION require immediate same-day hospital referral to preserve vision or evaluate giant cell arteritis. "
            "URGENT: DR, CRVO, VH, ODC, MCA, RS, ODE, BRAO require specialist ophthalmology evaluation within 24 to 48 hours. "
            "ROUTINE: BRVO, HR, ARMD, CME, CWS, PRH, RPEC, HPED, MH, PT require scheduled ophthalmology clinic review. "
            "FOLLOW_UP: benign or mild structural findings such as TSLN, MNF, AH, TD, PLQ require monitoring. "
            "All AI-assisted screening outputs require confirmation by a qualified ophthalmologist.",
            {"type": "protocol", "topic": "referral_triage"},
        ),
        (
            "protocol_fundus_quality_gate",
            "Fundus Gate v2 Image Quality Standards. "
            "Pre-inference screening enforces structural checks (RGB, minimum resolution, standard aspect ratio), "
            "statistical checks (red-channel dominance, circular dark aperture, radial sharpness, hue concentration), "
            "and a learned MobileNetV3-Small classifier fused at 60% statistical and 40% learned weights with a 0.70 threshold.",
            {"type": "protocol", "topic": "fundus_gate"},
        ),
        (
            "protocol_uganda_comorbidities",
            "East African Systemic Comorbidity Screening Context. "
            "Screen patients with diabetes for DR, CME, VH, and PRH; hypertension for HR, CRVO, BRVO, and MCA; "
            "advanced HIV (CD4 < 200) for CWS and CMV retinitis (RS); sickle cell disease for PRH and MNF; "
            "and cerebral malaria for malaria retinopathy features (MCA). "
            "Combine clinical history extracted from voice transcripts with fundus classification.",
            {"type": "protocol", "topic": "uganda_comorbidities"},
        ),
    ]
    for pid, text, meta in protocols:
        passages.append({"id": pid, "text": text, "metadata": meta})

    return passages


def embed_passages(passages: list[dict], embed_url: str, model: str) -> np.ndarray:
    url = f"{embed_url.rstrip('/')}/embeddings"
    vectors: list[np.ndarray] = []
    with httpx.Client(timeout=30.0) as client:
        for p in passages:
            resp = client.post(url, json={"model": model, "input": p["text"][:2048]})
            resp.raise_for_status()
            data = resp.json().get("data") or []
            vec = np.asarray(data[0]["embedding"], dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec = vec / norm
            vectors.append(vec)
    return np.vstack(vectors).astype(np.float32)


def detect_embedder_backend(embed_url: str) -> str:
    base = embed_url.rstrip("/")
    root = base[:-3] if base.endswith("/v1") else base
    try:
        resp = httpx.get(f"{root}/health", timeout=2.0)
        if resp.status_code == 200:
            return "llama_server"
    except Exception:
        pass
    try:
        resp = httpx.get(f"{root}/v1/models", timeout=2.0)
        if resp.status_code == 200:
            return "ollama"
    except Exception:
        pass
    return "openai_compatible"


def main() -> int:
    embed_url = settings.local_llm.embedding_url
    embed_model = settings.local_llm.embedding_model
    embedder_backend = detect_embedder_backend(embed_url)
    index_dir = PROJECT_ROOT / settings.offline_rag.index_dir
    source_dir = PROJECT_ROOT / settings.offline_rag.source_dir
    bundles_dir = PROJECT_ROOT / settings.offline_rag.bundles_dir
    index_dir.mkdir(parents=True, exist_ok=True)
    source_dir.mkdir(parents=True, exist_ok=True)
    bundles_dir.mkdir(parents=True, exist_ok=True)

    passages = build_passages()
    t0 = time.perf_counter()
    matrix = embed_passages(passages, embed_url, embed_model)
    elapsed_s = time.perf_counter() - t0

    (index_dir / "passages.json").write_text(json.dumps(passages, indent=2), encoding="utf-8")
    (source_dir / "passages.json").write_text(json.dumps(passages, indent=2), encoding="utf-8")
    np.save(str(index_dir / "embeddings.npy"), matrix)

    try:
        import faiss  # type: ignore[import-untyped]

        idx = faiss.IndexFlatIP(matrix.shape[1])
        idx.add(matrix)
        faiss.write_index(idx, str(index_dir / "index.faiss"))
        backend_name = "faiss"
    except ImportError:
        backend_name = "numpy_cosine"

    meta = {
        "version": "1.0.0",
        "embedder": embedder_backend,
        "embedding_model": embed_model,
        "embed_dim": int(matrix.shape[1]),
        "num_passages": len(passages),
        "index_backend": backend_name,
        "built_at": time.time(),
        "build_duration_s": round(elapsed_s, 3),
    }
    (index_dir / "bundle_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    mgr = OfflineBundleManager(index_dir=str(index_dir), bundles_dir=str(bundles_dir))
    bundle = mgr.build_bundle(version="1.0.0")
    print(
        json.dumps(
            {
                **meta,
                "bundle_path": bundle.path,
                "bundle_size_bytes": bundle.size_bytes,
                "bundle_sha256": bundle.sha256,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
