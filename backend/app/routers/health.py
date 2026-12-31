"""Health, monitoring, and metadata router."""

import asyncio
from dataclasses import asdict

import torch
from fastapi import APIRouter
from fastapi.responses import JSONResponse
from sqlalchemy import text

from backend.app.core.config import settings
from backend.app.core.db import get_engine
from backend.app.core.model_service import model_service
from src.monitoring.health import HealthMonitor

router = APIRouter(tags=["health"])


def get_sla_target_p99_ms() -> float:
    """Resolve p99 SLA threshold from config override or active compute device."""
    if settings.sla_max_latency_p99_ms is not None:
        return float(settings.sla_max_latency_p99_ms)
    return 100.0 if torch.cuda.is_available() else 500.0


# Global health monitor
health_monitor = HealthMonitor(
    max_latency_p99_ms=get_sla_target_p99_ms(),
    max_error_rate=0.05,
)


@router.get("/health")
async def health():
    """Liveness probe — always 200 while the process is up."""
    return {
        "status": "healthy",
        "model_loaded": model_service.is_loaded,
        "device": str(model_service.device) if model_service.device else "not initialized",
        "diseases_count": len(model_service.disease_codes),
    }


@router.get("/health/ready")
async def readiness():
    """Readiness probe — 200 only once the model is loaded and database is ready, else 503.

    The container HEALTHCHECK and Crane Cloud readiness probe point here so
    traffic isn't routed until inference is actually possible.
    """
    if not model_service.is_loaded:
        return JSONResponse(
            status_code=503,
            content={"status": "loading", "model_loaded": False},
        )

    db_ready = True
    if settings.database.enabled:
        engine = get_engine()
        if engine is None:
            return JSONResponse(
                status_code=503,
                content={"status": "starting", "model_loaded": True, "database_ready": False},
            )
        try:
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
        except Exception:
            db_ready = False
            return JSONResponse(
                status_code=503,
                content={"status": "degraded", "model_loaded": True, "database_ready": False},
            )

    from backend.app.core.voice_pipeline import get_voice_status
    from src.agents import llm as agent_llm

    runtime = await asyncio.to_thread(agent_llm.get_runtime_status)
    voice_status = get_voice_status()
    return {
        "status": "ready",
        "model_loaded": True,
        "database_ready": db_ready,
        "local_llm_enabled": settings.local_llm.enabled,
        "offline_rag_enabled": settings.offline_rag.enabled,
        "voice_enabled": settings.voice_first.enabled,
        "voice_ready": bool(voice_status["asr_loaded"] or voice_status["tts_loaded"]),
        "circuit_breakers": {
            k: v.get("state", "closed") for k, v in runtime["circuit_breakers"].items()
        },
    }


@router.get("/health/model")
async def model_health():
    """Detailed model health metrics: latency, throughput, SLA."""
    health_monitor.max_latency = get_sla_target_p99_ms()
    report = health_monitor.report()
    payload = asdict(report)
    payload["sla_target_p99_ms"] = health_monitor.max_latency
    return payload


@router.get("/health/gate")
async def gate_health():
    """Fundus gate v2 operational metrics."""
    from dataclasses import asdict as _asdict

    from src.monitoring.gate_monitor import gate_monitor

    return _asdict(gate_monitor.metrics())


@router.get("/")
async def root():
    return {
        "app": settings.app_name,
        "version": settings.app_version,
        "model_loaded": model_service.is_loaded,
        "gpu_available": torch.cuda.is_available(),
        "diseases": len(model_service.disease_codes),
        "docs": "/docs",
    }
