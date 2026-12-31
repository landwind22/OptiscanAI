"""Agent orchestration API — status, control, event history, and agentic screening."""

import asyncio
import logging
from typing import Optional

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from pydantic import BaseModel

from backend.app.core.config import settings
from backend.app.core.feature_gate import require_tier
from backend.app.core.quota import check_scan_quota_inline, record_scan_usage
from backend.app.core.uploads import read_upload_bounded, validate_and_open_image

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/agents",
    tags=["agents"],
    dependencies=[Depends(require_tier("clinician", feature="agents"))],
)

# Global reference — set during app startup
_orchestrator = None


def set_orchestrator(orchestrator):
    global _orchestrator
    _orchestrator = orchestrator


def _get_orchestrator():
    if _orchestrator is None:
        raise HTTPException(503, "Agent orchestrator not initialized")
    return _orchestrator


@router.get("/status")
async def agent_status():
    """Get status of all autonomous agents."""
    orch = _get_orchestrator()
    return orch.status()


@router.get("/events")
async def agent_events(
    event_type: Optional[str] = None,
    source: Optional[str] = None,
    limit: int = 50,
):
    """Query agent event history."""
    orch = _get_orchestrator()
    from src.agents.event_bus import EventType

    et = None
    if event_type:
        try:
            et = EventType(event_type)
        except ValueError:
            raise HTTPException(
                400, f"Invalid event type: {event_type}. Valid: {[e.value for e in EventType]}"
            )

    events = orch.bus.get_history(event_type=et, source=source, limit=limit)
    return {
        "total": len(events),
        "events": [
            {
                "event_id": e.event_id,
                "type": e.type.value,
                "source": e.source,
                "timestamp": e.timestamp,
                "data": e.data,
            }
            for e in events
        ],
    }


@router.get("/compliance")
async def compliance_report():
    """Generate on-demand compliance report from the governance agent."""
    orch = _get_orchestrator()
    gov = orch.governance
    if not gov:
        raise HTTPException(503, "Governance agent not available")

    result = await gov.use_tool("generate_compliance_report")
    if not result.success:
        raise HTTPException(500, result.error)
    return result.data


class ScreeningRequest(BaseModel):
    scan_id: str = ""


@router.get("/tools")
async def list_agent_tools():
    """List all tools available across all agents."""
    orch = _get_orchestrator()
    tools = {}
    for name, agent in orch._agents.items():
        tools[name] = agent.tools_available
    return {"agents": tools, "total_tools": sum(len(t) for t in tools.values())}


@router.post("/screen")
async def agentic_screen(
    file: UploadFile = File(...),
    threshold: Optional[float] = Query(None, ge=0.0, le=1.0),
    voice_transcript: str = Form(""),
    request: Request = None,
    response: Response = None,
):
    """Run the full LangGraph agentic screening pipeline."""
    contents = await read_upload_bounded(file, settings.max_upload_size)
    image = validate_and_open_image(contents)

    billing_ctx = await check_scan_quota_inline(request, response) if request is not None else None

    from src.data.fundus_gate_v2 import gate_image

    gate_result = await asyncio.to_thread(gate_image, image)
    if not gate_result.passed:
        detail = {
            "error": "non_fundus_image",
            "message": gate_result.reason,
            "confidence": gate_result.confidence,
            "layer": gate_result.layer,
            "checks": gate_result.checks,
        }
        if hasattr(gate_result, "fused_confidence"):
            detail["fundus_confidence"] = gate_result.fused_confidence
        if hasattr(gate_result, "failed_checks") and gate_result.failed_checks:
            detail["failed_checks"] = gate_result.failed_checks
        if hasattr(gate_result, "suggested_action") and gate_result.suggested_action:
            detail["suggestion"] = gate_result.suggested_action
        raise HTTPException(422, detail=detail)

    import uuid

    from src.agents.graph import run_screening

    scan_id = str(uuid.uuid4())[:8]
    try:
        report = await run_screening(
            image, scan_id=scan_id, threshold=threshold, voice_transcript=voice_transcript
        )
    except Exception as e:
        logger.error(f"Agentic screening failed: {e}", exc_info=True)
        raise HTTPException(500, f"Screening pipeline failed: {type(e).__name__}")

    if "error" in report and report.get("status") == "error":
        raise HTTPException(503, report["error"])

    if billing_ctx is not None:
        try:
            await record_scan_usage(billing_ctx, scan_id)
        except Exception as exc:
            logger.warning("Failed to record agentic scan usage: %s", exc)

    return {"success": True, "scan_id": scan_id, "report": report}


@router.get("/graph/info")
async def graph_info():
    """Describe the LangGraph screening workflow topology and active LLM runtime."""
    from src.agents import llm

    local_health = await llm.check_local_llm_health()
    return {
        "framework": "LangGraph + Local GGUF (llama.cpp)",
        "graph_nodes": [
            "classify",
            "extract_history",
            "triage",
            "reason",
            "explain",
            "review",
            "report",
        ],
        "conditional_edges": {
            "reason → explain|review|report": "3-way branch based on triage decisions",
            "explain → review|report": "2-way branch after explainability",
        },
        "llm_nodes": ["extract_history", "triage", "report"],
        "deterministic_nodes": ["classify", "reason", "explain", "review"],
        "llm_available": llm.is_available(),
        "active_provider": llm.get_provider(),
        "active_model": llm.get_model(),
        "fallback_chain": llm.get_fallback_chain(),
        "local_llm": local_health,
    }
