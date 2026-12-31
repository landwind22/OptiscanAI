"""Prediction router - image upload, fundus gating, and inference."""

import asyncio
import logging
import uuid
from typing import Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, Response, UploadFile

from backend.app.core.auth import TokenPayload, get_current_user
from backend.app.core.config import settings
from backend.app.core.model_service import model_service
from backend.app.core.prediction_logger import prediction_logger
from backend.app.core.quota import check_scan_quota_inline, record_scan_usage
from backend.app.core.uploads import read_upload_bounded, validate_and_open_image
from backend.app.routers.health import health_monitor

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["prediction"])


@router.post("/predict")
async def predict(
    file: UploadFile = File(...),
    threshold: Optional[float] = Query(None, ge=0.0, le=1.0),
    request: Request = None,
    response: Response = None,
    user: TokenPayload = Depends(get_current_user),
):
    """Predict retinal diseases from uploaded fundus image.

    Images pass through a 3-layer fundus validation gate:
    1. Structural: format, resolution, aspect ratio, color mode
    2. Statistical: channel histograms, red dominance, dark border, center brightness
    3. Post-inference OOD: flags results if model confidence is near-zero across all diseases
    """
    contents = await read_upload_bounded(file, settings.max_upload_size)
    image = validate_and_open_image(contents)

    # ── Quota enforcement (when billing is enabled) ──
    billing_ctx = await check_scan_quota_inline(request, response) if request is not None else None

    # ── Fundus image gating (pre-inference) ──
    from src.data.fundus_gate_v2 import gate_image, gate_predictions

    gate_result = await asyncio.to_thread(gate_image, image)
    if not gate_result.passed:
        logger.info(
            "Image rejected by fundus gate v2 (%s): %s",
            gate_result.layer,
            gate_result.reason,
        )
        # Log rejection for audit trail
        request_id = (
            getattr(request.state, "request_id", str(uuid.uuid4()))
            if request
            else str(uuid.uuid4())
        )
        prediction_logger.log_gate_rejection(
            request_id=request_id,
            user=user.sub if user else "anonymous",
            gate_result=gate_result,
            image_size=(image.width, image.height),
        )
        # Record in gate monitor
        from src.monitoring.gate_monitor import gate_monitor

        gate_monitor.record(
            passed=False,
            layer=gate_result.layer,
            latency_ms=getattr(gate_result, "latency_ms", 0),
            statistical_passed=False,
            learned_passed=None,
        )
        detail = {
            "error": "non_fundus_image",
            "message": gate_result.reason,
            "confidence": gate_result.confidence,
            "layer": gate_result.layer,
            "checks": gate_result.checks,
        }
        # V2 fields
        if hasattr(gate_result, "fused_confidence"):
            detail["fundus_confidence"] = gate_result.fused_confidence
        if hasattr(gate_result, "failed_checks") and gate_result.failed_checks:
            detail["failed_checks"] = gate_result.failed_checks
        if hasattr(gate_result, "visual_evidence") and gate_result.visual_evidence:
            detail["visual_evidence"] = gate_result.visual_evidence
        if hasattr(gate_result, "suggested_action") and gate_result.suggested_action:
            detail["suggestion"] = gate_result.suggested_action
        if hasattr(gate_result, "fusion_weights"):
            detail["fusion_weights"] = gate_result.fusion_weights
        raise HTTPException(422, detail=detail)

    # ── Model inference ──
    try:
        result = await asyncio.to_thread(model_service.predict, image, threshold=threshold)
        health_monitor.record(latency_ms=float(result.get("inference_ms", 0.0)), success=True)
    except Exception:
        health_monitor.record(latency_ms=0.0, success=False)
        raise

    # ── Post-inference OOD check ──
    ood_result = gate_predictions(
        result.get("predictions", []),
        result.get("all_probabilities", {}),
    )
    if ood_result is not None:
        result["ood_warning"] = {
            "flagged": True,
            "message": ood_result.reason,
            "checks": ood_result.checks,
        }
        logger.warning("OOD warning for request: %s", ood_result.reason)

    # Add gate metadata to response
    result["fundus_gate"] = {
        "passed": gate_result.passed,
        "confidence": round(gate_result.confidence, 3),
    }
    if hasattr(gate_result, "gate_version"):
        result["fundus_gate"]["version"] = gate_result.gate_version
        result["fundus_gate"]["latency_ms"] = round(gate_result.latency_ms, 2)
        result["fundus_gate"]["statistical_confidence"] = round(
            gate_result.statistical_confidence, 4
        )
        result["fundus_gate"]["learned_confidence"] = (
            round(gate_result.learned_confidence, 4)
            if gate_result.learned_confidence is not None
            else None
        )
        result["fundus_gate"]["fusion_confidence"] = round(gate_result.fused_confidence, 4)

    # Record gate pass in monitor
    from src.monitoring.gate_monitor import gate_monitor

    gate_monitor.record(
        passed=True,
        layer=gate_result.layer,
        latency_ms=getattr(gate_result, "latency_ms", 0),
        statistical_passed=True,
        learned_passed=(
            gate_result.learned_confidence > 0.5
            if hasattr(gate_result, "learned_confidence")
            and gate_result.learned_confidence is not None
            else None
        ),
    )

    request_id = (
        getattr(request.state, "request_id", str(uuid.uuid4())) if request else str(uuid.uuid4())
    )

    prediction_logger.log(
        request_id=request_id,
        user=user.sub if user else "anonymous",
        predictions=result.get("predictions", []),
        threshold=result.get("threshold"),
        threshold_source=result.get("threshold_source", "scalar"),
        inference_ms=result.get("inference_ms", 0),
        model_loaded=result.get("model_loaded", False),
        image_size=(image.width, image.height),
        num_detected=result.get("total_detected", 0),
        referral_priority=result.get("clinical", {}).get("referral_priority", ""),
        fundus_gate_version=getattr(gate_result, "gate_version", "v1"),
        learned_score=getattr(gate_result, "learned_confidence", -1.0) or -1.0,
        statistical_score=getattr(gate_result, "statistical_confidence", -1.0),
        fusion_confidence=getattr(gate_result, "fused_confidence", -1.0),
    )

    # Notify agents of the new scan
    try:
        from src.agents.event_bus import Event, EventType, event_bus

        await event_bus.emit(
            Event(
                type=EventType.SCAN_ANALYZED,
                source="predict_endpoint",
                data={
                    "scan_id": request_id,
                    "diseases_detected": result.get("total_detected", 0),
                    "referral_priority": result.get("clinical", {}).get("referral_priority", ""),
                    "inference_ms": result.get("inference_ms", 0),
                    "needs_review": result.get("total_detected", 0) > 5,
                },
            )
        )
    except Exception:
        pass  # agents are optional

    # Record billable usage event (only when billing is enabled)
    if billing_ctx is not None:
        try:
            await record_scan_usage(billing_ctx, request_id)
        except Exception as exc:
            logger.warning("Failed to record usage event: %s", exc)

    return {"success": True, "request_id": request_id, **result}


@router.get("/diseases")
async def list_diseases():
    """List all detectable diseases."""
    from backend.app.core.model_service import DISEASE_NAMES

    return {
        "total": len(model_service.disease_codes),
        "diseases": [
            {"code": code, "name": DISEASE_NAMES.get(code, code)}
            for code in model_service.disease_codes
        ],
    }
