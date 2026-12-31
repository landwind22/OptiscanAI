"""Edge prediction API endpoints for ONNX, CoreML, and quantized inference.

Provides the same prediction interface as the main ``/api/v1/predict``
endpoint but routes inference through the ``EdgeRuntime`` instead of
the standard ``ModelService``.  Each format returns 501 if the
corresponding model has not been loaded.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, Response, UploadFile
from PIL import Image

from backend.app.core.auth import TokenPayload, get_current_user
from backend.app.core.config import settings
from backend.app.core.quota import check_scan_quota_inline, record_scan_usage
from backend.app.core.uploads import read_upload_bounded, validate_and_open_image

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/predict", tags=["edge-inference"])

# ---------------------------------------------------------------------------
# Lazy singleton -- initialised once on first request
# ---------------------------------------------------------------------------

_edge_runtime = None


def _get_runtime():
    """Lazy-initialise the EdgeRuntime singleton.

    Models are loaded based on ``settings.edge.*_enabled`` flags.  If no
    edge format is enabled the runtime is still created (but all predict
    calls will return 501).
    """
    global _edge_runtime
    if _edge_runtime is not None:
        return _edge_runtime

    from src.serving.edge_runtime import EdgeRuntime

    _edge_runtime = EdgeRuntime()

    cfg = settings.edge

    if cfg.onnx_enabled:
        try:
            _edge_runtime.load_onnx(cfg.onnx_model_path)
        except Exception:
            logger.warning(
                "ONNX model failed to load from %s",
                cfg.onnx_model_path,
                exc_info=True,
            )

    if cfg.coreml_enabled:
        try:
            _edge_runtime.load_coreml(cfg.coreml_model_path)
        except Exception:
            logger.warning(
                "CoreML model failed to load from %s",
                cfg.coreml_model_path,
                exc_info=True,
            )

    if cfg.quantized_enabled:
        try:
            _edge_runtime.load_quantized(cfg.quantized_model_path)
        except Exception:
            logger.warning(
                "Quantized model failed to load from %s",
                cfg.quantized_model_path,
                exc_info=True,
            )

    logger.info(
        "EdgeRuntime initialised -- loaded formats: %s",
        _edge_runtime.get_loaded_formats(),
    )
    return _edge_runtime


# ---------------------------------------------------------------------------
# Shared image validation
# ---------------------------------------------------------------------------


async def _validate_and_open(file: UploadFile) -> Image.Image:
    contents = await read_upload_bounded(file, settings.max_upload_size)
    return validate_and_open_image(contents)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


def _check_fundus_gate(image: Image.Image) -> None:
    from src.data.fundus_gate_v2 import gate_image

    gate_result = gate_image(image)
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
        raise HTTPException(status_code=422, detail=detail)


@router.post("/onnx")
async def predict_onnx(
    file: UploadFile = File(...),
    threshold: Optional[float] = Query(None, ge=0.0, le=1.0),
    request: Request = None,
    response: Response = None,
    _user: TokenPayload = Depends(get_current_user),
):
    """Run inference using the ONNX Runtime backend."""
    runtime = _get_runtime()

    if "onnx" not in runtime.get_loaded_formats():
        raise HTTPException(
            status_code=501,
            detail="ONNX model is not loaded. Enable via EDGE__ONNX_ENABLED=true.",
        )

    image = await _validate_and_open(file)
    billing_ctx = await check_scan_quota_inline(request, response) if request is not None else None
    await asyncio.to_thread(_check_fundus_gate, image)

    try:
        result = await asyncio.to_thread(runtime.predict_onnx, image, threshold=threshold)
    except Exception:
        logger.exception("ONNX prediction failed")
        raise HTTPException(
            status_code=500,
            detail="ONNX inference failed.",
        )

    if billing_ctx is not None:
        try:
            await record_scan_usage(billing_ctx, str(uuid.uuid4()))
        except Exception as exc:
            logger.warning("Failed to record ONNX usage event: %s", exc)

    return {"success": True, **result}


@router.post("/coreml")
async def predict_coreml(
    file: UploadFile = File(...),
    threshold: Optional[float] = Query(None, ge=0.0, le=1.0),
    request: Request = None,
    response: Response = None,
    _user: TokenPayload = Depends(get_current_user),
):
    """Run inference using the CoreML backend (Apple Silicon)."""
    runtime = _get_runtime()

    loaded = runtime.get_loaded_formats()
    if not any(f.startswith("coreml") for f in loaded):
        raise HTTPException(
            status_code=501,
            detail="CoreML model is not loaded. Enable via EDGE__COREML_ENABLED=true.",
        )

    image = await _validate_and_open(file)
    billing_ctx = await check_scan_quota_inline(request, response) if request is not None else None
    await asyncio.to_thread(_check_fundus_gate, image)

    try:
        result = await asyncio.to_thread(runtime.predict_coreml, image, threshold=threshold)
    except Exception:
        logger.exception("CoreML prediction failed")
        raise HTTPException(
            status_code=500,
            detail="CoreML inference failed.",
        )

    if billing_ctx is not None:
        try:
            await record_scan_usage(billing_ctx, str(uuid.uuid4()))
        except Exception as exc:
            logger.warning("Failed to record CoreML usage event: %s", exc)

    return {"success": True, **result}


@router.post("/quantized")
async def predict_quantized(
    file: UploadFile = File(...),
    threshold: Optional[float] = Query(None, ge=0.0, le=1.0),
    precision: str = Query("int8", description="Quantization precision (int8, fp16)"),
    request: Request = None,
    response: Response = None,
    _user: TokenPayload = Depends(get_current_user),
):
    """Run inference using a quantized PyTorch model."""
    runtime = _get_runtime()

    loaded = runtime.get_loaded_formats()
    if not any(f.startswith("quantized") for f in loaded):
        raise HTTPException(
            status_code=501,
            detail=("Quantized model is not loaded. " "Enable via EDGE__QUANTIZED_ENABLED=true."),
        )

    image = await _validate_and_open(file)
    billing_ctx = await check_scan_quota_inline(request, response) if request is not None else None
    await asyncio.to_thread(_check_fundus_gate, image)

    try:
        result = await asyncio.to_thread(runtime.predict_quantized, image, threshold=threshold)
    except Exception:
        logger.exception("Quantized prediction failed")
        raise HTTPException(
            status_code=500,
            detail="Quantized inference failed.",
        )

    if billing_ctx is not None:
        try:
            await record_scan_usage(billing_ctx, str(uuid.uuid4()))
        except Exception as exc:
            logger.warning("Failed to record quantized usage event: %s", exc)

    result["precision"] = precision
    return {"success": True, **result}


@router.get("/edge/status")
async def edge_status():
    """Return which edge inference formats are currently loaded."""
    runtime = _get_runtime()
    loaded = runtime.get_loaded_formats()

    return {
        "loaded_formats": loaded,
        "onnx_enabled": settings.edge.onnx_enabled,
        "coreml_enabled": settings.edge.coreml_enabled,
        "quantized_enabled": settings.edge.quantized_enabled,
        "parity_tolerance": settings.edge.parity_tolerance,
    }
