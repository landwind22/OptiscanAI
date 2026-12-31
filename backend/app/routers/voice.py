"""Voice-first WebSocket endpoint for streaming ASR/TTS.

Implements the protocol defined by the frontend at
frontend/src/hooks/useVoiceWebSocket.ts:

Client sends:
  - binary: audio chunks (16 kHz mono PCM16 or WAV)
  - JSON: {type: "config", language: "..."}
  - JSON: {type: "audio_end"}
  - JSON: {type: "image_with_transcript", image: "data:...", transcript: "..."}

Server sends:
  - JSON VoiceEvent: transcription, partial_transcription,
    response_start, response_chunk, response_end, error,
    vad_speech_start, vad_speech_end
  - binary: TTS audio chunks
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from uuid import uuid4

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.websockets import WebSocketState
from pydantic import BaseModel, Field
from sqlalchemy import select

from backend.app.core.auth import get_current_user
from backend.app.core.config import settings
from backend.app.core.security import decode_access_token
from backend.app.core.uploads import read_upload_bounded, validate_and_open_image
from backend.app.core.voice_screening_session import (
    SessionPhase,
    VoiceScreeningSession,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["voice"])


def _is_enabled() -> bool:
    return bool(settings.voice_first.enabled)


class SynthesizeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1200)
    speech_rate: float = Field(default=1.0, ge=0.5, le=2.0)
    language: str = Field(default="en-ug", max_length=16)


@router.get("/api/v1/voice/status")
async def voice_status():
    from backend.app.core.voice_pipeline import get_voice_status

    return get_voice_status()


@router.post("/api/v1/voice/transcribe", dependencies=[Depends(get_current_user)])
async def voice_transcribe(
    file: UploadFile = File(...),
    language: str = Form("en"),
):
    if not _is_enabled():
        raise HTTPException(503, "Voice-first is disabled. Set VOICE_FIRST__ENABLED=true.")

    raw = await read_upload_bounded(
        file,
        settings.max_upload_size,
        allowed_prefixes=("audio/", "application/octet-stream"),
        error_message="File must be audio (WAV or PCM16).",
    )
    from backend.app.core.voice_pipeline import (
        decode_audio_bytes,
        get_voice_engines,
        normalize_locale,
    )

    try:
        audio_f32, _ = decode_audio_bytes(raw)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    if audio_f32.size == 0:
        raise HTTPException(400, "Empty or unreadable audio payload.")

    asr, _ = await asyncio.to_thread(get_voice_engines)
    result = await asyncio.to_thread(asr.transcribe_array, audio_f32, normalize_locale(language))
    if not result.available:
        raise HTTPException(503, "Local ASR model is not loaded.")
    if result.error:
        raise HTTPException(500, f"Local ASR failed: {result.error}")

    return {
        "text": result.text,
        "language": result.language,
        "confidence": round(float(result.confidence), 4),
        "duration_ms": round(float(result.duration_ms), 2),
        "backend": result.backend,
        "available": result.available,
    }


@router.post("/api/v1/voice/synthesize", dependencies=[Depends(get_current_user)])
async def voice_synthesize(payload: SynthesizeRequest):
    if not _is_enabled():
        raise HTTPException(503, "Voice-first is disabled. Set VOICE_FIRST__ENABLED=true.")

    from backend.app.core.tts_engine import TTSConfig
    from backend.app.core.voice_pipeline import get_voice_engines, normalize_locale

    _, tts = await asyncio.to_thread(get_voice_engines)
    if not tts.is_available:
        raise HTTPException(503, "Local TTS model is not loaded.")
    cfg = TTSConfig(
        language=payload.language,
        speech_rate=payload.speech_rate,
        sample_rate=tts.sample_rate,
        locale=normalize_locale(payload.language),
    )
    try:
        wav_bytes, out_rate = await asyncio.to_thread(tts.synthesize_wav_strict, payload.text, cfg)
    except RuntimeError as exc:
        logger.error("Local TTS synthesis failed: %s", exc)
        raise HTTPException(502, "Local TTS synthesis failed.") from exc
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "X-TTS-Backend": tts.backend_name,
            "X-Sample-Rate": str(out_rate),
            "Cache-Control": "no-store",
        },
    )


def _ws_token(websocket: WebSocket) -> str | None:
    cookie_token = websocket.cookies.get("os_access")
    if cookie_token:
        return cookie_token
    auth = websocket.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth.split(" ", 1)[1].strip()
    if settings.environment not in {"production", "staging"}:
        return websocket.query_params.get("token")
    return None


async def _authorize_voice_ws(payload: dict) -> tuple[bool, str, dict | None]:
    """Verify active user, clinician tier, and scan quota context when DB/billing are enabled."""
    if not settings.database.enabled:
        return True, "", None

    from backend.app.core.db import session_factory
    from backend.app.models.membership import Membership, MembershipStatus
    from backend.app.models.organization import Organization
    from backend.app.models.plan import TIER_RANK, Plan, PlanCode
    from backend.app.models.subscription import Subscription
    from backend.app.models.usage_event import UsageEventType
    from backend.app.models.user import User
    from backend.app.services.billing_service import roll_period_forward_if_needed
    from backend.app.services.usage_service import count_events_in_period

    factory = session_factory()
    if factory is None:
        return False, "Service unavailable", None

    user_id = payload.get("sub")
    org_id = payload.get("org")
    if not user_id:
        return False, "Unauthorized", None

    async with factory() as db:
        user = await db.get(User, user_id)
        if user is None or not user.is_active:
            return False, "Unauthorized", None

        if not settings.billing.enabled:
            return True, "", None

        stmt = select(Membership).where(
            Membership.user_id == user.id,
            Membership.status == MembershipStatus.ACTIVE,
        )
        if org_id:
            stmt = stmt.where(Membership.organization_id == org_id)
        membership = (await db.execute(stmt.limit(1))).scalar_one_or_none()
        if membership is None:
            return False, "No active organization", None

        organization = await db.get(Organization, membership.organization_id)
        if organization is None:
            return False, "No active organization", None

        sub = (
            await db.execute(
                select(Subscription).where(Subscription.organization_id == organization.id)
            )
        ).scalar_one_or_none()
        if sub is None:
            return False, "No active subscription", None

        await roll_period_forward_if_needed(db, sub)
        await db.commit()
        plan = await db.get(Plan, sub.plan_id)
        plan_code = plan.code if plan else PlanCode.FREE.value
        if not user.is_superuser and TIER_RANK.get(plan_code, 0) < TIER_RANK["clinician"]:
            return False, "Voice screening requires the Clinician plan or higher", None

        limit = plan.scan_limit_monthly if plan else 0
        used = await count_events_in_period(
            db,
            organization_id=str(organization.id),
            event_type=UsageEventType.SCAN,
            period_start=sub.current_period_start,
            period_end=sub.current_period_end,
        )
        if limit is not None and used >= limit:
            return False, "Monthly scan quota exceeded", None

        return (
            True,
            "",
            {
                "org_id": str(organization.id),
                "user_id": str(user.id),
                "period_end_iso": sub.current_period_end.isoformat(),
            },
        )


@router.websocket("/v1/voice/stream")
async def voice_stream(websocket: WebSocket) -> None:
    """Bidirectional voice streaming WebSocket endpoint."""
    await websocket.accept()

    if not _is_enabled():
        await websocket.send_json(
            {
                "type": "error",
                "error": "Voice-first is not enabled. Set VOICE_FIRST__ENABLED=true.",
            }
        )
        await websocket.close(1008)
        return

    ws_billing_meta: dict | None = None
    ws_payload: dict | None = None
    if settings.auth_enabled:
        token = _ws_token(websocket)
        ws_payload = decode_access_token(token) if token else None
        if ws_payload is None:
            await websocket.send_json({"type": "error", "error": "Unauthorized"})
            await websocket.close(1008)
            return
        ok, err_msg, ws_billing_meta = await _authorize_voice_ws(ws_payload)
        if not ok:
            await websocket.send_json({"type": "error", "error": err_msg})
            await websocket.close(1008)
            return

    session_id = str(uuid4())
    logger.info("Voice session started: %s", session_id)

    # Lazy import of the heavy ASR/TTS pipeline when enabled
    from backend.app.core.voice_pipeline import create_pipeline

    session = VoiceScreeningSession(
        session_id=session_id,
        language=settings.voice_first.default_language,
        speech_rate=settings.voice_first.speech_rate,
        barge_in_enabled=settings.voice_first.barge_in_enabled,
    )
    pipeline = await asyncio.to_thread(create_pipeline, session)
    tts_task: asyncio.Task[None] | None = None
    max_ws_audio_chunk_bytes = 262144

    async def _cancel_tts_task() -> None:
        nonlocal tts_task
        if tts_task is not None and not tts_task.done():
            pipeline.tts.cancel()
            tts_task.cancel()
            try:
                await tts_task
            except asyncio.CancelledError:
                pass
        tts_task = None

    async def _stream_tts_response(text: str) -> None:
        async for item in pipeline.generate_response(text):
            if websocket.client_state != WebSocketState.CONNECTED:
                break
            if isinstance(item, bytes):
                await websocket.send_bytes(item)
            else:
                await websocket.send_json(item.to_dict())

    try:
        # Send greeting
        await websocket.send_json(
            {
                "type": "response_start",
                "timestamp": session.started_at,
            }
        )
        greeting = _get_greeting(session.language)
        await websocket.send_json(
            {
                "type": "response_chunk",
                "data": greeting,
            }
        )
        await websocket.send_json({"type": "response_end"})

        session.phase = SessionPhase.COLLECTING_HISTORY

        while True:
            message = await websocket.receive()

            if message.get("type") == "websocket.disconnect":
                break

            # Binary audio data
            if "bytes" in message and message["bytes"]:
                raw_chunk = message["bytes"]
                if len(raw_chunk) > max_ws_audio_chunk_bytes:
                    if websocket.client_state == WebSocketState.CONNECTED:
                        await websocket.send_json(
                            {"type": "error", "error": "Audio chunk exceeds 256 KB limit."}
                        )
                    continue
                events = await pipeline.process_audio_chunk(raw_chunk)
                for event in events:
                    if event.type == "response_end" and event.data == "barge_in":
                        await _cancel_tts_task()
                    if websocket.client_state == WebSocketState.CONNECTED:
                        await websocket.send_json(event.to_dict())

            # JSON control messages
            elif "text" in message and message["text"]:
                try:
                    data = json.loads(message["text"])
                except json.JSONDecodeError:
                    continue

                msg_type = data.get("type", "")

                if msg_type == "config":
                    session.language = data.get("language", session.language)
                    session.speech_rate = data.get("speech_rate", session.speech_rate)
                    session.barge_in_enabled = data.get("barge_in", session.barge_in_enabled)
                    logger.info(
                        "Session %s config: lang=%s rate=%.1f",
                        session_id,
                        session.language,
                        session.speech_rate,
                    )

                elif msg_type == "audio_end":
                    prev_count = len(session.transcripts)
                    events = await pipeline.handle_audio_end()
                    saw_error = False
                    for event in events:
                        if event.type == "error":
                            saw_error = True
                        if websocket.client_state == WebSocketState.CONNECTED:
                            await websocket.send_json(event.to_dict())

                    if len(session.transcripts) > prev_count:
                        await _cancel_tts_task()
                        last_text = session.transcripts[-1]
                        response = _generate_clinical_response(last_text, session)
                        tts_task = asyncio.create_task(_stream_tts_response(response))
                    elif not saw_error and websocket.client_state == WebSocketState.CONNECTED:
                        await websocket.send_json({"type": "response_end"})

                elif msg_type == "image_with_transcript":
                    session.image_captured = True
                    session.phase = SessionPhase.PROCESSING
                    transcript = data.get("transcript", "")
                    if transcript:
                        session.add_transcript(transcript)

                    await websocket.send_json({"type": "response_start"})
                    await websocket.send_json(
                        {
                            "type": "response_chunk",
                            "data": _get_processing_message(session.language),
                        }
                    )

                    image_b64 = data.get("image", "")
                    result_message = _get_result_message(session.language)
                    if isinstance(image_b64, str) and image_b64:
                        try:
                            raw_b64 = image_b64.split(",", 1)[1] if "," in image_b64 else image_b64
                            max_b64_len = (settings.max_upload_size * 4 // 3) + 16
                            if len(raw_b64) > max_b64_len:
                                raise ValueError("Image exceeds max upload size")
                            if ws_payload is not None and settings.billing.enabled:
                                ok, err_msg, ws_billing_meta = await _authorize_voice_ws(ws_payload)
                                if not ok:
                                    result_message = err_msg
                                    raise PermissionError(err_msg)
                            img_bytes = base64.b64decode(raw_b64, validate=True)
                            if len(img_bytes) > settings.max_upload_size:
                                raise ValueError("Image exceeds max upload size")
                            image = validate_and_open_image(img_bytes)
                            from src.data.fundus_gate_v2 import gate_image

                            gate_res = await asyncio.to_thread(gate_image, image)
                            if not gate_res.passed:
                                result_message = gate_res.reason
                            else:
                                from src.agents.graph import run_screening

                                scan_id = str(uuid4())[:8]
                                report = await run_screening(
                                    image,
                                    scan_id=scan_id,
                                    voice_transcript=" ".join(session.transcripts),
                                )
                                result_message = report.get("clinical_narrative") or result_message
                                if ws_billing_meta is not None:
                                    from backend.app.core.db import session_factory
                                    from backend.app.core.quota import _cache_bust
                                    from backend.app.models.usage_event import UsageEventType
                                    from backend.app.services.usage_service import record_event

                                    factory = session_factory()
                                    if factory is not None:
                                        async with factory() as db:
                                            await record_event(
                                                db,
                                                organization_id=ws_billing_meta["org_id"],
                                                user_id=ws_billing_meta["user_id"],
                                                event_type=UsageEventType.SCAN,
                                                request_id=scan_id,
                                            )
                                            await db.commit()
                                        _cache_bust(ws_billing_meta["org_id"])
                        except PermissionError as exc:
                            result_message = str(exc)
                        except Exception as exc:
                            logger.warning("Voice screening failed: %s", exc)
                            result_message = (
                                "Unable to analyze the image. Please recapture and try again."
                            )

                    session.phase = SessionPhase.REPORTING
                    await websocket.send_json({"type": "response_chunk", "data": result_message})
                    await websocket.send_json({"type": "response_end"})

    except WebSocketDisconnect:
        logger.info("Voice session disconnected: %s", session_id)
    except Exception as e:
        logger.error("Voice session error %s: %s", session_id, e, exc_info=True)
        if websocket.client_state == WebSocketState.CONNECTED:
            await websocket.send_json(
                {
                    "type": "error",
                    "error": "Voice processing error. Please retry.",
                }
            )
    finally:
        await _cancel_tts_task()
        session.complete()
        pipeline.reset()
        logger.info(
            "Voice session ended: %s (%.1fs, %d utterances)",
            session_id,
            session.elapsed_seconds,
            session.total_utterances,
        )


def _get_greeting(language: str) -> str:
    """Get greeting message in the appropriate language."""
    if language == "lg":
        return (
            "Nkulamusizza mu RetinalAI. Njagala okuyamba okukebera amaaso. "
            "Yogera ebikwata ku mulwadde."
        )
    return (
        "Welcome to RetinalAI Clinical Screening. "
        "Please describe any symptoms or patient history."
    )


def _get_processing_message(language: str) -> str:
    if language == "lg":
        return "Nkola ku kifaananyi... Lindako."
    return "Processing the fundus image... Please wait."


def _get_result_message(language: str) -> str:
    if language == "lg":
        return "Ekikebera kikomye. Nsaba otegeere ebivaamu."
    return "Screening complete. Please review the results on screen."


def _generate_clinical_response(transcript: str, session: VoiceScreeningSession) -> str:
    """Generate a clinical response based on the transcript and session state."""
    phase = session.phase

    if phase == SessionPhase.COLLECTING_HISTORY:
        if session.language == "lg":
            return (
                "Weebale. Kati nsaba okwasa ekifaananyi ky'amaaso g'omulwadde. "
                "Kozesa kameera okukwata."
            )
        return (
            "Thank you. Now please capture the patient's fundus image. "
            "Use the camera button to take a photo."
        )

    if phase == SessionPhase.REPORTING:
        if session.language == "lg":
            return "Ebivaamu biri ku sikulini. Nsaba otegeere."
        return "The results are displayed on screen. Please review them."

    # Default
    if session.language == "lg":
        return "Nsaba oyogere ebisingawo oba okwasa ekifaananyi."
    return "Please continue speaking or capture a fundus image."
