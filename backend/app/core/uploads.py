"""Bounded image upload reading and validation helpers."""

from __future__ import annotations

import io
import logging

from fastapi import HTTPException, UploadFile
from PIL import Image

logger = logging.getLogger(__name__)

_CHUNK_SIZE = 65536


async def read_upload_bounded(
    file: UploadFile,
    max_bytes: int,
    allowed_prefixes: tuple[str, ...] = ("image/",),
    error_message: str = "File must be an image (JPEG/PNG)",
) -> bytes:
    """Read an uploaded file in chunks, aborting with 413 once max_bytes is exceeded."""
    content_type = (file.content_type or "").lower()
    if not any(content_type.startswith(prefix) for prefix in allowed_prefixes):
        raise HTTPException(400, error_message)

    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(_CHUNK_SIZE)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(413, f"File too large (max {max_bytes // 1024 // 1024}MB)")
        chunks.append(chunk)
    return b"".join(chunks)


def validate_and_open_image(contents: bytes, min_dim: int = 32) -> Image.Image:
    """Verify JPEG/PNG magic bytes, structural integrity, and minimum dimensions."""
    if len(contents) < 4:
        raise HTTPException(400, "File too small to be a valid image")
    header = contents[:4]
    if not (header[:2] == b"\xff\xd8" or header[:4] == b"\x89PNG"):
        raise HTTPException(400, "Unsupported image format. Only JPEG and PNG are accepted.")

    try:
        image = Image.open(io.BytesIO(contents))
        image.verify()
        image = Image.open(io.BytesIO(contents))
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        logger.warning("Invalid image upload: %s", exc)
        raise HTTPException(400, "Invalid or corrupted image file.")

    if image.width < min_dim or image.height < min_dim:
        raise HTTPException(400, f"Image too small (min {min_dim}x{min_dim})")
    return image
