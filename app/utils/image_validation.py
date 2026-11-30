"""Upload validation helpers (type, size, integrity, pixel limits)."""
from __future__ import annotations

import io
from dataclasses import dataclass

from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
ALLOWED_CONTENT_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/bmp",
    "image/x-ms-bmp",
    "image/webp",
    "image/tiff",
    "image/x-tiff",
    "application/octet-stream",  # browsers sometimes send this for unknown files
}


class ImageValidationError(HTTPException):
    def __init__(self, status_code: int, detail: str):
        super().__init__(status_code=status_code, detail=detail)


@dataclass
class ValidatedImage:
    data: bytes
    filename: str
    content_type: str
    width: int
    height: int
    format: str


def _check_extension(filename: str | None) -> str:
    name = filename or ""
    ext = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            415,
            f"Unsupported file type '{name or 'unknown'}'. "
            f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}.",
        )
    return ext


async def read_upload_bytes(upload: UploadFile, max_bytes: int) -> bytes:
    ext = _check_extension(upload.filename)
    if upload.content_type and upload.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise ImageValidationError(
            415, f"Unsupported content type '{upload.content_type}' for {upload.filename}."
        )

    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ImageValidationError(
                413,
                f"File too large: limit is {max_bytes // (1024 * 1024)} MB.",
            )
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        raise ImageValidationError(400, "Uploaded file is empty.")
    return data


def validate_image_bytes(data: bytes, filename: str, max_pixels: int) -> ValidatedImage:
    """Decode with PIL and enforce pixel limits; returns metadata."""
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
    except UnidentifiedImageError as exc:
        raise ImageValidationError(400, "The file is not a readable image.") from exc
    except Image.DecompressionBombError as exc:
        raise ImageValidationError(413, "Image dimensions are too large.") from exc
    except OSError as exc:
        raise ImageValidationError(400, f"Corrupt or unsupported image: {exc}") from exc

    try:
        img = Image.open(io.BytesIO(data))
        width, height = img.size
        fmt = img.format or "UNKNOWN"
        mode = img.mode
    except UnidentifiedImageError as exc:
        raise ImageValidationError(400, "The file is not a readable image.") from exc
    except OSError as exc:
        raise ImageValidationError(400, f"Corrupt or unsupported image: {exc}") from exc

    if width <= 0 or height <= 0:
        raise ImageValidationError(400, "Image has invalid dimensions.")
    if width * height > max_pixels:
        raise ImageValidationError(
            413,
            f"Image has {width * height:,} pixels; the limit is {max_pixels:,}.",
        )
    if mode not in ("1", "L", "P", "RGB", "RGBA", "LA", "I", "I;16", "F", "CMYK", "YCbCr"):
        raise ImageValidationError(415, f"Unsupported image mode '{mode}'.")

    return ValidatedImage(
        data=data,
        filename=filename or "image",
        content_type="image/" + fmt.lower(),
        width=width,
        height=height,
        format=fmt,
    )
