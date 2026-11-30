"""Image upload + inference endpoint."""
from __future__ import annotations

import io
import logging

from fastapi import APIRouter, File, Form, Request, UploadFile
from PIL import Image

from ...models.registry import ModelUnavailableError
from ...utils.image_validation import ImageValidationError, read_upload_bytes, validate_image_bytes
from ..schemas import ErrorResponse, PredictResponse

logger = logging.getLogger("stroke.api.predict")

router = APIRouter(tags=["prediction"])


@router.post(
    "/api/predict",
    response_model=PredictResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid input"},
        413: {"model": ErrorResponse, "description": "File too large"},
        415: {"model": ErrorResponse, "description": "Unsupported media type"},
        503: {"model": ErrorResponse, "description": "Model unavailable"},
    },
)
async def predict(
    request: Request,
    file: UploadFile = File(..., description="CT or MRI brain image"),
    modality: str = Form(..., description="'CT' or 'MRI'"),
    include_gradcam: bool = Form(True, description="Return the Grad-CAM heat map"),
) -> PredictResponse:
    settings = request.app.state.settings
    registry = request.app.state.registry
    service = request.app.state.prediction_service

    modality_key = (modality or "").strip().upper()
    if modality_key not in ("CT", "MRI"):
        raise ImageValidationError(422, f"Invalid modality '{modality}'. Use 'CT' or 'MRI'.")

    data = await read_upload_bytes(file, settings.max_upload_bytes)
    validated = validate_image_bytes(data, file.filename or "image", settings.max_pixels)

    try:
        # Same loading path as the notebook: PIL opens the file, pipeline uses convert('L').
        with Image.open(io.BytesIO(validated.data)) as img:
            img.load()
            result = service.predict(
                img,
                modality=modality_key,
                include_gradcam=bool(include_gradcam) and settings.gradcam_enabled,
            )
    except ModelUnavailableError as exc:
        logger.warning("Model unavailable: %s", exc)
        raise ImageValidationError(503, str(exc)) from exc
    except ImageValidationError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("Prediction failed")
        raise ImageValidationError(500, f"Prediction failed: {exc}") from exc

    result["source"] = {
        "filename": validated.filename,
        "width": validated.width,
        "height": validated.height,
        "format": validated.format,
    }
    return PredictResponse(**result)
