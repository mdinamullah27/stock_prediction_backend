"""Runs the notebook's prediction + Grad-CAM pipeline and encodes the results."""
from __future__ import annotations

import io
import logging
import time
from typing import Any

import numpy as np
from PIL import Image

from ..models.registry import ModelRegistry
from ..models.stroke_inference import overlay

logger = logging.getLogger("stroke.service")


def _encode_png(arr: np.ndarray) -> str:
    """Float array in [0,1] (H,W) or (H,W,3) -> base64 PNG string."""
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    import base64

    return base64.b64encode(buf.getvalue()).decode("ascii")


class PredictionService:
    def __init__(self, registry: ModelRegistry):
        self.registry = registry

    def predict(
        self,
        image: Image.Image,
        modality: str,
        include_gradcam: bool = True,
    ) -> dict[str, Any]:
        model = self.registry.get(modality)
        started = time.perf_counter()

        with self.registry.inference_lock:
            if include_gradcam:
                # Same call the notebook's show() uses: prediction + Grad-CAM in one pass.
                result = model.gradcam(image)
            else:
                result = model.predict(image)

        elapsed_ms = (time.perf_counter() - started) * 1000.0

        response: dict[str, Any] = {
            "modality": result["modality"],
            "label": result["label"],
            "label_id": result["label_id"],
            "p_stroke": result["p_stroke"],
            "threshold": result["threshold"],
            "confidence": result["confidence"],
            "per_seed_p_stroke": result["per_seed_p_stroke"],
            "metrics": model.metrics,
            "device": str(model.device),
            "inference_ms": round(elapsed_ms, 1),
            "images": {},
        }

        if include_gradcam and "cam" in result:
            gray = result["gray"]
            cam = result["cam"]
            response["images"] = {
                "preprocessed": _encode_png(gray),
                "gradcam": _encode_png(overlay(gray, cam)),
                "cam_class": result.get("cam_class"),
            }
        return response
