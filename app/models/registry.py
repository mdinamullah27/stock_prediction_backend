"""Load the notebook's StrokeEnsemble models once at application startup."""
from __future__ import annotations

import logging
import threading
from typing import Optional

from ..core.config import Settings
from ..utils.weights import WeightStatus, resolve_weights
from .stroke_inference import StrokeEnsemble
from .stroke_inference import StrokeEnsemble, configure_cpu_threads
logger = logging.getLogger("stroke.registry")

MODALITIES = ("CT", "MRI")


class ModelUnavailableError(RuntimeError):
    """Raised when the requested modality's model is not loaded."""


class ModelRegistry:
    """Holds one :class:`StrokeEnsemble` per modality, loaded at startup.

    The notebook loads the two ensembles once in a cell and reuses them for
    every image; this does the same for the web server so that weights are read
    from disk a single time.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self._models: dict[str, StrokeEnsemble] = {}
        self._errors: dict[str, str] = {}
        self._models_lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self.weight_status: Optional[WeightStatus] = None
        self.device: str = "cpu"

    # ------------------------------------------------------------------ setup
    def load(self) -> None:
        configure_cpu_threads(1)

        self.weight_status = resolve_weights(self.settings)

        requested = self.settings.device
        device: Optional[str]
        if requested in ("", "auto", "none", "default"):
            device = None  # StrokeEnsemble picks cuda when available, else cpu
        else:
            device = requested

        import torch

        if device == "cuda" and not torch.cuda.is_available():
            msg = "DEVICE=cuda requested but CUDA is not available"
            logger.error(msg)
            self._errors["__device__"] = msg
            device = None

        for modality in MODALITIES:
            filename = self.settings.weight_files()[modality]
            path = self.settings.weights_dir / filename
            if not path.is_file():
                self._errors[modality] = (
                    f"weight file not found: {path}. Place {filename} in the weights "
                    f"directory or set WEIGHTS_SOURCE_DIR / WEIGHTS_BASE_URL."
                )
                logger.error(self._errors[modality])
                continue
            try:
                ensemble = StrokeEnsemble(str(path), device=device)
                self._models[modality] = ensemble
                self._errors.pop(modality, None)
                logger.info(
                    "%s model loaded: %s, %d seeds, input %dpx, threshold %.2f, device %s",
                    modality,
                    ensemble.arch,
                    len(ensemble.seeds),
                    ensemble.size,
                    ensemble.threshold,
                    ensemble.device,
                )
            except Exception as exc:  # noqa: BLE001 - surface any load failure per model
                self._errors[modality] = f"failed to load {filename}: {exc}"
                logger.exception("Failed loading %s weights", modality)

        if self._models:
            any_model = next(iter(self._models.values()))
            self.device = str(any_model.device)
        else:
            self.device = requested if requested not in ("", "auto", "none") else "cpu"

        if self.settings.fail_on_missing_weights and self._errors:
            raise RuntimeError(
                "Model weights unavailable: " + "; ".join(self._errors.values())
            )

    # ---------------------------------------------------------------- queries
    @property
    def loaded_modalities(self) -> list[str]:
        return [m for m in MODALITIES if m in self._models]

    @property
    def is_ready(self) -> bool:
        return bool(self._models)

    def get(self, modality: str) -> StrokeEnsemble:
        key = (modality or "").strip().upper()
        if key not in MODALITIES:
            raise ModelUnavailableError(
                f"unknown modality '{modality}'; expected one of {list(MODALITIES)}"
            )
        with self._models_lock:
            model = self._models.get(key)
            if model is None:
                detail = self._errors.get(key, "model was not loaded")
                raise ModelUnavailableError(f"{key} model unavailable: {detail}")
            return model

    @property
    def inference_lock(self) -> threading.Lock:
        """Serialise inference: the ensembles are shared, Grad-CAM mutates hooks."""
        return self._inference_lock

    def metadata(self) -> list[dict]:
        out: list[dict] = []
        for modality in MODALITIES:
            filename = self.settings.weight_files()[modality]
            entry: dict = {
                "modality": modality,
                "file": filename,
                "loaded": modality in self._models,
                "error": self._errors.get(modality),
            }
            model = self._models.get(modality)
            if model is not None:
                entry.update(
                    arch=model.arch,
                    input_size=model.size,
                    threshold=model.threshold,
                    seeds=model.seeds,
                    metrics=model.metrics,
                )
            out.append(entry)
        return out

    def status_dict(self) -> dict:
        weights = (
            self.weight_status.as_dict()
            if self.weight_status is not None
            else {"weights_dir": str(self.settings.weights_dir), "complete": False}
        )
        return {
            "ready": self.is_ready,
            "device": self.device,
            "cuda_available": _cuda_available(),
            "modalities": self.loaded_modalities,
            "errors": dict(self._errors),
            "weights": weights,
        }


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False
