"""Health / readiness endpoint."""
from __future__ import annotations

from fastapi import APIRouter, Request

from ..schemas import HealthResponse

router = APIRouter(tags=["system"])


@router.get("/api/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    registry = request.app.state.registry
    settings = request.app.state.settings
    chat_service = getattr(request.app.state, "chat_service", None)
    status = registry.status_dict()
    return HealthResponse(
        status="ok" if status["ready"] else "degraded",
        device=status["device"],
        cuda_available=status["cuda_available"],
        ready=status["ready"],
        modalities=status["modalities"],
        gradcam_enabled=settings.gradcam_enabled,
        weights=status["weights"],
        errors=status["errors"],
        chat_enabled=bool(chat_service is not None and chat_service.enabled),
    )
