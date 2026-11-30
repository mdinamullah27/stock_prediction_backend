"""Model metadata endpoint."""
from __future__ import annotations

from fastapi import APIRouter, Request

from ..schemas import ModelInfo, ModelsResponse

router = APIRouter(tags=["models"])


@router.get("/api/models", response_model=ModelsResponse)
async def list_models(request: Request) -> ModelsResponse:
    registry = request.app.state.registry
    return ModelsResponse(
        device=registry.device,
        models=[ModelInfo(**entry) for entry in registry.metadata()],
    )
