"""Conversational AI assistant endpoint (Groq-backed)."""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request

from ...services.chat_service import ChatError
from ..schemas import ChatRequest, ChatResponse, ErrorResponse

logger = logging.getLogger("stroke.api.chat")

router = APIRouter(tags=["assistant"])


@router.post(
    "/api/chat",
    response_model=ChatResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid conversation"},
        429: {"model": ErrorResponse, "description": "Rate limited"},
        502: {"model": ErrorResponse, "description": "Upstream AI error"},
        503: {"model": ErrorResponse, "description": "Assistant not configured"},
        504: {"model": ErrorResponse, "description": "Upstream timeout"},
    },
)
async def chat(request: Request, body: ChatRequest) -> ChatResponse:
    service = request.app.state.chat_service
    settings = request.app.state.settings

    messages = [m.model_dump() for m in body.messages]
    context = body.context.model_dump() if body.context else None

    try:
        reply = service.answer(messages, context=context)
    except ChatError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    return ChatResponse(reply=reply, model=settings.groq_model)
