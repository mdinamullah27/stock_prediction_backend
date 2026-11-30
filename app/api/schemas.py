"""Pydantic response schemas for the prediction API."""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(description="'ok' when at least one model is loaded")
    app: str = "stroke-prediction"
    device: str
    cuda_available: bool
    ready: bool
    modalities: list[str]
    gradcam_enabled: bool
    weights: dict[str, Any]
    errors: dict[str, str] = Field(default_factory=dict)
    chat_enabled: bool = Field(
        default=False, description="True when GROQ_API_KEY is configured"
    )


class ModelInfo(BaseModel):
    modality: str
    file: str
    loaded: bool
    error: Optional[str] = None
    arch: Optional[str] = None
    input_size: Optional[int] = None
    threshold: Optional[float] = None
    seeds: Optional[list[int]] = None
    metrics: Optional[dict[str, Any]] = None


class ModelsResponse(BaseModel):
    device: str
    models: list[ModelInfo]


class PredictImages(BaseModel):
    preprocessed: Optional[str] = Field(
        default=None, description="Base64 PNG of the cropped/preprocessed grey image"
    )
    gradcam: Optional[str] = Field(
        default=None, description="Base64 PNG of the Grad-CAM overlay"
    )
    cam_class: Optional[str] = Field(default=None, description="Class the heat map explains")


class PredictResponse(BaseModel):
    modality: str
    label: str = Field(description="Predicted class: 'Normal' or 'Stroke'")
    label_id: int = Field(description="0 = Normal, 1 = Stroke")
    p_stroke: float = Field(description="Ensemble mean probability of Stroke")
    threshold: float = Field(description="Decision threshold stored in the weight file")
    confidence: float = Field(description="Confidence of the predicted class")
    per_seed_p_stroke: list[float] = Field(description="P(stroke) of each seed ensemble")
    metrics: dict[str, Any] = Field(
        default_factory=dict, description="Test metrics recorded during training"
    )
    device: str
    inference_ms: float
    images: PredictImages = Field(default_factory=PredictImages)
    source: Optional[dict[str, Any]] = Field(
        default=None, description="Filename and dimensions of the uploaded image"
    )


class ErrorResponse(BaseModel):
    detail: str


# ---------------------------------------------------------------- chatbot
class ChatMessage(BaseModel):
    role: str = Field(description="'user' or 'assistant'")
    content: str = Field(min_length=1, max_length=4000)


class AnalysisContext(BaseModel):
    """Plain-language summary of the last image analysis, sent with the chat."""

    modality: str = Field(default="", max_length=10)
    headline: str = Field(default="", max_length=200)
    confidence: Optional[float] = Field(default=None, ge=0, le=100)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(
        min_length=1, max_length=30, description="Conversation so far (oldest first)"
    )
    context: Optional[AnalysisContext] = Field(
        default=None,
        description="Optional summary of the user's latest image analysis result",
    )


class ChatResponse(BaseModel):
    reply: str
    model: str = Field(description="Model identifier used for this reply")
