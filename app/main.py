
"""FastAPI application entry point.

Loads the notebook's trained CT/MRI ensembles once at startup, then serves
health, model metadata and prediction endpoints.
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .api.routes import chat, health, models, predict
from .core.config import Settings, load_settings
from .models.registry import ModelRegistry
from .services.chat_service import ChatService
from .services.prediction_service import PredictionService
from .utils.image_validation import ImageValidationError


# --------------------------------------------------
# Logging
# --------------------------------------------------

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)

logger = logging.getLogger("stroke.app")


# --------------------------------------------------
# Application Description
# --------------------------------------------------

DESCRIPTION = """
Stroke CT/MRI prediction API (research prototype, not a medical device).

Reuses the trained EfficientNet-B0 seed ensembles and Grad-CAM pipeline from
`notebooks/original_stroke.ipynb`.
"""


# --------------------------------------------------
# Application Factory
# --------------------------------------------------

def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()

    # ----------------------------------------------
    # Application Lifespan
    # ----------------------------------------------

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info(
            "Starting model load (weights dir: %s)",
            settings.weights_dir,
        )

        registry = ModelRegistry(settings)
        registry.load()

        app.state.settings = settings
        app.state.registry = registry
        app.state.prediction_service = PredictionService(registry)
        app.state.chat_service = ChatService(settings)

        status = registry.status_dict()

        logger.info(
            "Startup complete: ready=%s device=%s modalities=%s",
            status["ready"],
            status["device"],
            status["modalities"],
        )

        if not status["ready"]:
            logger.warning(
                "Serving in degraded mode: %s",
                status["errors"],
            )

        yield

    # ----------------------------------------------
    # FastAPI Application
    # ----------------------------------------------

    app = FastAPI(
        title="Stroke CT/MRI Prediction API",
        description=DESCRIPTION,
        version="1.0.0",
        lifespan=lifespan,
    )

    # ----------------------------------------------
    # CORS Configuration
    # ----------------------------------------------

    allowed_origins = [
        # Production frontend
        "https://stock-prediction-frontend-ymhl.onrender.com",

        # Local development
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
    ]

    # Include additional origins from application settings
    configured_origins = getattr(settings, "cors_origins", []) or []

    if isinstance(configured_origins, str):
        configured_origins = configured_origins.split(",")

    for origin in configured_origins:
        origin = origin.strip().rstrip("/")

        if origin and origin not in allowed_origins:
            allowed_origins.append(origin)

    logger.info(
        "CORS allowed origins: %s",
        allowed_origins,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        max_age=600,
    )

    # ----------------------------------------------
    # Exception Handlers
    # ----------------------------------------------

    @app.exception_handler(ImageValidationError)
    async def validation_handler(
        _: Request,
        exc: ImageValidationError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail},
        )

    @app.exception_handler(Exception)
    async def unhandled_handler(
        _: Request,
        exc: Exception,
    ) -> JSONResponse:
        logger.exception("Unhandled error")

        return JSONResponse(
            status_code=500,
            content={
                "detail": f"Internal server error: {exc}"
            },
        )

    # ----------------------------------------------
    # API Routers
    # ----------------------------------------------

    app.include_router(health.router)
    app.include_router(models.router)
    app.include_router(predict.router)
    app.include_router(chat.router)

    # ----------------------------------------------
    # Root Endpoint
    # ----------------------------------------------

    @app.get("/", include_in_schema=False)
    async def root() -> dict:
        return {
            "app": "stroke-prediction",
            "docs": "/docs",
            "health": "/api/health",
            "predict": "/api/predict",
        }

    return app


# --------------------------------------------------
# Application Instance
# --------------------------------------------------

app = create_app()
