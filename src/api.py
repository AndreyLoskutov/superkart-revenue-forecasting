"""
FastAPI REST API for SuperKart Revenue Forecasting.

Endpoints:
  GET  /health   - liveness check, returns model load status.
  POST /predict  - accepts PredictionInput JSON, returns revenue forecast.

The model and preprocessor are loaded once at application startup via a
lifespan context manager - not per-request - for low-latency inference.

Run locally:
    uvicorn src.api:app --reload --host 0.0.0.0 --port 8000

Swagger UI (auto-generated):
    http://localhost:8000/docs
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.predict import PredictionInput, load_artifacts, predict

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application state (populated at startup)
# ---------------------------------------------------------------------------

_state: dict[str, Any] = {
    "model": None,
    "preprocessor": None,
    "q10": None,
    "q90": None,
    "model_loaded": False,
}


# ---------------------------------------------------------------------------
# Lifespan: load model once at startup
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Load model artifacts on startup; release on shutdown."""
    logger.info("Loading model artifacts ...")
    try:
        model, preprocessor, q10, q90 = load_artifacts()
        _state["model"] = model
        _state["preprocessor"] = preprocessor
        _state["q10"] = q10
        _state["q90"] = q90
        _state["model_loaded"] = True
        logger.info("Model loaded successfully.")
    except FileNotFoundError as e:
        logger.error("Failed to load model: %s", e)
        # App starts but returns 503 on /predict until model is available
    yield
    # Cleanup on shutdown (nothing to release for joblib models)
    logger.info("Shutting down SuperKart API.")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="SuperKart Revenue Forecast API",
    description=(
        "Predict quarterly store-product revenue for SuperKart retail locations. "
        "Returns a point estimate and optional 80% prediction interval (q10–q90)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Allow Streamlit (running on a different port) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict to known origins in production
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", summary="Liveness check")
def health() -> dict:
    """Return API and model status.

    Returns:
        JSON with 'status', 'model_loaded', and 'version' fields.
    """
    return {
        "status": "ok",
        "model_loaded": _state["model_loaded"],
        "quantile_models_loaded": _state["q10"] is not None and _state["q90"] is not None,
        "version": "1.0.0",
    }


@app.post("/predict", summary="Predict quarterly revenue for a store-product pair")
def predict_endpoint(payload: PredictionInput) -> dict:
    """Accept a store-product feature set and return a revenue forecast.

    Returns a point estimate (q50) and, if quantile models are loaded,
    an 80% prediction interval (q10 / q90) suitable for inventory buffering.

    Args:
        payload: PredictionInput with all 10 store-product features.

    Returns:
        JSON with 'prediction' (USD) and optionally 'prediction_q10', 'prediction_q90'.

    Raises:
        HTTPException 503: If the model has not been loaded yet.
        HTTPException 500: If inference fails unexpectedly.
    """
    if not _state["model_loaded"]:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Run `make train` and restart the API.",
        )

    try:
        result = predict(
            data=payload,
            model=_state["model"],
            preprocessor=_state["preprocessor"],
            q10_model=_state["q10"],
            q90_model=_state["q90"],
        )
    except Exception as exc:
        logger.exception("Prediction failed: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="Inference error. Check server logs for details.",
        ) from exc

    return result
