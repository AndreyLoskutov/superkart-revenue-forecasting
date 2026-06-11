"""
Integration tests for the FastAPI application in src/api.py.

Uses FastAPI's TestClient (backed by httpx) to exercise the API endpoints
without starting a real server.  Model artifacts are mocked so these tests
run in CI without trained models.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.api import app

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _valid_payload() -> dict:
    return {
        "Product_Weight": 12.66,
        "Product_Sugar_Content": "Low Sugar",
        "Product_Allocated_Area": 0.027,
        "Product_Type": "Frozen Foods",
        "Product_MRP": 117.08,
        "Store_Id": "OUT004",
        "Store_Establishment_Year": 2009,
        "Store_Size": "Medium",
        "Store_Location_City_Type": "Tier 2",
        "Store_Type": "Supermarket Type2",
    }


@pytest.fixture
def client_with_model():
    """Return a TestClient with a mocked model loaded in _state."""
    import src.api as api_module

    mock_model = MagicMock()
    mock_model.predict.return_value = [3142.50]
    mock_preprocessor = MagicMock()
    mock_preprocessor.transform.return_value = [[0.0] * 20]
    mock_artifacts = (mock_model, mock_preprocessor, None, None)

    original_state = api_module._state.copy()
    with patch("src.api.load_artifacts", return_value=mock_artifacts):
        with TestClient(app) as client:
            yield client

    api_module._state.update(original_state)


@pytest.fixture
def client_no_model():
    """Return a TestClient that simulates model loading failure at startup.

    Patches load_artifacts to raise FileNotFoundError so that the lifespan
    context manager cannot load the model - regardless of whether model files
    exist on disk.  This correctly tests the 503 behaviour without depending
    on the presence or absence of trained artifacts.
    """
    with patch("src.api.load_artifacts", side_effect=FileNotFoundError("Model not found")):
        with TestClient(app) as client:
            yield client


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------


def test_health_returns_200(client_with_model):
    """GET /health must return HTTP 200."""
    response = client_with_model.get("/health")
    assert response.status_code == 200


def test_health_body_structure(client_with_model):
    """GET /health must return 'status' and 'model_loaded' fields."""
    response = client_with_model.get("/health")
    body = response.json()
    assert "status" in body
    assert "model_loaded" in body
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


# ---------------------------------------------------------------------------
# /predict - valid input
# ---------------------------------------------------------------------------


def test_predict_returns_200_on_valid_input(client_with_model):
    """POST /predict with a valid payload must return HTTP 200."""
    response = client_with_model.post("/predict", json=_valid_payload())
    assert response.status_code == 200


def test_predict_returns_prediction_field(client_with_model):
    """POST /predict response must contain a 'prediction' key."""
    response = client_with_model.post("/predict", json=_valid_payload())
    body = response.json()
    assert "prediction" in body


def test_predict_prediction_is_numeric(client_with_model):
    """POST /predict 'prediction' value must be a number (int or float)."""
    response = client_with_model.post("/predict", json=_valid_payload())
    pred = response.json()["prediction"]
    assert isinstance(pred, (int, float))


# ---------------------------------------------------------------------------
# /predict - invalid input
# ---------------------------------------------------------------------------


def test_predict_returns_422_on_missing_field(client_with_model):
    """POST /predict with a missing required field must return HTTP 422."""
    payload = _valid_payload()
    del payload["Product_MRP"]
    response = client_with_model.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_returns_422_on_wrong_type(client_with_model):
    """POST /predict with a string in a numeric field must return HTTP 422."""
    payload = _valid_payload()
    payload["Product_Weight"] = "not-a-number"
    response = client_with_model.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_returns_422_on_out_of_range_mrp(client_with_model):
    """POST /predict with MRP below minimum (30.0) must return HTTP 422."""
    payload = _valid_payload()
    payload["Product_MRP"] = 5.0
    response = client_with_model.post("/predict", json=payload)
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# /predict - model not loaded
# ---------------------------------------------------------------------------


def test_predict_returns_503_when_model_not_loaded(client_no_model):
    """POST /predict must return HTTP 503 if the model failed to load at startup."""
    response = client_no_model.post("/predict", json=_valid_payload())
    assert response.status_code == 503


# ---------------------------------------------------------------------------
# OpenAPI schema
# ---------------------------------------------------------------------------


def test_openapi_schema_available(client_with_model):
    """GET /openapi.json must return a valid schema (200 OK)."""
    response = client_with_model.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    assert "paths" in schema
    assert "/predict" in schema["paths"]
    assert "/health" in schema["paths"]
