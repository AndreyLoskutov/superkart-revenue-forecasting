"""
Unit tests for src/predict.py.

Tests in this file are split into two groups:
  1. Schema validation tests - run in CI with no model files required.
  2. Inference tests - skipped if model artifacts are absent (requires `make train`).
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.predict import PredictionInput, load_artifacts, predict

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _valid_payload(**overrides) -> dict:
    """Return a valid PredictionInput payload dict with optional field overrides."""
    base = {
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
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Schema validation (no model needed)
# ---------------------------------------------------------------------------


def test_valid_input_accepted():
    """A well-formed payload must be accepted by PredictionInput."""
    inp = PredictionInput(**_valid_payload())
    assert inp.Product_MRP == 117.08


def test_missing_field_raises_validation_error():
    """PredictionInput must raise ValidationError when a required field is missing."""
    payload = _valid_payload()
    del payload["Product_MRP"]
    with pytest.raises(ValidationError):
        PredictionInput(**payload)


def test_product_weight_below_minimum_rejected():
    """Product_Weight < 1.0 must fail validation (ge=1.0 constraint)."""
    with pytest.raises(ValidationError):
        PredictionInput(**_valid_payload(Product_Weight=0.0))


def test_product_weight_above_maximum_rejected():
    """Product_Weight > 35.0 must fail validation (le=35.0 constraint)."""
    with pytest.raises(ValidationError):
        PredictionInput(**_valid_payload(Product_Weight=999.0))


def test_mrp_below_minimum_rejected():
    """Product_MRP < 30.0 must fail validation."""
    with pytest.raises(ValidationError):
        PredictionInput(**_valid_payload(Product_MRP=5.0))


def test_establishment_year_below_minimum_rejected():
    """Store_Establishment_Year < 1985 must fail validation."""
    with pytest.raises(ValidationError):
        PredictionInput(**_valid_payload(Store_Establishment_Year=1900))


def test_wrong_type_for_numeric_field():
    """Passing a string for a numeric field must fail validation."""
    with pytest.raises(ValidationError):
        PredictionInput(**_valid_payload(Product_Weight="heavy"))


def test_unknown_store_id_rejected():
    """Store IDs outside the current training categories must fail validation."""
    with pytest.raises(ValidationError):
        PredictionInput(**_valid_payload(Store_Id="OUT010"))


def test_unknown_product_type_rejected():
    """Product categories outside the current training categories must fail validation."""
    with pytest.raises(ValidationError):
        PredictionInput(**_valid_payload(Product_Type="Unsupported Category"))


def test_load_artifacts_is_cached(tmp_path, monkeypatch):
    """Repeated artifact loads with identical paths should reuse cached objects."""
    load_artifacts.cache_clear()
    model_path = tmp_path / "model.joblib"
    preprocessor_path = tmp_path / "preprocessor.joblib"
    model_path.write_text("model")
    preprocessor_path.write_text("preprocessor")

    calls = []

    def fake_load(path):
        calls.append(path)
        return object()

    monkeypatch.setattr("src.predict.joblib.load", fake_load)

    first = load_artifacts(model_path, preprocessor_path, None, None)
    second = load_artifacts(model_path, preprocessor_path, None, None)

    assert first is second
    assert len(calls) == 2
    load_artifacts.cache_clear()


# ---------------------------------------------------------------------------
# Inference tests (require trained artifacts - skipped in CI)
# ---------------------------------------------------------------------------


def test_prediction_returns_positive_float(trained_artifacts):
    """predict() must return a positive float revenue estimate."""
    model, preprocessor, q10, q90 = trained_artifacts
    inp = PredictionInput(**_valid_payload())
    result = predict(inp, model, preprocessor, q10, q90)

    assert "prediction" in result
    assert isinstance(result["prediction"], float)
    assert result["prediction"] > 0


def test_prediction_interval_is_ordered(trained_artifacts):
    """q10 must be < point estimate < q90 - quantile crossing is a model failure mode."""
    model, preprocessor, q10_model, q90_model = trained_artifacts
    inp = PredictionInput(**_valid_payload())
    result = predict(inp, model, preprocessor, q10_model, q90_model)

    assert "prediction_q10" in result, "Quantile model (q10) did not produce output"
    assert "prediction_q90" in result, "Quantile model (q90) did not produce output"
    assert result["prediction_q10"] <= result["prediction"] <= result["prediction_q90"], (
        f"Quantile crossing detected: "
        f"q10={result['prediction_q10']}, "
        f"q50={result['prediction']}, "
        f"q90={result['prediction_q90']}"
    )


def test_high_mrp_predicts_higher_than_low_mrp(trained_artifacts):
    """Higher MRP products should generally forecast higher revenue (directional sanity check)."""
    model, preprocessor, q10, q90 = trained_artifacts

    low_mrp = PredictionInput(**_valid_payload(Product_MRP=40.0))
    high_mrp = PredictionInput(**_valid_payload(Product_MRP=250.0))

    low_result = predict(low_mrp, model, preprocessor, q10, q90)
    high_result = predict(high_mrp, model, preprocessor, q10, q90)

    assert high_result["prediction"] > low_result["prediction"], (
        "Higher MRP should predict higher revenue - check model or feature encoding."
    )
