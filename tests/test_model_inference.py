from __future__ import annotations

import pytest


def test_saved_model_artifacts_can_score_sample_input():
    """Smoke test saved artifacts on the canonical sample input when deps are installed."""
    pytest.importorskip("joblib")
    pytest.importorskip("pandas")
    pytest.importorskip("pydantic")
    pytest.importorskip("xgboost")

    from src.predict import PredictionInput, load_artifacts, predict

    sample = PredictionInput(
        Product_Weight=12.66,
        Product_Sugar_Content="Low Sugar",
        Product_Allocated_Area=0.027,
        Product_Type="Frozen Foods",
        Product_MRP=117.08,
        Store_Id="OUT004",
        Store_Establishment_Year=2009,
        Store_Size="Medium",
        Store_Location_City_Type="Tier 2",
        Store_Type="Supermarket Type2",
    )

    try:
        artifacts = load_artifacts()
    except FileNotFoundError as exc:
        pytest.skip(f"Model artifacts not available: {exc}")

    result = predict(sample, *artifacts)

    assert result["prediction"] > 0
    if "prediction_q10" in result and "prediction_q90" in result:
        assert result["prediction_q10"] <= result["prediction"] <= result["prediction_q90"]
