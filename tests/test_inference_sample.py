from __future__ import annotations

from src.predict import PredictionInput, load_artifacts, predict


def test_sample_input_generates_prediction_response():
    """A valid store-product payload should generate a numeric prediction response."""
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

    model, preprocessor, q10_model, q90_model = load_artifacts()
    result = predict(sample, model, preprocessor, q10_model, q90_model)

    assert isinstance(result, dict)
    assert isinstance(result["prediction"], float)
    assert result["prediction"] > 0

    if q10_model is not None and q90_model is not None:
        assert set(result) == {"prediction", "prediction_q10", "prediction_q90"}
        assert result["prediction_q10"] <= result["prediction"] <= result["prediction_q90"]
